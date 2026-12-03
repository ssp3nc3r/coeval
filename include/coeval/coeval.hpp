// coeval/coeval.hpp: evaluate one function on several Macs at once.
//
// The function is a sum over rows: f(in) = sum over rows r of f_r(in), where `in` is an array of doubles and each
// f_r returns an array of doubles (a value and its partial derivatives, say). One process, the root, is given `in`.
// It sends `in` to helper processes on other Macs, every process evaluates a contiguous range of the rows, and the
// root adds the helpers' arrays to its own. Nothing here knows what the function is: it comes as a Kernel.
//
//   root     coeval::Link link(kernel);  ...  link.evaluate(in, out);        any number of times
//   helper   return coeval::helper_main(kernel, argv[n]);                    its whole main(), after building the kernel
//
// Environment the root reads (Options::from_env):
//   COEVAL_HELPERS  SHARE@WIRE[,SHARE@WIRE ...]: for each helper, the share of the rows it evaluates (0 to 1) and
//                   where it listens (wire.hpp: tcp:HOST:PORT:TOKEN or rdma:HOST:PORT:TOKEN:DEVICE:GID). Unset or
//                   empty: no helper, and no transport is touched. R/coeval.R starts helpers and writes this.
//   COEVAL_TIMEOUT  seconds to wait for a helper before giving up (default 120)
//   COEVAL_LOG      file to which the timing summary is appended at the end (it also goes to stderr)
// A helper stops when the root says so, when the root is gone, or after COEVAL_IDLE seconds without a request
// (default 900).
//
// Rows are divided once, at start: the root takes the first rows, then each helper in the order given, every range
// starting on a multiple of the kernel's block. Sums are added in that order, so a run is repeatable; other shares
// change the last bits.
//
// What is checked before a helper's numbers are used:
//   at start    each helper has the kernel's sizes, the same data (Kernel::data_id) and the same build
//               (COEVAL_BUILD_ID, written by coeval_build_id() in R/coeval.R from the sources and the compiler);
//   first call  the root also evaluates every helper's rows itself and each array must agree to 1e-10, so a helper
//               that computes something else stops the run. That call takes about twice as long and is left out
//               of the timers;
//   every call  each reply carries this evaluation's number.
//
// Failures. Building a Link throws std::runtime_error. A failure during evaluate() (a helper gone, frozen past the
// timeout, a wrong reply) drops every helper and throws coeval::Failure; every later evaluate() throws it again.
// A partial result is never returned and the root never carries on alone.
//
// One evaluation at a time: a second caller while one is in progress is a failure.
#pragma once
#ifndef COEVAL_BUILD_ID
#error "COEVAL_BUILD_ID is not defined: include the header written by coeval_build_id() (R/coeval.R) first"
#endif
#include "wire.hpp"
#include <atomic>
#include <cmath>
#include <memory>

namespace coeval {

// The function, as the caller provides it. The same class runs in the root and in every helper.
class Kernel {
 public:
  virtual ~Kernel() {}
  virtual int64_t rows() const = 0;      // rows the sum runs over
  virtual int64_t block() const = 0;     // a range starts on a multiple of this many rows
  virtual int inputs() const = 0;        // doubles in `in`
  virtual int outputs() const = 0;       // doubles in `out`
  virtual uint64_t data_id() const = 0;  // a hash of the data: equal in two processes only if they hold the same
  // Prepare to evaluate rows [r0, r1): r0 is a multiple of block(), r1 is one too or equals rows(). Called once at
  // start, and three times more by the root at its first evaluation.
  virtual void range(int64_t r0, int64_t r1) = 0;
  // out = sum of f_r(in) over the rows of the current range. Overwrites out. Uses its own threads.
  virtual void eval(const double* in, double* out) = 0;
};

// A hash for Kernel::data_id (FNV-1a over 8-byte words): chain it over every array of the data.
inline uint64_t hash(const void* data, size_t bytes, uint64_t h = 1469598103934665603ULL) {
  const unsigned char* c = static_cast<const unsigned char*>(data);
  size_t i = 0;
  for (; i + 8 <= bytes; i += 8) {
    uint64_t w;
    std::memcpy(&w, c + i, 8);
    h = (h ^ w) * 1099511628211ULL;
  }
  for (; i < bytes; ++i) h = (h ^ c[i]) * 1099511628211ULL;
  return h;
}

struct Failure : std::runtime_error {
  using std::runtime_error::runtime_error;
};

struct Options {
  std::string helpers;   // as COEVAL_HELPERS
  double timeout = 120;  // seconds
  std::string log;       // as COEVAL_LOG
  static Options from_env() {
    Options o;
    if (const char* s = std::getenv("COEVAL_HELPERS")) o.helpers = s;
    if (const char* s = std::getenv("COEVAL_TIMEOUT")) o.timeout = std::atof(s);
    if (const char* s = std::getenv("COEVAL_LOG")) o.log = s;
    return o;
  }
};

// Sums over evaluations, in seconds.
struct Stats {
  long n = 0;
  double total = 0;            // whole evaluation
  double send = 0;             // handing `in` to the transports
  double local = 0;            // the root's own rows
  double wait = 0;             // from the end of the root's work to the last complete reply, replies added
  std::vector<double> helper;  // each helper's own work, as it reports it
};

namespace detail {
enum tag { tag_init = 1, tag_ready = 2, tag_eval = 3, tag_reply = 4, tag_stop = 5 };
enum ready { ready_ok = 1, ready_other_data = 2, ready_other_build = 3 };
inline int capacity(const Kernel& k) { return std::max(k.inputs(), k.outputs()) + 16; }
inline double low(uint64_t v) { return double(v & 0xffffffffULL); }
inline double high(uint64_t v) { return double(v >> 32); }
}  // namespace detail

class Link {
 public:
  explicit Link(Kernel& kernel, const Options& options = Options::from_env())
      : kernel_(kernel), timeout_(options.timeout), log_(options.log) {
    using namespace detail;
    const int64_t rows = kernel.rows(), block = kernel.block(), nb = (rows + block - 1) / block;
    // SHARE@WIRE, comma separated
    std::vector<double> share;
    std::vector<std::string> where;
    for (std::string rest = options.helpers; !rest.empty();) {
      const size_t comma = rest.find(',');
      const std::string one = rest.substr(0, comma);
      rest = comma == std::string::npos ? "" : rest.substr(comma + 1);
      const size_t at = one.find('@');
      const double s = at == std::string::npos ? 0 : std::atof(one.substr(0, at).c_str());
      if (!(s > 0 && s < 1)) throw std::runtime_error("coeval: a helper is SHARE@WIRE with 0 < SHARE < 1, not " + one);
      share.push_back(s), where.push_back(one.substr(at + 1));
    }
    // blocks per helper, the rest to the root
    std::vector<int64_t> blocks;
    int64_t mine = nb;
    for (double s : share) {
      blocks.push_back(std::max<int64_t>(1, std::llround(nb * s)));
      mine -= blocks.back();
    }
    if (mine < 1) throw std::runtime_error("coeval: the helpers' shares leave the root no rows");
    cut_.push_back(0);
    cut_.push_back(mine * block);
    for (int64_t b : blocks) cut_.push_back(std::min(rows, cut_.back() + b * block));
    cut_.back() = rows;
    stats.helper.assign(share.size(), 0.0);

    for (size_t h = 0; h < share.size(); ++h) {
      wire_.emplace_back(make_wire(false, where[h], capacity(kernel)));
      Wire& w = *wire_[h];
      const double hello[12] = {tag_init, 0, double(rows), double(block), double(kernel.inputs()),
                                double(kernel.outputs()), double(cut_[h + 1]), double(cut_[h + 2]),
                                low(kernel.data_id()), high(kernel.data_id()), low(COEVAL_BUILD_ID),
                                high(COEVAL_BUILD_ID)};
      std::memcpy(w.out, hello, sizeof hello);
      w.expect();
      w.send(12);
    }
    for (size_t h = 0; h < wire_.size(); ++h) {
      Wire& w = *wire_[h];
      const std::string who = "coeval: helper " + std::to_string(h + 1) + " (" + where[h] + ") ";
      if (!w.wait(timeout_)) throw std::runtime_error(who + "did not answer at start: " + w.why());
      if (w.in[0] != tag_ready) throw std::runtime_error(who + "gave an unexpected first reply");
      if (w.in[2] == ready_other_data) throw std::runtime_error(who + "holds different data or another kernel");
      if (w.in[2] == ready_other_build) throw std::runtime_error(who + "was built from different sources: rebuild it");
      if (w.in[2] != ready_ok) throw std::runtime_error(who + "refused to start");
    }
    kernel_.range(0, cut_[1]);
  }

  ~Link() {
    report();
    if (failed_) return;
    for (auto& w : wire_) {
      w->out[0] = detail::tag_stop, w->out[1] = 0;
      w->send(2);
    }
    for (auto& w : wire_) w->close();
  }

  int helpers() const { return int(wire_.size()); }
  const std::vector<int64_t>& cuts() const { return cut_; }  // the root has rows [cuts[0], cuts[1]), helper h the next
  Stats stats;

  // out = f(in), over all rows.
  void evaluate(const double* in, double* out) {
    using namespace detail;
    if (failed_) throw Failure("coeval: the shared evaluation has failed");
    if (busy_.exchange(true)) fail("two evaluations at once");
    const double t0 = seconds_now();
    if (wire_.empty()) {
      kernel_.eval(in, out);
      stats.n += 1, stats.total += seconds_now() - t0;
      busy_ = false;
      return;
    }
    const int n_in = kernel_.inputs(), n_out = kernel_.outputs();
    ++seq_;
    for (auto& w : wire_) {
      w->out[0] = tag_eval, w->out[1] = double(seq_);
      std::memcpy(w->out + 2, in, n_in * sizeof(double));
      w->expect();
      w->send(n_in + 2);
    }
    const double t1 = seconds_now();
    kernel_.eval(in, out);
    const double t2 = seconds_now();
    for (size_t h = 0; h < wire_.size(); ++h) {
      Wire& w = *wire_[h];
      const std::string who = "helper " + std::to_string(h + 1);
      if (!w.wait(timeout_)) fail(who + " did not reply (" + w.why() + ")");
      if (w.in[0] != tag_reply || w.in[1] != double(seq_)) fail(who + " replied to another evaluation");
    }
    if (!checked_) check_helpers(in);
    for (auto& w : wire_)
      for (int i = 0; i < n_out; ++i) out[i] += w->in[i + 2];
    const double t3 = seconds_now();
    if (checked_) {
      stats.n += 1, stats.total += t3 - t0, stats.send += t1 - t0, stats.local += t2 - t1, stats.wait += t3 - t2;
      for (size_t h = 0; h < wire_.size(); ++h) stats.helper[h] += wire_[h]->in[n_out + 2];
    }
    checked_ = true;
    busy_ = false;
  }

  // "coeval helpers=2 wires=rdma+tcp cuts=... evals=... ms_total=... ms_helper=a,b", times per evaluation.
  std::string summary() const {
    const double k = stats.n ? 1e3 / stats.n : 0;
    std::string wires, cuts, helper;
    for (size_t h = 0; h < wire_.size(); ++h) {
      char ms[32];
      std::snprintf(ms, sizeof ms, "%.4f", k * stats.helper[h]);
      wires += std::string(h ? "+" : "") + wire_[h]->name();
      cuts += std::string(h ? "," : "") + std::to_string(cut_[h + 1]);
      helper += std::string(h ? "," : "") + ms;
    }
    char line[256];
    std::snprintf(line, sizeof line, " rows=%lld evals=%ld ms_total=%.4f ms_send=%.4f ms_local=%.4f ms_wait=%.4f",
                  (long long)kernel_.rows(), stats.n, k * stats.total, k * stats.send, k * stats.local, k * stats.wait);
    return "coeval helpers=" + std::to_string(wire_.size()) + " wires=" + (wire_.empty() ? "none" : wires) +
           " cuts=" + (wire_.empty() ? "none" : cuts) + line + " ms_helper=" + (wire_.empty() ? "0" : helper);
  }

 private:
  Kernel& kernel_;
  double timeout_;
  std::string log_;
  std::vector<int64_t> cut_;
  std::vector<std::unique_ptr<Wire>> wire_;
  bool checked_ = false, failed_ = false;
  long seq_ = 0;
  std::atomic<bool> busy_{false};

  // Every helper's rows evaluated here, against what it returned.
  void check_helpers(const double* in) {
    const int n_out = kernel_.outputs();
    std::vector<double> mine(n_out);
    for (size_t h = 0; h < wire_.size(); ++h) {
      kernel_.range(cut_[h + 1], cut_[h + 2]);
      kernel_.eval(in, mine.data());
      const double* theirs = wire_[h]->in + 2;
      double worst = 0;
      for (int i = 0; i < n_out; ++i) {
        const double d = std::fabs(mine[i] - theirs[i]) / (1 + std::fabs(mine[i]));
        if (!(d <= worst)) worst = d;  // a NaN counts as the worst
      }
      if (!(worst < 1e-10)) {
        char why[160];
        std::snprintf(why, sizeof why, "helper %d computes something else for its rows (off by %.3g)", int(h + 1), worst);
        fail(why);
      }
      std::fprintf(stderr, "coeval helper %d check: within %.3g\n", int(h + 1), worst);
    }
    kernel_.range(0, cut_[1]);
  }

  [[noreturn]] void fail(const std::string& why) {
    failed_ = true;
    for (auto& w : wire_) w->drop();
    std::fprintf(stderr, "coeval: %s; the evaluation stops\n", why.c_str());
    throw Failure("coeval: " + why);
  }

  void report() const {
    if (stats.n == 0) return;
    const std::string line = summary() + "\n";
    std::fputs(line.c_str(), stderr);
    if (!log_.empty()) {
      if (FILE* f = std::fopen(log_.c_str(), "a")) {
        std::fputs(line.c_str(), f);
        std::fclose(f);
      }
    }
  }
};

// The whole life of a helper process: listen as `wire` says (tcp:-:PORT:TOKEN or rdma:-:PORT:TOKEN:DEVICE:GID),
// serve one root, return the process's exit status.
inline int helper_main(Kernel& kernel, const std::string& wire_spec) {
  using namespace detail;
  const char* idle_env = std::getenv("COEVAL_IDLE");
  const double idle = idle_env ? std::atof(idle_env) : 900;
  try {
    std::unique_ptr<Wire> wire(make_wire(true, wire_spec, capacity(kernel)));
    const int n_in = kernel.inputs(), n_out = kernel.outputs();
    bool ready = false;
    for (;;) {
      if (!wire->wait(idle)) {
        std::fprintf(stderr, "coeval helper: stopping, %s\n", wire->why().c_str());
        wire->drop();
        return 1;
      }
      const double* in = wire->in;
      double* out = wire->out;
      int n = 0;
      if (in[0] == tag_init) {
        const bool same = in[2] == double(kernel.rows()) && in[3] == double(kernel.block()) && in[4] == n_in &&
                          in[5] == n_out && in[8] == low(kernel.data_id()) && in[9] == high(kernel.data_id());
        const bool same_build = in[10] == low(COEVAL_BUILD_ID) && in[11] == high(COEVAL_BUILD_ID);
        ready = same && same_build;
        if (ready) kernel.range(int64_t(in[6]), int64_t(in[7]));
        out[0] = tag_ready, out[1] = 0, out[2] = ready ? ready_ok : same ? ready_other_build : ready_other_data, n = 3;
      } else if (in[0] == tag_eval && ready) {
        const double t0 = seconds_now();
        out[0] = tag_reply, out[1] = in[1];
        kernel.eval(in + 2, out + 2);
        out[n_out + 2] = seconds_now() - t0;
        n = n_out + 3;
      } else {
        break;  // the root's stop, or anything unexpected
      }
      wire->expect();
      wire->send(n);
    }
    wire->close();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "coeval helper: %s\n", e.what());
    return 1;
  }
  return 0;
}

}  // namespace coeval
