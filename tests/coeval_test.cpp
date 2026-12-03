// coeval_test: a small kernel to test the library on one Mac, root and helpers talking over TCP on 127.0.0.1.
//   coeval_test root ROWS INPUTS SEED REPS            COEVAL_HELPERS as in coeval.hpp; 1 ms between evaluations
//   coeval_test helper ROWS INPUTS SEED WIRE [wrong]  `wrong` makes this helper compute something slightly else
// The function: with data x[r] made from SEED, f(in) = sum_r sin(x[r] * in[r mod INPUTS]); out holds its INPUTS
// partial derivatives and then its value. The root prints PASS when the shared result equals the one-process
// result, exits 1 when the link cannot be set up and 2 when it fails in mid-run.
// Build with -DCOEVAL_BUILD_ID=<number> (tests/run_tests.sh), so two builds can be given different numbers.
#include <coeval/coeval.hpp>

class Toy : public coeval::Kernel {
 public:
  Toy(int64_t rows, int n, uint64_t seed, bool wrong) : x_(rows), n_(n), wrong_(wrong) {
    for (auto& v : x_) {
      seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
      v = double(seed >> 11) / 9007199254740992.0 + 0.5;
    }
  }
  int64_t rows() const override { return int64_t(x_.size()); }
  int64_t block() const override { return 64; }
  int inputs() const override { return n_; }
  int outputs() const override { return n_ + 1; }
  uint64_t data_id() const override { return coeval::hash(x_.data(), x_.size() * sizeof(double)); }
  void range(int64_t r0, int64_t r1) override { r0_ = r0, r1_ = r1; }
  void eval(const double* in, double* out) override {
    for (int i = 0; i <= n_; ++i) out[i] = 0;
    for (int64_t r = r0_; r < r1_; ++r) {
      const int i = int(r % n_);
      out[n_] += std::sin(x_[r] * in[i]);
      out[i] += x_[r] * std::cos(x_[r] * in[i]);
    }
    if (wrong_) out[n_] *= 1.0001;
  }

 private:
  std::vector<double> x_;
  int n_;
  bool wrong_;
  int64_t r0_ = 0, r1_ = 0;
};

int main(int argc, char** argv) {
  if (argc < 6) {
    std::fprintf(stderr, "usage: coeval_test root ROWS INPUTS SEED REPS | helper ROWS INPUTS SEED WIRE [wrong]\n");
    return 3;
  }
  const bool helper = std::string(argv[1]) == "helper";
  const int n = std::atoi(argv[3]);
  Toy toy(std::atoll(argv[2]), n, std::strtoull(argv[4], nullptr, 10), helper && argc > 6);
  if (helper) return coeval::helper_main(toy, argv[5]);
  std::vector<double> in(n), out(n + 1), one(n + 1);
  for (int i = 0; i < n; ++i) in[i] = 0.3 + 1e-3 * (i % 997);
  try {
    coeval::Link link(toy);
    try {
      for (int rep = 0; rep < std::atoi(argv[5]); ++rep) {
        link.evaluate(in.data(), out.data());
        usleep(1000);
      }
    } catch (const coeval::Failure& e) {
      std::printf("FAILURE %s\n", e.what());
      return 2;
    }
    std::printf("%s\n", link.summary().c_str());
  } catch (const std::exception& e) {
    std::printf("SETUP %s\n", e.what());
    return 1;
  }
  toy.range(0, toy.rows());
  toy.eval(in.data(), one.data());
  double worst = 0;
  for (int i = 0; i <= n; ++i) worst = std::max(worst, std::fabs(out[i] - one[i]) / (1 + std::fabs(one[i])));
  std::printf("%s shared against one process: %.3g\n", worst < 1e-10 ? "PASS" : "FAIL", worst);
  return worst < 1e-10 ? 0 : 4;
}
