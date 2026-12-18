// coeval/wire.hpp: how the processes of a shared evaluation exchange messages. Two transports, one interface:
//   RdmaWire  RDMA on a Thunderbolt 5 cable (Apple's verbs interface) for the messages, with a TCP connection
//             beside it to exchange queue-pair addresses and to notice that the other process is gone.
//   TcpWire   one TCP connection with socket buffers of up to 6 MB. A message that fits them is handed over in a
//             copy and its reply is taken in by the system while this process works; of a longer one the rest is
//             handed over as the buffer drains. Works on any link between two Macs.
// The helper is started first and listens on a port; the root connects and presents the run's token, so a helper
// only ever serves the run it was started for. Link with -lrdma.
//
// A message is an array of doubles: out[0] is its tag, out[1] its sequence number, the payload follows.
// Protocol both transports rely on: a side calls expect() before the other side can send to it. The root expects
// the reply, then sends the request; the helper expects the next request, then sends the reply. A helper's wire is
// built already expecting the first message.
//
// After construction nothing here throws: a failure makes the next wait() return false, and why() says what failed.
//
// RDMA here is an unreliable-connected queue pair (the only kind the interface offers): a lost message is not sent
// again, so the caller's timeout and sequence number catch a loss. The device carries at most 2 MB at a time, so a
// message goes as consecutive pieces of the buffer, each just under 2 MB, which arrive in order. A side may have
// two pieces queued each way (a third is refused), so longer messages are fed as pieces leave. Every message is
// sent at the buffer's full length, because a receive completes only for a piece of its own length; the two sides
// compare that length when they connect. The last slot of the buffer repeats the sequence number and is checked
// with each piece's received length. After any failed completion the connection is out of step although it still
// reports ready: it is never used again.
#pragma once
#include <infiniband/verbs.h>
#include <arpa/inet.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace coeval {

inline double seconds_now() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

class Wire {
 public:
  double* out = nullptr;  // message to send
  double* in = nullptr;   // message received
  virtual ~Wire() {}
  virtual const char* name() const = 0;
  virtual void send(int n) = 0;            // start sending out[0 .. n)
  virtual void expect() = 0;               // be ready for one incoming message
  virtual bool wait(double timeout) = 0;   // true once the expected message is in; false on timeout (< 0: none),
                                           // on a failure, or when the other process is gone
  virtual void close() noexcept = 0;       // orderly end, after the last message has left
  virtual void drop() noexcept = 0;        // end the connection now; the other side sees it and stops
  const std::string& why() const { return why_; }

 protected:
  std::string why_;
};

namespace net {

inline void set_int(int fd, int level, int option, int value) { setsockopt(fd, level, option, &value, sizeof value); }

// Options every connection gets: no batching of small writes, no signal on a dead peer, and keepalive probes that
// declare the other Mac gone about 8 s after it stops answering (asleep, crashed, cable out).
inline void tune(int fd, int buffer_bytes) {
  set_int(fd, IPPROTO_TCP, TCP_NODELAY, 1);
  set_int(fd, SOL_SOCKET, SO_NOSIGPIPE, 1);
  set_int(fd, SOL_SOCKET, SO_KEEPALIVE, 1);
  set_int(fd, IPPROTO_TCP, TCP_KEEPALIVE, 5);
  set_int(fd, IPPROTO_TCP, TCP_KEEPINTVL, 1);
  set_int(fd, IPPROTO_TCP, TCP_KEEPCNT, 3);
  if (buffer_bytes > 0) {
    set_int(fd, SOL_SOCKET, SO_SNDBUF, buffer_bytes);
    set_int(fd, SOL_SOCKET, SO_RCVBUF, buffer_bytes);
  }
}

[[noreturn]] inline void fail(const std::string& what) {
  throw std::runtime_error("coeval: " + what + " failed (" + std::strerror(errno) + ")");
}

// Helper: listen on port and take the one connection that presents token. Root: connect to host:port and present
// it. Throws on failure. The socket is returned blocking.
inline int open(bool helper, const std::string& host, const std::string& port, uint64_t token, int buffer_bytes) {
  addrinfo hints{}, *res;
  hints.ai_family = AF_INET, hints.ai_socktype = SOCK_STREAM;
  if (helper) hints.ai_flags = AI_PASSIVE;
  if (getaddrinfo(helper ? nullptr : host.c_str(), port.c_str(), &hints, &res)) fail("getaddrinfo");
  int fd = socket(res->ai_family, res->ai_socktype, 0);
  if (helper) {
    set_int(fd, SOL_SOCKET, SO_REUSEADDR, 1);
    tune(fd, buffer_bytes);  // buffer sizes are inherited by the accepted connection
    if (bind(fd, res->ai_addr, res->ai_addrlen) || listen(fd, 1)) fail("listening on port " + port);
    pollfd p{fd, POLLIN, 0};
    if (poll(&p, 1, 120000) != 1) fail("waiting 120 s for the root to connect");
    const int c = accept(fd, nullptr, nullptr);
    ::close(fd);
    fd = c;
    tune(fd, 0);
    timeval limit{10, 0};  // the token must come within 10 s
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &limit, sizeof limit);
    uint64_t got = 0;
    const bool same = read(fd, &got, sizeof got) == sizeof got && got == token;
    limit.tv_sec = 0;
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &limit, sizeof limit);
    if (!same) {
      ::close(fd);
      errno = EACCES;
      fail("matching the run's token");
    }
  } else {
    // the helper may still be reading its data: try for 30 s, with a fresh socket each time
    for (int tries = 0;; ++tries) {
      tune(fd, buffer_bytes);
      if (connect(fd, res->ai_addr, res->ai_addrlen) == 0) break;
      if (tries > 300) fail("connecting to the helper at " + host + ":" + port);
      ::close(fd);
      usleep(100000);
      fd = socket(res->ai_family, res->ai_socktype, 0);
    }
    if (write(fd, &token, sizeof token) != sizeof token) fail("presenting the run's token");
  }
  freeaddrinfo(res);
  return fd;
}

// False once the other end has closed, or the connection has failed (keepalive included).
inline bool alive(int fd) {
  char c;
  const ssize_t r = recv(fd, &c, 1, MSG_PEEK | MSG_DONTWAIT);
  if (r == 0) return false;
  return r > 0 || errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR;
}

}  // namespace net

class TcpWire : public Wire {
 public:
  TcpWire(bool helper, const std::string& host, const std::string& port, uint64_t token, int cap) : cap_(cap) {
    raw_out_ = new double[cap + 1], raw_in_ = new double[cap + 1];  // slot 0 carries the message's length
    out = raw_out_ + 1, in = raw_in_ + 1;
    const int want = int(std::min<int64_t>(6 << 20, std::max<int64_t>(1 << 20, 3 * 8 * int64_t(cap))));
    fd_ = net::open(helper, host, port, token, want);
    fcntl(fd_, F_SETFL, fcntl(fd_, F_GETFL) | O_NONBLOCK);
    if (helper) expect();
  }
  const char* name() const override { return "tcp"; }

  void send(int n) override {
    const int64_t count = n;
    std::memcpy(raw_out_, &count, sizeof count);
    send_at_ = reinterpret_cast<const char*>(raw_out_), send_left_ = 8 * (size_t(n) + 1);
    // A message that fits the socket's buffer is handed over in one go and this returns at once. Of a longer one
    // the rest would leave only in wait(), after this process's own work, and the other side would start late: so
    // this process stays here, handing over more as the buffer drains, until the system has all of it.
    const double deadline = seconds_now() + 30;
    while (pump() && send_left_) {
      pollfd p{fd_, POLLOUT, 0};
      poll(&p, 1, 0);
      if (seconds_now() > deadline) why_ = "a TCP send did not leave in 30 s";
      if (!why_.empty()) return;
    }
  }
  void expect() override { got_ = 0; }

  bool wait(double timeout) override {
    if (!why_.empty()) return false;
    const double start = seconds_now();
    char* base = reinterpret_cast<char*>(raw_in_);
    for (;;) {
      if (!pump()) return false;
      size_t need = 8;
      if (got_ >= 8) {
        int64_t count = 0;
        std::memcpy(&count, raw_in_, sizeof count);
        if (count < 2 || count > cap_) return failed("a message of impossible length arrived");
        need = 8 * (size_t(count) + 1);
        if (got_ == need) return true;
      }
      const ssize_t r = recv(fd_, base + got_, need - got_, 0);
      if (r > 0) {
        got_ += size_t(r);
        continue;
      }
      if (r == 0) return failed("the other process closed the connection");
      if (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR)
        return failed(std::string("the connection failed: ") + std::strerror(errno));
      const double now = seconds_now();
      if (timeout >= 0 && now - start > timeout) return failed("timeout");
      // Nothing yet. Spin for the first 5 ms, which covers the gap between a reply and the next request and the
      // end of the other side's work: sleeping in poll() straight away cost 0.15 to 0.2 ms per gradient on a cable.
      // After that, sleep until the socket has something.
      if (now - start > 5e-3) {
        pollfd p{fd_, short(POLLIN | (send_left_ ? POLLOUT : 0)), 0};
        poll(&p, 1, 20);
      }
    }
  }

  void close() noexcept override {
    const double deadline = seconds_now() + 1.0;
    while (send_left_ && pump() && seconds_now() < deadline) usleep(200);
    shutdown(fd_, SHUT_WR);
    ::close(fd_);
  }
  void drop() noexcept override { ::close(fd_); }  // the other side sees the connection end and stops

 private:
  int cap_, fd_ = -1;
  double* raw_out_;
  double* raw_in_;
  const char* send_at_ = nullptr;
  size_t send_left_ = 0, got_ = 0;

  bool failed(const std::string& what) {
    why_ = what;
    return false;
  }
  // Hand the system as much of the outgoing message as it will take now.
  bool pump() {
    while (send_left_) {
      const ssize_t r = ::send(fd_, send_at_, send_left_, 0);
      if (r > 0) {
        send_at_ += r, send_left_ -= size_t(r);
      } else if (errno == EAGAIN || errno == EWOULDBLOCK) {
        break;
      } else if (errno != EINTR) {
        return failed(std::string("sending failed: ") + std::strerror(errno));
      }
    }
    return true;
  }
};

class RdmaWire : public Wire {
 public:
  // device from ibv_devices, gid its address index.
  RdmaWire(bool helper, const std::string& host, const std::string& port, uint64_t token, const std::string& device,
           int gid, int cap)
      : cap_((cap + 7) / 8 * 8) {  // whole multiples of 64 bytes: the device refused a length that was not one of 16
    bytes_ = size_t(cap_) * 8;
    pieces_ = int((bytes_ + piece - 1) / piece);
    sent_ = pieces_;
    int ndev = 0;
    ibv_device** devs = ibv_get_device_list(&ndev);
    ibv_context* ctx = nullptr;
    for (int i = 0; i < ndev; ++i)
      if (device == ibv_get_device_name(devs[i])) ctx = ibv_open_device(devs[i]);
    if (!ctx) net::fail("opening RDMA device " + device);
    ibv_pd* pd = ibv_alloc_pd(ctx);
    cq_ = ibv_create_cq(ctx, 16, nullptr, nullptr, 0);
    if (!pd || !cq_) net::fail("RDMA setup");
    const size_t page = 16384, room = (bytes_ + page - 1) / page * page;
    out = static_cast<double*>(aligned_alloc(page, room));
    in = static_cast<double*>(aligned_alloc(page, room));
    std::memset(out, 0, room), std::memset(in, 0, room);
    for (int k = 0; k < pieces_; ++k) {  // each piece registered by itself: one registration is limited in size
      mr_out_.push_back(ibv_reg_mr(pd, at(out, k), length(k), IBV_ACCESS_LOCAL_WRITE));
      mr_in_.push_back(ibv_reg_mr(pd, at(in, k), length(k), IBV_ACCESS_LOCAL_WRITE));
      if (!mr_out_[k] || !mr_in_[k]) net::fail("registering RDMA buffers");
    }
    ibv_qp_init_attr init{};
    init.send_cq = cq_, init.recv_cq = cq_, init.qp_type = IBV_QPT_UC;
    init.cap.max_send_wr = 4, init.cap.max_recv_wr = 4, init.cap.max_send_sge = 1, init.cap.max_recv_sge = 1;
    qp_ = ibv_create_qp(pd, &init);
    if (!qp_) net::fail("creating the RDMA queue pair");
    ibv_port_attr pa{};
    if (ibv_query_port(ctx, 1, &pa)) net::fail("ibv_query_port");

    struct Address {
      uint32_t qpn, lid;
      uint64_t bytes;
      ibv_gid gid;
    } mine{}, theirs{};
    mine.qpn = qp_->qp_num, mine.lid = pa.lid, mine.bytes = bytes_;
    if (ibv_query_gid(ctx, 1, gid, &mine.gid)) net::fail("ibv_query_gid");
    fd_ = net::open(helper, host, port, token, 0);
    if (write(fd_, &mine, sizeof mine) != sizeof mine || read(fd_, &theirs, sizeof theirs) != sizeof theirs)
      net::fail("exchanging RDMA addresses");
    if (theirs.bytes != bytes_)
      throw std::runtime_error("coeval: the two processes expect messages of different lengths (other data or kernel)");

    ibv_qp_attr a{};
    a.qp_state = IBV_QPS_INIT, a.port_num = 1, a.qp_access_flags = IBV_ACCESS_LOCAL_WRITE;
    if (ibv_modify_qp(qp_, &a, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS))
      net::fail("queue pair to INIT");
    a = ibv_qp_attr{};
    a.qp_state = IBV_QPS_RTR, a.path_mtu = pa.active_mtu, a.dest_qp_num = theirs.qpn;
    a.ah_attr.is_global = 1, a.ah_attr.port_num = 1, a.ah_attr.dlid = uint16_t(theirs.lid);
    a.ah_attr.grh.dgid = theirs.gid, a.ah_attr.grh.sgid_index = uint8_t(gid), a.ah_attr.grh.hop_limit = 1;
    if (ibv_modify_qp(qp_, &a, IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN | IBV_QP_RQ_PSN))
      net::fail("queue pair to RTR");
    a = ibv_qp_attr{};
    a.qp_state = IBV_QPS_RTS;
    if (ibv_modify_qp(qp_, &a, IBV_QP_STATE | IBV_QP_SQ_PSN)) net::fail("queue pair to RTS");

    // the helper is ready to receive before the root may send
    char go = 1;
    if (helper) {
      expect();
      if (write(fd_, &go, 1) != 1) net::fail("ready signal");
    } else if (read(fd_, &go, 1) != 1) {
      net::fail("ready signal");
    }
  }

  const char* name() const override { return "rdma"; }

  // Always the whole buffer. The device reads `out` after this returns, until the last piece's completion: the
  // caller leaves `out` alone until the other side has answered, and a send while one is in flight is refused.
  // A message of up to `window` pieces (4 MB) is queued and this returns at once. A longer one keeps this process
  // here, feeding the device as pieces leave, until its last piece is queued: about 0.25 ms per further piece.
  void send(int) override {
    // The last message's completions are read while wait() waits for the answer, but the device can report the
    // answer's arrival before them, and wait() returns as soon as the answer is in. The answer means the last
    // message arrived, so its completions are read here, for up to a second, before a send is refused.
    const double settle = seconds_now() + 1;
    for (long spin = 1; leaving_ > 0 && why_.empty(); ++spin) {
      take();
      if (spin % 4096 == 0 && seconds_now() > settle) break;
    }
    if (!why_.empty()) return;
    if (sent_ < pieces_ || leaving_ > 0) {
      why_ = "an RDMA send was started before the last one had left";
      return;
    }
    out[cap_ - 1] = out[1];
    sent_ = 0;
    const double deadline = seconds_now() + 30;
    for (long spin = 1; feed() && sent_ < pieces_; ++spin) {
      take();
      if (!why_.empty()) return;
      if (spin % 4096 == 0 && seconds_now() > deadline) why_ = "an RDMA send did not leave in 30 s";
    }
  }

  void expect() override {
    got_ = 0, posted_ = 0;
    post_receives();
  }

  bool wait(double timeout) override {
    const double started = seconds_now(), deadline = started + timeout;
    bool quiet = false;
    for (long spin = 1;; ++spin) {
      if (!why_.empty()) return false;
      if (got_ == pieces_) {
        if (in[cap_ - 1] != in[1]) return failed("the pieces of an RDMA message do not belong together");
        return true;
      }
      const int n = take();
      if (n == 0) {
        // The device cannot wake a sleeping process (ibv_req_notify_cq fails here), so after 20 ms without a
        // message, poll with short sleeps instead of holding a core.
        if (quiet) usleep(200);
        if (spin % (quiet ? 16 : 4096) == 0) {
          const double now = seconds_now();
          if (timeout >= 0 && now > deadline) return failed("timeout");
          if (!net::alive(fd_)) return failed("the other process is gone");
          quiet = now - started > 20e-3;
        }
      }
    }
  }

  void close() noexcept override {
    usleep(50000);  // let the last message leave before the other side sees the connection end
    ::close(fd_);
  }
  void drop() noexcept override { ::close(fd_); }

 private:
  int cap_;
  size_t bytes_ = 0;
  int fd_ = -1;
  static constexpr size_t piece = 122 * 16384;  // bytes per piece, just under the device's 2 MB
  static constexpr int window = 2;              // pieces the device lets one side have queued, each way
  int pieces_ = 1;                              // pieces per message
  int sent_ = 1, leaving_ = 0;                  // of the last send: pieces queued so far; queued and not yet gone
  int posted_ = 0, got_ = 0;                    // of the expected message: receives posted so far; pieces in
  ibv_cq* cq_ = nullptr;
  ibv_qp* qp_ = nullptr;
  std::vector<ibv_mr*> mr_out_, mr_in_;

  // Queue the next pieces of the outgoing message, as many as the device takes now.
  bool feed() {
    while (sent_ < pieces_ && leaving_ < window) {
      ibv_sge sge{uint64_t(uintptr_t(at(out, sent_))), uint32_t(length(sent_)), mr_out_[sent_]->lkey};
      ibv_send_wr wr{}, *bad;
      wr.sg_list = &sge, wr.num_sge = 1, wr.opcode = IBV_WR_SEND, wr.send_flags = IBV_SEND_SIGNALED;
      if (ibv_post_send(qp_, &wr, &bad)) return failed(std::string("ibv_post_send failed: ") + std::strerror(errno));
      ++sent_, ++leaving_;
    }
    return true;
  }
  bool post_receives() {
    while (posted_ < pieces_ && posted_ - got_ < window) {
      ibv_sge sge{uint64_t(uintptr_t(at(in, posted_))), uint32_t(length(posted_)), mr_in_[posted_]->lkey};
      ibv_recv_wr wr{}, *bad;
      wr.sg_list = &sge, wr.num_sge = 1;
      if (ibv_post_recv(qp_, &wr, &bad)) return failed(std::string("ibv_post_recv failed: ") + std::strerror(errno));
      ++posted_;
    }
    return true;
  }
  // Take one completion if there is one: a piece of ours has gone, or a piece of theirs is in. Returns how many
  // were taken; a failure sets why_ and returns 0.
  int take() {
    ibv_wc wc;
    const int n = ibv_poll_cq(cq_, 1, &wc);
    if (n < 0) return failed("ibv_poll_cq failed");
    if (n == 0) return 0;
    if (wc.status != IBV_WC_SUCCESS) return failed(std::string("RDMA completion: ") + ibv_wc_status_str(wc.status));
    if (!(wc.opcode & IBV_WC_RECV)) {
      --leaving_;
      feed();
    } else {
      if (got_ >= pieces_ || wc.byte_len != length(got_)) return failed("an incomplete RDMA message arrived");
      ++got_;
      post_receives();
    }
    return 1;
  }

  size_t length(int k) const { return std::min(piece, bytes_ - size_t(k) * piece); }
  static char* at(double* buffer, int k) { return reinterpret_cast<char*>(buffer) + size_t(k) * piece; }

  bool failed(const std::string& what) {
    why_ = what;
    return false;
  }
};

// The wire a specification names: "tcp:HOST:PORT:TOKEN" or "rdma:HOST:PORT:TOKEN:DEVICE:GID" (DEVICE from
// ibv_devices, GID its address index, usually 0). A helper ignores HOST. Throws when the specification or the
// connection is bad.
inline Wire* make_wire(bool helper, const std::string& spec, int cap) {
  std::string part[6], rest = spec;
  for (int i = 0; i < 6 && !rest.empty(); ++i) {
    const size_t colon = rest.find(':');
    part[i] = rest.substr(0, colon);
    rest = colon == std::string::npos ? "" : rest.substr(colon + 1);
  }
  const uint64_t token = std::strtoull(part[3].c_str(), nullptr, 10);
  if (part[0] == "tcp" && !part[3].empty()) return new TcpWire(helper, part[1], part[2], token, cap);
  if (part[0] == "rdma" && !part[5].empty())
    return new RdmaWire(helper, part[1], part[2], token, part[4], std::atoi(part[5].c_str()), cap);
  throw std::runtime_error("coeval: a wire is tcp:HOST:PORT:TOKEN or rdma:HOST:PORT:TOKEN:DEVICE:GID, not " + spec);
}

}  // namespace coeval
