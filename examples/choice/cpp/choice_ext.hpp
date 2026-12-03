// choice_ext.hpp: the user header of choice.stan. It gives Stan the choice kernel's log likelihood, evaluated in
// this process or shared with helpers on other Macs (coeval decides from COEVAL_HELPERS).
//
// Contract. z is the model's parameter vector itself, one parameter per element, of the data file's length P.
// The kernel works on theta = sigma * z, built here in doubles, so no per-player work is put on Stan's tape:
//   d lp / d z[i] = sigma * g[i],  d lp / d sigma = sum_i g[i] * z[i],  with g = d lp / d theta from the kernel.
//
// Failures. One at set-up stops the process here: thrown from inside Stan's first evaluation it would be logged
// and the sampler would carry on. One in mid-run reaches Stan as coeval::Failure, a std::runtime_error, which
// Stan does not treat as a rejected proposal: the sampler returns an error and closes its output files, so the
// draws written so far are kept.
#pragma once
#include <stan/math.hpp>
#include "choice_coeval.hpp"
#include <ostream>

namespace choice {
using VecRef = Eigen::Ref<const Eigen::VectorXd>;
using VarRef = Eigen::Ref<const Eigen::Matrix<stan::math::var, -1, 1>>;

// The kernel and its link, made at the first evaluation and ended at exit, when the link tells the helpers to stop
// and prints its timing summary.
struct Shared {
  Kernel kernel;
  coeval::Link link;
  explicit Shared(const char* path) : kernel(path), link(kernel) {}
};

inline Shared& shared(int64_t n) {
  static Shared* made = nullptr;
  if (!made) {
    try {
      const char* path = std::getenv("CHOICE_DATA");
      if (!path) throw std::runtime_error("choice: CHOICE_DATA is not set");
      made = new Shared(path);
      std::atexit([] { delete made; });
    } catch (const std::exception& e) {
      std::fprintf(stderr, "%s; stopping\n", e.what());
      std::_Exit(1);
    }
  }
  if (n != made->kernel.data().P) throw std::runtime_error("choice: z does not have the data file's P elements");
  return *made;
}
}  // namespace choice

inline double choice_ll(const choice::VecRef& z, const double& sigma, const double& beta, const double& tau,
                        std::ostream* pstream__) {
  const int64_t P = z.size();
  choice::Shared& s = choice::shared(P);
  std::vector<double> in(P + 2), out(P + 3);
  for (int64_t i = 0; i < P; ++i) in[i] = sigma * z(i);
  in[P] = beta, in[P + 1] = tau;
  s.link.evaluate(in.data(), out.data());
  return out[P + 2];
}

inline stan::math::var choice_ll(const choice::VarRef& z, const stan::math::var& sigma, const stan::math::var& beta,
                                 const stan::math::var& tau, std::ostream* pstream__) {
  using stan::math::ChainableStack;
  using stan::math::vari;
  const int64_t P = z.size();
  choice::Shared& s = choice::shared(P);
  auto& arena = ChainableStack::instance_->memalloc_;
  vari** vi = arena.alloc_array<vari*>(P + 3);
  double* gr = arena.alloc_array<double>(P + 3);  // the kernel's out: g[P], d beta, d tau, lp
  double* in = arena.alloc_array<double>(P + 2);
  const double sd = sigma.val();
  tbb::parallel_for(tbb::blocked_range<int64_t>(0, P, 4096), [&](const tbb::blocked_range<int64_t>& r) {
    for (int64_t i = r.begin(); i < r.end(); ++i) {
      vi[i] = z(i).vi_;
      in[i] = sd * z(i).val();
    }
  });
  in[P] = beta.val(), in[P + 1] = tau.val();
  s.link.evaluate(in, gr);
  const double lp = gr[P + 2], gb = gr[P], gt = gr[P + 1];
  double gs = 0;
  for (int64_t i = 0; i < P; ++i) {
    gs += gr[i] * z(i).val();
    gr[i] *= sd;
  }
  vi[P] = sigma.vi_, gr[P] = gs;
  vi[P + 1] = beta.vi_, gr[P + 1] = gb;
  vi[P + 2] = tau.vi_, gr[P + 2] = gt;
  return stan::math::make_callback_var(lp, [vi, gr, P](auto& out) {
    const double adj = out.adj();
    tbb::parallel_for(tbb::blocked_range<int64_t>(0, P, 4096), [&](const tbb::blocked_range<int64_t>& r) {
      for (int64_t i = r.begin(); i < r.end(); ++i) vi[i]->adj_ += gr[i] * adj;
    });
    for (int64_t i = P; i < P + 3; ++i) vi[i]->adj_ += gr[i] * adj;
  });
}
