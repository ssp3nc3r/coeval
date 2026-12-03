// choice_coeval.hpp: the choice kernel as a coeval::Kernel, so its choice sets can be shared between Macs.
//   in  = theta[P], beta, tau                                   (P + 2 doubles)
//   out = d lp / d theta[P], d lp / d beta, d lp / d tau, lp    (P + 3 doubles), each a sum over choice sets
// The data file is named by CHOICE_DATA in the Stan model and by an argument in the helper and the bench.
#pragma once
#include "coeval_build_id.hpp"
#include "../../../include/coeval/coeval.hpp"
#include "choice_kernel.hpp"

namespace choice {

class Kernel : public coeval::Kernel {
 public:
  explicit Kernel(const std::string& path) : d_(load_data(path)) {}
  const Data& data() const { return d_; }
  int64_t rows() const override { return d_.M; }
  int64_t block() const override { return choice::block; }
  int inputs() const override { return int(d_.P + 2); }
  int outputs() const override { return int(d_.P + 3); }
  uint64_t data_id() const override { return d_.id; }
  void range(int64_t r0, int64_t r1) override { plan_ = make_plan(d_, r0, r1); }
  void eval(const double* in, double* out) override {
    const int64_t P = d_.P;
    out[P + 2] = choice::eval(plan_, in, in[P], in[P + 1], out, &out[P], &out[P + 1]);
  }

 private:
  Data d_;
  Plan plan_;
};

}  // namespace choice
