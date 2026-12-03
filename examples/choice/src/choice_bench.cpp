// choice_bench: time the choice kernel alone, without Stan, through the same link the model uses.
// Usage: choice_bench DATA THREADS REPS [--check]     (COEVAL_HELPERS and the rest as in coeval.hpp)
// --check also evaluates every choice set in this process and prints the largest difference.
#include "../cpp/choice_coeval.hpp"
#include <tbb/global_control.h>
#include <random>

int main(int argc, char** argv) {
  if (argc < 4) {
    std::fprintf(stderr, "usage: choice_bench DATA THREADS REPS [--check]\n");
    return 3;
  }
  const int threads = std::atoi(argv[2]), reps = std::atoi(argv[3]);
  const bool check = argc > 4 && std::string(argv[4]) == "--check";
  tbb::global_control gc(tbb::global_control::max_allowed_parallelism, threads);
  try {
    choice::Kernel kernel(argv[1]);
    const int64_t P = kernel.data().P;
    std::mt19937_64 rng(20261202);
    std::normal_distribution<double> normal(0.0, 0.7);
    std::vector<double> in(P + 2), out(P + 3);
    for (int64_t i = 0; i < P; ++i) in[i] = normal(rng);
    in[P] = 0.5, in[P + 1] = 0.8;
    {
      coeval::Link link(kernel);
      for (int i = 0; i < 3; ++i) link.evaluate(in.data(), out.data());
      link.stats = coeval::Stats();
      link.stats.helper.assign(link.helpers(), 0.0);
      std::vector<double> ms(reps);
      for (int i = 0; i < reps; ++i) {
        const double t0 = coeval::seconds_now();
        link.evaluate(in.data(), out.data());
        ms[i] = 1e3 * (coeval::seconds_now() - t0);
      }
      std::sort(ms.begin(), ms.end());
      std::printf("choice_bench threads=%d reps=%d helpers=%d ms_min=%.4f ms_median=%.4f ms_max=%.4f lp=%.17g\n",
                  threads, reps, link.helpers(), ms.front(), ms[reps / 2], ms.back(), out[P + 2]);
    }  // the link ends here: the helpers stop and the timing summary is printed
    if (check) {
      std::vector<double> all(P + 3);
      kernel.range(0, kernel.rows());
      kernel.eval(in.data(), all.data());
      double worst = 0;
      for (int64_t i = 0; i < P + 3; ++i) worst = std::max(worst, std::fabs(out[i] - all[i]) / (1 + std::fabs(all[i])));
      std::printf("choice_bench check: largest relative difference from one process %.3g: %s\n", worst,
                  worst < 1e-10 ? "PASS" : "FAIL");
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "choice_bench: %s\n", e.what());
    return 1;
  }
  return 0;
}
