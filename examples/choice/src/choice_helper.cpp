// choice_helper: a helper process for the choice kernel. Started on another Mac before the root (R/coeval.R does
// it), it holds the same data and evaluates the choice sets the root assigns it.
// Usage: choice_helper DATA THREADS WIRE      WIRE = tcp:-:PORT:TOKEN or rdma:-:PORT:TOKEN:DEVICE:GID
#include "../cpp/choice_coeval.hpp"
#include <tbb/global_control.h>

int main(int argc, char** argv) {
  if (argc != 4) {
    std::fprintf(stderr, "usage: choice_helper DATA THREADS WIRE\n");
    return 3;
  }
  tbb::global_control threads(tbb::global_control::max_allowed_parallelism, std::atoi(argv[2]));
  try {
    choice::Kernel kernel(argv[1]);
    return coeval::helper_main(kernel, argv[3]);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "choice_helper: %s\n", e.what());
    return 1;
  }
}
