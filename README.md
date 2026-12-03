# coeval: evaluate one function on several Macs at once

A function that is a sum over rows (a likelihood over observations, with its gradient) is evaluated in shares: the
process that needs the answer, the root, sends the inputs to helper processes on other Macs, every process
evaluates a contiguous range of the rows with its own threads, and the root adds the helpers' results to its own.
It was built to make one Stan chain faster than one Mac can run it, but nothing in the library knows about Stan.

It came out of a test on three Mac Studios (2026-12-02). The Macs in the numbers below:

| Mac | Cores used | Link to the root |
|---|---|---|
| Mac Studio M3 Ultra (the root in every test) | 32 | |
| Mac Studio M5 Ultra | 36 | Thunderbolt 5 cable (RDMA or TCP) |
| Mac Studio M2 Ultra | 24 | 10 GbE (TCP) |

## What you write

1. **A kernel**: a class derived from `coeval::Kernel` (`include/coeval/coeval.hpp`) that says how many rows there
   are, how many doubles go in and come out, a hash of its data, how to prepare a range of rows, and how to
   evaluate the current range. Every output must be a sum over rows. The same class runs in the root and in every
   helper, and each process loads the data itself (nothing but inputs and outputs travels).
2. **A helper program**: a `main` that builds the kernel and returns `coeval::helper_main(kernel, wire)`.
3. **In the root**: `coeval::Link link(kernel);` once, then `link.evaluate(in, out)` as often as needed.
4. **A build step on each Mac** that calls `coeval_build_id()` (R) before compiling, and links `-lrdma`.
5. **A launcher** that calls `coeval_start()` (R) before the root and `coeval_stop()` after it.

`examples/choice` is a complete case: a kernel (`cpp/choice_kernel.hpp`), its wrapper (`cpp/choice_coeval.hpp`, 30
lines), the helper (`src/choice_helper.cpp`), a Stan model that calls it (`choice.stan`, `cpp/choice_ext.hpp`) with
its plain-Stan twin, and the build, check and timing scripts.

    Rscript examples/choice/R/make_data.R tiny 2048 8 300 7           # simulate a small data set (M J P G)
    Rscript examples/choice/R/make_data.R full 524288 30 107000 15    # and the one the timings use
    Rscript examples/choice/R/build.R                 # on the root Mac; `build.R tools` on each helper Mac
    Rscript examples/choice/R/check.R tiny            # the kernel against the plain-Stan twin
    Rscript examples/choice/R/run.R bench full --threads 32 --helpers m5-studio:36:0.62
    Rscript examples/choice/R/run.R sample full --threads 32 --helpers m5-studio:36:0.515,m2-studio:24:0.165

A helper is `HOST:THREADS:SHARE`, where HOST is the ssh name of that Mac on the link the messages should use
(`m5-studio` and `m2-studio` stand for yours). Every Mac must see the project at the same path (a shared volume).

## Files

| File | What it is |
|---|---|
| `include/coeval/coeval.hpp` | `Kernel`, `Link` (the root), `helper_main`, the checks and the timers |
| `include/coeval/wire.hpp` | the two transports: RDMA on a Thunderbolt 5 cable, TCP on any link |
| `R/coeval.R` | `coeval_build_id()`, `coeval_flags()`, `coeval_link()`, `coeval_start()`, `coeval_stop()` |
| `tests/run_tests.sh`, `tests/coeval_test.cpp` | 13 cases on one Mac over TCP; run after any change to `include/coeval` |
| `examples/choice/` | the worked example: kernel, helper, Stan model and its plain-Stan twin, build, check and timing scripts |

Needs: macOS with Apple's RDMA library (`-lrdma`, header `infiniband/verbs.h`), clang++ with C++17, R for the
launcher, and ssh between the Macs without a password prompt. RDMA itself needs Thunderbolt 5 at both ends of a
cable; without it the transport is TCP.

## How it behaves

- **Transport.** `coeval_start()` takes RDMA when both Macs have an active RDMA device on the link between them
  (a Thunderbolt 5 cable) and TCP otherwise. A message may be any size; RDMA sends it in pieces of 2 MB.
- **Shares.** Each helper is given a share of the rows, fixed for the run. The root takes the first rows and each
  helper the next, cut on the kernel's block size, and results are added in that order, so a run is repeatable.
  The best share for a helper is its speed over the sum of all speeds, each Mac timed alone on the kernel.
- **Checks.** At start every helper must have the same sizes, data hash and build number as the root. At the first
  evaluation the root also evaluates every helper's rows and each must agree to 1e-10. Every reply carries its
  evaluation's number.
- **Failures.** Setting up a `Link` throws `std::runtime_error`. A failure in mid-run (a helper gone, or silent past
  `COEVAL_TIMEOUT`) drops every helper and throws `coeval::Failure`; the root never carries on alone. In a Stan
  model that ends the sampler with an error and keeps the draws written so far; the example's header shows the
  set-up case, which must stop the process itself.
- **Helpers** serve one root, named by a token, log to a folder all the Macs see (`log_dir` in `coeval_start()`),
  and end when the root says so, when it is gone, or after `COEVAL_IDLE` seconds without a request.

Environment: `COEVAL_HELPERS` (written by `coeval_start()`), `COEVAL_TIMEOUT`, `COEVAL_LOG`, `COEVAL_IDLE`; see the top
of `coeval.hpp`.

## What it costs and gives (measured 2026-12-02 on idle Macs, with the test code this library was extracted from)

- The exchange costs about 0.13 ms per MB each way over RDMA (0.2 to 0.4 ms per evaluation for 107,000 inputs),
  twice that over TCP on the same cable, and about 1 ms per MB on 10 GbE.
- A kernel that takes 47 ms on the M3 Ultra alone (29 ms on the M5 Ultra, 76 ms on the M2 Ultra) ran in 18.6 ms
  shared between the M3 and M5 Ultra, and in 15.7 ms with the M2 Ultra as well (the three-Mac figure comes from
  a copy of the code before it became this library).
- Whatever the caller does outside the kernel is not shared: Stan's own work was 1.9 ms per gradient there.

## State (2026-12-02)

- Checked through the library: the 13 test cases; the example's twin check (2e-13); shared against one process
  with one helper over RDMA and over TCP, with two helpers (RDMA + TCP), and with a 4.8 MB message in three RDMA
  pieces; the sampler with and without a helper.
- Timed through the library, one or two rounds only, before the Macs were needed for a fit: 18.97 ms over RDMA and
  19.15 to 19.20 over TCP with the M5 Ultra, 31.6 with the M2 Ultra, 48.1 alone, against 18.65, 19.10, 31.20 and
  47.2 to 47.6 for the same cases in the test code. Whether the library is really 1 to 2% slower at the root is not
  settled: repeat the two side by side on idle Macs. Not yet timed through the library: three Macs, large
  messages, the sampler.
- Not tested: a cable pulled or a Mac asleep in mid-run (the connections carry keepalive probes); a MacBook Pro as a
  helper.
- RDMA message lengths are rounded up to 64 bytes: the device refused a length that was not a multiple of 16
  ("local protection error").
- One evaluation at a time per process, so one chain per root process.
