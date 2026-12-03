#!/usr/bin/env Rscript
# Build this Mac's executables of the example into build/<host>/: choice_helper, choice_bench, and the Stan model.
# Usage: Rscript R/build.R [tools|model|all]      (default all; run it on each Mac, binaries are never copied)
# A helper Mac needs only `tools`.
what <- commandArgs(trailingOnly = TRUE)
what <- if (length(what)) what[1] else "all"
here <- normalizePath(file.path(dirname(sub("--file=", "", grep("--file=", commandArgs(), value = TRUE))), ".."))
source(file.path(here, "../../R/coeval.R"))
host <- tolower(system2("hostname", "-s", stdout = TRUE))
out <- file.path(here, "build", host)
dir.create(out, recursive = TRUE, showWarnings = FALSE)
tbb <- file.path(cmdstanr::cmdstan_path(), "stan/lib/stan_math/lib")

cat(coeval_build_id(file.path(here, "cpp", c("choice_kernel.hpp", "choice_coeval.hpp")),
                    file.path(here, "cpp/coeval_build_id.hpp")), "\n")

if (what %in% c("tools", "all")) {
  # the same TBB the Stan model links, so the kernel runs on one scheduler everywhere
  flags <- c("-std=c++17", "-O3", paste0("-I", tbb, "/tbb_2020.3/include"), paste0("-L", tbb, "/tbb"), "-ltbb",
             paste0("-Wl,-rpath,", tbb, "/tbb"), coeval_flags())
  for (tool in c("choice_helper", "choice_bench")) {
    args <- c(flags, file.path(here, "src", paste0(tool, ".cpp")), "-o", file.path(out, tool))
    cat("clang++", args, "\n")
    if (system2("clang++", args) != 0) stop("build step failed", call. = FALSE)
  }
}

if (what %in% c("model", "all")) {
  mod <- cmdstanr::cmdstan_model(
    file.path(here, "choice.stan"),
    user_header = file.path(here, "cpp/choice_ext.hpp"),
    cpp_options = list(stan_threads = TRUE, LDLIBS_OS = "-lrdma"),
    dir = out, force_recompile = TRUE
  )
  cat("model:", mod$exe_file(), "\n")
}
