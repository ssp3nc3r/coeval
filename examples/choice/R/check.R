#!/usr/bin/env Rscript
# Check the C++ kernel model against its plain-Stan reference on a small data set (one with a _ref.json).
# Usage: Rscript R/check.R NAME       e.g. NAME = tiny, after Rscript R/make_data.R tiny 2048 8 300 7
# Builds both models as BridgeStan libraries in build/<host>/twin/, then compares the log density and its gradient
# at the initial values and at three points drawn around them. Both libraries read NAME_ref.json; the kernel model
# takes only P from it. The kernel runs in one process here; choice_bench --check covers shared against one process.
name <- commandArgs(trailingOnly = TRUE)[1]
if (is.na(name)) stop("usage: check.R NAME")
here <- normalizePath(file.path(dirname(sub("--file=", "", grep("--file=", commandArgs(), value = TRUE))), ".."))
host <- tolower(system2("hostname", "-s", stdout = TRUE))
twin <- file.path(here, "build", host, "twin")
dir.create(twin, recursive = TRUE, showWarnings = FALSE)
unlink(list.files(twin, full.names = TRUE))  # BridgeStan's make does not see edits to included headers
invisible(file.copy(file.path(here, c("choice.stan", "choice_ref.stan")), twin))

kernel_lib <- bridgestan::compile_model(
  file.path(twin, "choice.stan"),
  stanc_args = "--allow-undefined",
  make_args = c(paste0("USER_HEADER=", file.path(here, "cpp/choice_ext.hpp")), "STAN_THREADS=true", "LDLIBS_OS=-lrdma")
)
plain_lib <- bridgestan::compile_model(file.path(twin, "choice_ref.stan"), make_args = "STAN_THREADS=true")

data <- file.path(here, "data", paste0(name, "_ref.json"))
init <- file.path(here, "data", paste0(name, "_init.json"))
stopifnot(file.exists(c(data, init)))
Sys.setenv(CHOICE_DATA = file.path(here, "data", paste0(name, ".bin")))
Sys.unsetenv("COEVAL_HELPERS")
kernel <- bridgestan::StanModel$new(kernel_lib, data, 1)
plain <- bridgestan::StanModel$new(plain_lib, data, 1)
stopifnot(identical(kernel$param_names(), plain$param_names()))

set.seed(7)
start <- kernel$param_unconstrain_json(paste(readLines(init), collapse = "\n"))
points <- c(list(start), lapply(1:3, function(i) start + rnorm(length(start), 0, 0.3)))
ok <- TRUE
for (i in seq_along(points)) {
  a <- kernel$log_density_gradient(points[[i]])
  b <- plain$log_density_gradient(points[[i]])
  d_lp <- abs(a$val - b$val) / (1 + abs(b$val))
  d_gr <- max(abs(a$gradient - b$gradient) / (1 + abs(b$gradient)))
  pass <- is.finite(d_lp) && is.finite(d_gr) && d_lp < 1e-10 && d_gr < 1e-8
  ok <- ok && pass
  cat(sprintf("point %d: log density %.6f, relative difference %.1e; largest relative gradient difference %.1e: %s\n",
              i, a$val, d_lp, d_gr, if (pass) "PASS" else "FAIL"))
}
quit(status = if (ok) 0 else 1)
