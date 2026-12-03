#!/usr/bin/env Rscript
# Simulate choice sets for the coeval example and write them for the C++ kernel and for Stan.
# Usage: Rscript R/make_data.R NAME M J P G [SEED]
# Writes data/NAME.bin (the kernel's file), data/NAME.json (choice.stan: P only), data/NAME_init.json, and, when
# M * J is at most 2e5, data/NAME_ref.json (everything, for choice_ref.stan).
args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 5) stop("usage: make_data.R NAME M J P G [SEED]")
name <- args[1]
M <- as.integer(args[2]); J <- as.integer(args[3]); P <- as.integer(args[4]); G <- as.integer(args[5])
seed <- if (length(args) > 5) as.integer(args[6]) else 1L
stopifnot(M >= 512, J >= 2, P >= J, G >= 1)
set.seed(seed)
root <- normalizePath(file.path(dirname(sub("--file=", "", grep("--file=", commandArgs(), value = TRUE))), ".."))
out <- file.path(root, "data")
dir.create(out, showWarnings = FALSE)

# Gauss-Hermite rule for a standard normal (Golub-Welsch)
gauss_hermite <- function(n) {
  if (n == 1) return(list(node = 0, logw = 0))
  off <- sqrt(seq_len(n - 1))
  A <- matrix(0, n, n)
  A[cbind(1:(n - 1), 2:n)] <- off
  A[cbind(2:n, 1:(n - 1))] <- off
  e <- eigen(A, symmetric = TRUE)
  o <- order(e$values)
  list(node = e$values[o], logw = log(e$vectors[1, o]^2))
}
gh <- gauss_hermite(G)

# truth, and one choice per set by the Gumbel-max rule
sigma <- 0.7; beta <- 0.5; tau <- 0.8
z <- rnorm(P)
player <- matrix(sample.int(P, M * J, replace = TRUE), M, J)
x <- matrix(rnorm(M * J), M, J)
u <- sigma * z[player] + (beta + tau * rnorm(M)) * x
dim(u) <- c(M, J)
chosen <- max.col(u - log(-log(matrix(runif(M * J), M, J))), ties.method = "first")
swap <- function(a) {  # put the chosen alternative first
  first <- a[, 1]
  idx <- cbind(seq_len(M), chosen)
  a[, 1] <- a[idx]
  a[idx] <- first
  a
}
player <- swap(player)
x <- swap(x)

con <- file(file.path(out, paste0(name, ".bin")), "wb")
for (v in c(M, J, P, G)) writeBin(c(as.integer(v), 0L), con, size = 4L)  # each as a little-endian int64
writeBin(as.integer(t(player)) - 1L, con, size = 4L)
writeBin(as.double(t(x)), con, size = 8L)
writeBin(gh$node, con, size = 8L)
writeBin(gh$logw, con, size = 8L)
close(con)

cmdstanr::write_stan_json(list(P = P), file.path(out, paste0(name, ".json")))
init <- list(z = rnorm(P, 0, 0.5), sigma = 0.9, beta = 0.3, tau = 0.6)
cmdstanr::write_stan_json(init, file.path(out, paste0(name, "_init.json")))
if (M * J <= 2e5) {
  cmdstanr::write_stan_json(
    list(P = P, M = M, J = J, G = G, player = player, x = x, node = gh$node, logw = gh$logw),
    file.path(out, paste0(name, "_ref.json"))
  )
}
cat(sprintf("wrote %s/%s.bin: M=%d J=%d P=%d G=%d, %.0f MB\n", out, name, M, J, P, G,
            file.size(file.path(out, paste0(name, ".bin"))) / 1e6))
