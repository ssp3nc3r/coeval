#!/usr/bin/env Rscript
# Time the example from the root Mac and add one row per run to logs/<mode>_<data>.csv.
#   Rscript R/run.R bench  NAME --threads 32 [--helpers HOST:THREADS:SHARE[,HOST:THREADS:SHARE ...]] [--reps 200]
#   Rscript R/run.R sample NAME --threads 32 [--helpers ...] [--iter 30]
#   options for both: --rounds N (default 1), --wire auto|rdma|tcp (default auto; one value, or one per helper)
# bench times the kernel alone (src/choice_bench.cpp) and checks the shared result against one process; sample times
# the Stan model per gradient over a short warmup run. Without --helpers this Mac works alone.
# A helper is HOST:THREADS:SHARE, HOST being its ssh name on the link the messages should use, for example
#   --helpers m5-studio:36:0.515,m2-studio:24:0.165
# Helper logs and the sampler's temporary output go to COEVAL_LOG_DIR, or to logs/ here; every Mac must see that
# folder, and this project, at the same path. Time on idle Macs, one configuration at a time.
args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 2 || !args[1] %in% c("bench", "sample")) stop("usage: run.R bench|sample NAME [options]")
mode <- args[1]
name <- args[2]
opt <- list(threads = "32", helpers = "", reps = "200", rounds = "1", iter = "30", wire = "auto")
rest <- args[-(1:2)]
for (f in rest[startsWith(rest, "--")]) {
  key <- sub("^--", "", f)
  if (!key %in% names(opt)) stop("unknown option ", f)
  opt[[key]] <- rest[which(rest == f) + 1]
}
here <- normalizePath(file.path(dirname(sub("--file=", "", grep("--file=", commandArgs(), value = TRUE))), ".."))
source(file.path(here, "../../R/coeval.R"))
host <- tolower(system2("hostname", "-s", stdout = TRUE))
exe <- function(h, x) file.path(here, "build", h, x)
data <- file.path(here, "data", paste0(name, ".bin"))
stopifnot(file.exists(data))
scratch <- Sys.getenv("COEVAL_LOG_DIR", file.path(here, "logs"))
dir.create(scratch, recursive = TRUE, showWarnings = FALSE)
dir.create(file.path(here, "logs"), showWarnings = FALSE)

helpers <- list()
for (h in strsplit(opt$helpers, ",")[[1]]) {
  part <- strsplit(h, ":")[[1]]
  stopifnot(length(part) == 3)
  # the helper's executables are in the build folder named after its own host name
  name_there <- tolower(system2("ssh", c(part[1], "hostname -s"), stdout = TRUE, stderr = FALSE))
  if (!length(name_there)) stop("cannot reach ", part[1], " by ssh", call. = FALSE)
  helpers[[length(helpers) + 1]] <- list(
    host = part[1], name = name_there, threads = part[2], share = as.numeric(part[3]),
    command = c(exe(name_there, "choice_helper"), data, part[2])
  )
}
field <- function(key) vapply(helpers, function(h) as.character(h[[key]]), "")

# Run the root, with the helpers started before it and checked after it. Returns every output line.
launch <- function(cmd, cmd_args, env = character()) {
  job <- if (length(helpers)) coeval_start(helpers, wire = strsplit(opt$wire, ",")[[1]], log_dir = scratch) else NULL
  out <- suppressWarnings(system2(cmd, cmd_args, stdout = TRUE, stderr = TRUE, env = c(env, job$env)))
  if (!is.null(job)) {
    said <- coeval_stop(job)
    if (length(said)) cat(said, sep = "\n")
  }
  if (!is.null(attr(out, "status"))) {
    cat(out, sep = "\n")
    stop("run failed", call. = FALSE)
  }
  list(out = out, wire = if (is.null(job)) "none" else paste(job$wire, collapse = "+"))
}

# the value of key in the last line that starts with tag
value <- function(lines, tag, key) {
  line <- grep(paste0("^", tag, " [a-z_]+="), lines, value = TRUE)
  m <- regmatches(line[length(line)], regexpr(paste0("(?<= ", key, "=)[^ ]+"), line[length(line)], perl = TRUE))
  if (length(m)) m else NA
}
number <- function(...) as.numeric(value(...))

add_row <- function(run, row) {
  file <- file.path(here, "logs", paste0(mode, "_", name, ".csv"))
  first <- list(time = format(Sys.time(), "%Y-%m-%d %H:%M:%S"), host = host, threads = as.numeric(opt$threads),
                helpers = paste(field("name"), collapse = "+"), wire = run$wire,
                helper_threads = paste(field("threads"), collapse = "+"), share = paste(field("share"), collapse = "+"))
  last <- list(ms_send = number(run$out, "coeval", "ms_send"), ms_local = number(run$out, "coeval", "ms_local"),
               ms_wait = number(run$out, "coeval", "ms_wait"),
               ms_helper = gsub(",", "+", value(run$out, "coeval", "ms_helper")))
  row <- as.data.frame(c(first, row, last))
  write.table(row, file, sep = ",", row.names = FALSE, col.names = !file.exists(file), append = file.exists(file))
  print(row[, -1], row.names = FALSE, width = 220)
}

for (round in seq_len(as.integer(opt$rounds))) {
  if (mode == "bench") {
    run <- launch(exe(host, "choice_bench"), c(data, opt$threads, opt$reps, if (length(helpers)) "--check"))
    if (length(helpers) && !any(grepl("check: .*PASS", run$out))) stop("shared and one-process results differ", call. = FALSE)
    add_row(run, list(ms_median = number(run$out, "choice_bench", "ms_median"),
                      ms_min = number(run$out, "choice_bench", "ms_min"),
                      ms_max = number(run$out, "choice_bench", "ms_max")))
  } else {
    csv <- file.path(scratch, sprintf("sample_%s_%d_%d.csv", name, Sys.getpid(), round))
    run <- launch(exe(host, "choice"),
                  c("sample", paste0("num_warmup=", opt$iter), "num_samples=0", "save_warmup=1", "algorithm=hmc",
                    "engine=nuts", "max_depth=6", paste0("num_threads=", opt$threads), "data",
                    paste0("file=", file.path(here, "data", paste0(name, ".json"))),
                    paste0("init=", file.path(here, "data", paste0(name, "_init.json"))), "random", "seed=11",
                    "output", paste0("file=", csv), "sig_figs=6"),
                  paste0("CHOICE_DATA=", data))
    lines <- readLines(csv)
    secs <- as.numeric(sub(".*?([0-9.]+) seconds \\(Warm-up\\).*", "\\1", grep("\\(Warm-up\\)", lines, value = TRUE)))
    body <- lines[!startsWith(lines, "#")]
    leap <- as.numeric(vapply(strsplit(body[-1], ",", fixed = TRUE), `[`, "", 5))
    gradients <- sum(leap) + length(leap)
    unlink(csv)
    add_row(run, list(gradients = gradients, ms_per_gradient = 1e3 * secs / gradients,
                      ms_kernel = number(run$out, "coeval", "ms_total")))
  }
}
