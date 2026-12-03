# coeval.R: build and launch helpers for a coeval evaluation. Source it from a project's own scripts:
#   source("<path to coeval>/R/coeval.R")
#
#   coeval_build_id(sources, header)     write the header that defines COEVAL_BUILD_ID, before compiling on each Mac
#   coeval_flags()                       compiler and linker flags for a program that includes coeval
#   job <- coeval_start(helpers)         start one helper per entry and return what the root needs
#   system2(root, args, env = c(job$env, ...))
#   coeval_stop(job)                     make sure every helper of this job has ended; returns what they printed
#
# Run from the root Mac. A helper is reached by an ssh name that resolves to its address on the link the messages
# should use (an ssh config entry per cable or network), without a password prompt. Its executable is that Mac's
# own build.

coeval_home <- local({
  file <- NULL
  for (i in seq_len(sys.nframe())) if (!is.null(sys.frame(i)$ofile)) file <- sys.frame(i)$ofile
  normalizePath(file.path(dirname(file), ".."))
})

# The number root and helpers compare at start. `sources`: every file whose edit changes what is computed (the
# kernel and anything it includes); coeval's own headers and the compiler's version are added. It is the same on
# every Mac that has the same sources and compiler, and the header is rewritten only when the number changes.
coeval_build_id <- function(sources, header, compiler = "clang++") {
  own <- file.path(coeval_home, "include/coeval", c("coeval.hpp", "wire.hpp"))
  stopifnot(file.exists(c(sources, own)))
  parts <- tempfile()
  writeLines(c(unname(tools::md5sum(c(sources, own))), system2(compiler, "--version", stdout = TRUE)[1]), parts)
  id <- sprintf("#define COEVAL_BUILD_ID 0x%sULL", substr(tools::md5sum(parts), 1, 16))
  unlink(parts)
  text <- c("// Written by coeval_build_id() from the kernel's and coeval's sources and the compiler's version; never",
            "// edited by hand.", "#pragma once", id)
  if (!file.exists(header) || !identical(readLines(header), text)) writeLines(text, header)
  invisible(id)
}

# Flags for clang++ (C++17). The transport needs Apple's RDMA library; a Stan model takes it as LDLIBS_OS.
coeval_flags <- function() c(paste0("-I", file.path(coeval_home, "include")), "-lrdma")

# How this Mac and a helper reach each other: addresses, interfaces, and the RDMA device on each end ("" if the
# link has none with an active port). A Thunderbolt bridge's device belongs to one of its member interfaces.
coeval_link <- function(host) {
  on <- function(where, cmd) {
    if (is.null(where)) suppressWarnings(system(cmd, intern = TRUE, ignore.stderr = TRUE))
    else suppressWarnings(system2("ssh", c(where, shQuote(cmd)), stdout = TRUE, stderr = FALSE))
  }
  interface_to <- function(where, address) {
    sub(".*interface: *", "", grep("interface:", on(where, paste("/sbin/route -n get", address)), value = TRUE))
  }
  device <- function(where, interface) {
    members <- interface
    if (startsWith(interface, "bridge")) {
      members <- sub(".*member: *([a-z0-9]+).*", "\\1",
                     grep("member:", on(where, paste("/sbin/ifconfig", interface)), value = TRUE))
    }
    for (m in members) {
      if (any(grepl("PORT_ACTIVE", on(where, paste0("/usr/bin/ibv_devinfo -d rdma_", m))))) return(paste0("rdma_", m))
    }
    ""
  }
  helper_ip <- sub("^hostname ", "", grep("^hostname ", system2("ssh", c("-G", host), stdout = TRUE), value = TRUE))
  root_if <- interface_to(NULL, helper_ip)
  if (!length(root_if)) stop("no route to ", host, call. = FALSE)
  root_ip <- sub(".*inet ([0-9.]+) .*", "\\1", grep("inet ", on(NULL, paste("/sbin/ifconfig", root_if)), value = TRUE))[1]
  helper_if <- interface_to(host, root_ip)
  if (!length(helper_if)) stop("cannot reach ", host, " by ssh", call. = FALSE)
  list(host = host, helper_ip = helper_ip, root_ip = root_ip, root_if = root_if, helper_if = helper_if,
       root_device = device(NULL, root_if), helper_device = device(host, helper_if))
}

# Start the helpers. `helpers` is a list with one entry per helper:
#   list(host = "m5-studio", share = 0.62, command = c("/path/on/that/Mac/helper", "arg", ...))
# where share is the part of the rows that helper evaluates and command is its program and arguments; the wire it
# must listen on is added as the last argument (the program passes it to coeval::helper_main).
# wire: "auto" takes RDMA when both ends have an active RDMA device on the link and TCP otherwise; "rdma" or "tcp"
# forces one; one value for all helpers or one each.
# Each helper gets a port and a token of this job's own and logs to log_dir/helper_<token>.log. log_dir must be a
# folder every Mac sees at the same path; without the argument it is taken from the environment variable
# COEVAL_LOG_DIR.
# Returns a list: env (the COEVAL_HELPERS=... setting for the root), and host, wire, pid, log per helper.
coeval_start <- function(helpers, wire = "auto", log_dir = NULL) {
  if (is.null(log_dir)) log_dir <- Sys.getenv("COEVAL_LOG_DIR")
  if (!nzchar(log_dir)) stop("give log_dir, or set COEVAL_LOG_DIR: a folder every Mac sees at the same path", call. = FALSE)
  dir.create(log_dir, recursive = TRUE, showWarnings = FALSE)
  wire <- rep_len(wire, length(helpers))
  stopifnot(length(helpers) >= 1, wire %in% c("auto", "rdma", "tcp"))
  job <- list(host = character(), wire = character(), pid = character(), log = character())
  spec <- character()
  for (i in seq_along(helpers)) {
    h <- helpers[[i]]
    stopifnot(is.character(h$host), is.numeric(h$share), h$share > 0, h$share < 1, is.character(h$command))
    link <- coeval_link(h$host)
    rdma <- nzchar(link$root_device) && nzchar(link$helper_device)
    if (wire[i] == "rdma" && !rdma) stop("no active RDMA device on both ends of the link to ", h$host, call. = FALSE)
    w <- if (wire[i] == "auto") (if (rdma) "rdma" else "tcp") else wire[i]
    port <- sample(20000:29999, 1)
    token <- sample.int(.Machine$integer.max, 1)
    address <- function(ip, device) paste0(w, ":", ip, ":", port, ":", token, if (w == "rdma") paste0(":", device, ":0"))
    log <- file.path(log_dir, paste0("helper_", token, ".log"))
    start <- paste("nohup", paste(shQuote(c(h$command, address("-", link$helper_device))), collapse = " "), ">",
                   shQuote(log), "2>&1 & echo $!")
    pid <- system2("ssh", c(h$host, shQuote(start)), stdout = TRUE)
    if (!length(pid) || !grepl("^[0-9]+$", pid[1])) stop("could not start the helper on ", h$host, call. = FALSE)
    job$host[i] <- h$host; job$wire[i] <- w; job$pid[i] <- pid[1]; job$log[i] <- log
    spec[i] <- paste0(format(h$share, scientific = FALSE), "@", address(link$helper_ip, link$root_device))
  }
  job$env <- paste0("COEVAL_HELPERS=", paste(spec, collapse = ","))
  job
}

# After the root has ended. Helpers end by themselves; one that has not is stopped by its process id, so no other
# job's helper is touched. Returns the lines the helpers printed, and removes logs that are empty.
coeval_stop <- function(job) {
  Sys.sleep(0.3)
  said <- character()
  for (i in seq_along(job$host)) {
    system2("ssh", c(job$host[i], shQuote(paste("kill", job$pid[i], "2>/dev/null"))), stdout = FALSE, stderr = FALSE)
    lines <- if (file.exists(job$log[i])) readLines(job$log[i], warn = FALSE) else character()
    if (length(lines)) said <- c(said, paste0(job$host[i], ": ", lines)) else unlink(job$log[i])
  }
  said
}
