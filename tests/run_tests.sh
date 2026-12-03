#!/bin/zsh
# Tests of the library on one Mac (TCP on 127.0.0.1): run after any change to include/coeval.
# Each case must give the result named; the script exits 1 if any does not. RDMA needs two Macs: the example's
# R/run.R bench covers it.
cd "$(dirname "$0")/.." || exit 1
# Binaries and logs go to COEVAL_TEST_DIR if it is set, else to a temporary folder that is removed at the end.
if [[ -n $COEVAL_TEST_DIR ]]; then out=$COEVAL_TEST_DIR; mkdir -p $out
else out=$(mktemp -d); trap 'rm -rf $out' EXIT; fi
flags=(-std=c++17 -O2 -Iinclude -lrdma)
clang++ $flags -DCOEVAL_BUILD_ID=0x1111ULL tests/coeval_test.cpp -o $out/test_a || exit 1
clang++ $flags -DCOEVAL_BUILD_ID=0x2222ULL tests/coeval_test.cpp -o $out/test_b || exit 1
port=$((30000 + RANDOM % 5000))
bad=0
# case NAME EXPECTED-EXIT EXPECTED-TEXT ROOT-ARGS -- HELPER-COMMAND-AND-ARGS (one helper per following --)
run_case() {
  local name=$1 want=$2 text=$3; shift 3
  local root=() spec=() pids=() n=0
  while [[ $# -gt 0 && $1 != -- ]]; do root+=($1); shift; done
  while [[ $# -gt 0 ]]; do
    shift; local share=$1; shift
    local cmd=()
    while [[ $# -gt 0 && $1 != -- ]]; do cmd+=($1); shift; done
    port=$((port + 1)); n=$((n + 1))
    local wire=tcp:-:$port:77$n
    $cmd[1] ${cmd[2,5]} $wire ${cmd[6,-1]} > $out/helper_$n.log 2>&1 &
    pids+=($!)
    spec+=($share@tcp:127.0.0.1:$port:77$n)
  done
  if [[ $name == *killed* ]]; then (sleep 0.6; kill -KILL $pids[1]) &; fi
  if [[ $name == *frozen* ]]; then (sleep 0.6; kill -STOP $pids[1]) &; fi
  local got
  got=$(COEVAL_HELPERS=${(j:,:)spec} COEVAL_TIMEOUT=2 COEVAL_IDLE=20 $out/test_a root $root 2>/dev/null); local rc=$?
  sleep 0.3
  local left=0
  for p in $pids; do if kill -0 $p 2>/dev/null; then [[ $name == *frozen* || $name == *nothing* ]] || left=$((left + 1)); kill -KILL $p 2>/dev/null; fi; done
  if [[ $rc == $want && $got == *$text* && $left == 0 ]]; then echo "ok    $name"
  else echo "WRONG $name: exit $rc (want $want), helpers left $left, said: $got"; bad=1; fi
}
A=$out/test_a; B=$out/test_b
run_case "alone"                              0 "PASS"                  40960 1000 5 20
run_case "one helper"                         0 "helpers=1 wires=tcp"   40960 1000 5 20 -- 0.4 $A helper 40960 1000 5
run_case "two helpers"                        0 "PASS"                  40960 1000 5 20 -- 0.3 $A helper 40960 1000 5 -- 0.3 $A helper 40960 1000 5
run_case "a 9.6 MB message (above the buffer)" 0 "PASS"                 40960 1200000 5 5 -- 0.5 $A helper 40960 1200000 5
run_case "rows not a multiple of the block"   0 "PASS"                  40999 1000 5 20 -- 0.37 $A helper 40999 1000 5
run_case "helper with other data"             1 "holds different data"  40960 1000 5 20 -- 0.4 $A helper 40960 1000 6
run_case "helper of another build"            1 "built from different"  40960 1000 5 20 -- 0.4 $B helper 40960 1000 5
run_case "helper that computes something else" 2 "computes something else" 40960 1000 5 20 -- 0.4 $A helper 40960 1000 5 wrong
run_case "second helper computes something else" 2 "helper 2 computes"  40960 1000 5 20 -- 0.3 $A helper 40960 1000 5 -- 0.3 $A helper 40960 1000 5 wrong
run_case "helper killed in mid-run"           2 "did not reply"         40960 1000 5 5000 -- 0.4 $A helper 40960 1000 5
run_case "second of two helpers killed"       2 "did not reply"         40960 1000 5 5000 -- 0.3 $A helper 40960 1000 5 -- 0.3 $A helper 40960 1000 5
run_case "helper frozen in mid-run"           2 "timeout"               40960 1000 5 5000 -- 0.4 $A helper 40960 1000 5
# here the root never connects: the helpers would wait 120 s for it, and the script ends them
run_case "shares that leave the root nothing" 1 "leave the root no rows" 40960 1000 5 20 -- 0.6 $A helper 40960 1000 5 -- 0.5 $A helper 40960 1000 5
[[ $bad == 0 ]] && echo "all tests passed" || { echo "TESTS FAILED"; exit 1; }
