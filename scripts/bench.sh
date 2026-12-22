#!/bin/bash
# N proofs per variant, on the same window. Needs a build with --features cuda.
# usage: scripts/bench.sh WINDOW REPS VARIANT...
set -u
W=$1; N=$2; shift 2
mkdir -p runs/bench
for v in "$@"; do
  case $v in
    gpu)   E="BFP_GPU=1";;               # the defaults: rate 1/4, 20 bits of proof of work
    rate2) E="BFP_GPU=1 BFP_RATE=1";;    # rate 1/2: faster, larger proof
    pow28) E="BFP_GPU=1 BFP_POW=28";;    # fewer queries: smaller proof
    cpu)   E="BFP_GPU=0";;               # same proof as gpu; takes minutes
    *) echo "unknown $v"; exit 1;;
  esac
  echo "== $v ($E) $(date -u +%FT%TZ)"
  env $E /usr/bin/time -v ./target/release/bfp gpt2 runs/calib --window "$W" --reps "$N" --out "runs/bench/$v${SUF:-}-w$W.json" > "runs/bench/$v${SUF:-}-w$W.log" 2>&1
  echo "exit $?"; grep -E "prove #|verify #|Maximum resident" "runs/bench/$v${SUF:-}-w$W.log"
done
echo DONE
