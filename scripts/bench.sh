#!/bin/bash
# Variants differ in one mechanism each (STANDARD-style: n = 3 proofs per variant, same window).
# usage: scripts/bench.sh WINDOW REPS VARIANT...
set -u
W=$1; N=$2; shift 2
mkdir -p runs/bench
for v in "$@"; do
  case $v in
    v0) E="BFP_OPEN=col BFP_LOGUP=inv BFP_GPU=0";;  # baseline
    v1) E="BFP_OPEN=row BFP_LOGUP=inv BFP_GPU=0";;  # + row-major opening
    v2) E="BFP_OPEN=row BFP_LOGUP=gkr BFP_GPU=0";;  # + LogUp-GKR (no inverse commitment)
    v3) E="BFP_OPEN=row BFP_LOGUP=gkr BFP_GPU=1";;  # + GPU Reed-Solomon encoding
    *) echo "unknown $v"; exit 1;;
  esac
  echo "== $v ($E) $(date -u +%FT%TZ)"
  env $E /usr/bin/time -v ./target/release/bfp gpt2 runs/calib --window "$W" --reps "$N" --out "runs/bench/$v${SUF:-}-w$W.json" > "runs/bench/$v${SUF:-}-w$W.log" 2>&1
  echo "exit $?"; grep -E "prove #|verify #|Maximum resident" "runs/bench/$v${SUF:-}-w$W.log"
done
echo DONE
