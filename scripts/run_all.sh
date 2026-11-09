#!/usr/bin/env bash
# Sequential, memory-guarded pipeline: AgentJEPA run -> NTP baseline run -> held-out eval of both.
# Each step runs under ajepa.memguard, which kills the process tree if free RAM < 1.5 GB or RSS > 6.5 GB.
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=src PYTHONIOENCODING=utf-8
HOURS=${HOURS:-2.4}
COMMON="--d 320 --n-head 5 --threads 14 --hours $HOURS --eval-every 250 --eval-batches 30 --tok-budget 8192"
GUARD="python -m ajepa.memguard --min-avail-gb 1.5 --max-rss-gb 6.5"

mkdir -p runs/jepa runs/base
$GUARD --log runs/jepa/memguard.log -- python -m ajepa.train --out runs/jepa --jepa 1 $COMMON > runs/jepa/stdout.txt 2>&1
echo "jepa exit=$?"
$GUARD --log runs/base/memguard.log -- python -m ajepa.train --out runs/base --jepa 0 $COMMON > runs/base/stdout.txt 2>&1
echo "base exit=$?"
$GUARD --log runs/eval.memguard.log -- python -m ajepa.eval --ckpt runs/jepa/best.pt runs/base/best.pt \
    --n 150 --max-new 256 --threads 14 --out runs/eval_results.json > runs/eval_stdout.txt 2>&1
echo "eval exit=$?"
echo PIPELINE_DONE
