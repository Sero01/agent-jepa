"""Memory guard: run a command and kill its whole process tree if memory gets low.

Usage:
    python -m ajepa.memguard --min-avail-gb 2.0 --max-rss-gb 7.0 -- python -m ajepa.train ...

Kills the child (and all its descendants) when EITHER
  * system available RAM drops below --min-avail-gb, OR
  * the child tree's total RSS exceeds --max-rss-gb.
Also keeps the machine awake (Windows) while the child runs, so an overnight
run is not interrupted by sleep. Writes a line to --log for every kill decision.
"""
import argparse
import ctypes
import datetime as dt
import subprocess
import sys
import time

import psutil


def keep_awake(on: bool):
    if sys.platform != "win32":
        return
    ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
    flags = ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if on else 0)
    try:
        ctypes.windll.kernel32.SetThreadExecutionState(flags)
    except Exception:
        pass


def tree_rss(p: psutil.Process) -> int:
    total = 0
    for q in [p] + p.children(recursive=True):
        try:
            total += q.memory_info().rss
        except psutil.Error:
            pass
    return total


def kill_tree(p: psutil.Process):
    procs = [p] + p.children(recursive=True)
    for q in procs:
        try:
            q.kill()
        except psutil.Error:
            pass
    psutil.wait_procs(procs, timeout=10)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-avail-gb", type=float, default=2.0)
    ap.add_argument("--max-rss-gb", type=float, default=7.0)
    ap.add_argument("--interval", type=float, default=1.0)
    ap.add_argument("--log", default="memguard.log")
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    if not cmd:
        ap.error("no command given")

    def log(msg):
        line = f"[memguard {dt.datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
        print(line, flush=True)
        with open(a.log, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    keep_awake(True)
    child = subprocess.Popen(cmd)
    p = psutil.Process(child.pid)
    log(f"started pid={child.pid} cmd={' '.join(cmd)} min_avail={a.min_avail_gb}GB max_rss={a.max_rss_gb}GB")
    peak = 0
    try:
        while child.poll() is None:
            avail = psutil.virtual_memory().available / 2**30
            rss = tree_rss(p) / 2**30
            peak = max(peak, rss)
            if avail < a.min_avail_gb or rss > a.max_rss_gb:
                log(f"KILL: available={avail:.2f}GB rss={rss:.2f}GB (limits {a.min_avail_gb}/{a.max_rss_gb})")
                kill_tree(p)
                sys.exit(137)
            time.sleep(a.interval)
    except KeyboardInterrupt:
        kill_tree(p)
        raise
    finally:
        keep_awake(False)
    log(f"child exited code={child.returncode} peak_rss={peak:.2f}GB")
    sys.exit(child.returncode)


if __name__ == "__main__":
    main()
