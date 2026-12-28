"""Persistent GPU job server: loads the streaming engine once, holds reports/ops/gpu.lock, execs .cache/r2/jobs/*.py.

Each job runs in a shared namespace (E = engine, R = repo root). Output goes to jobs/<name>.log, status to <name>.done.
Create jobs/stop to end the server and release the lock.
"""
import contextlib, fcntl, gc, io, sys, time, traceback
from pathlib import Path
import torch

R = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(R / "research/experiments/r2"), str(R / "benchmark")]
sys.dont_write_bytecode = True
JOBS = R / ".cache/r2/jobs"
JOBS.mkdir(parents=True, exist_ok=True)


def main():
    lock = (R / "reports/ops/gpu.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit("reports/ops/gpu.lock is held by another process")
    from engine import Engine
    resident = int(sys.argv[1]) if len(sys.argv) > 1 else 14
    ns = {"E": Engine(resident=resident), "R": R, "torch": torch, "__name__": "job"}
    print("ready", flush=True)
    while True:
        if (JOBS / "stop").exists():
            (JOBS / "stop").unlink()
            break
        todo = sorted(p for p in JOBS.glob("*.py") if not p.with_suffix(".done").exists())
        if not todo:
            time.sleep(0.5)
            continue
        job = todo[0]
        t = time.time()
        with job.with_suffix(".log").open("w", buffering=1) as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            try:
                exec(compile(job.read_text(encoding="utf-8"), str(job), "exec"), ns)
                state = "ok"
            except BaseException:
                traceback.print_exc()
                state = "error"
            print(f"[{state} {time.time() - t:.1f}s, peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB]", flush=True)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        job.with_suffix(".done").write_text(state)
        print(job.stem, state, f"{time.time() - t:.1f}s", flush=True)


main()
