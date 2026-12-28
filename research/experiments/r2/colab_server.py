"""Colab counterpart of server.py: same job protocol (/content/jobs/*.py run in one namespace), whole model on the GPU, no lock file."""
import contextlib, gc, sys, time, traceback
from pathlib import Path
import torch

ROOT = Path("/content"); JOBS = ROOT / "jobs"; JOBS.mkdir(exist_ok=True)
sys.path[:0] = [str(ROOT / "r2")]; sys.dont_write_bytecode = True


def main():
    from engine import Engine
    path = str(sorted((Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots").iterdir())[0])          # weights and tokenizer only; the hub library refuses such a folder
    ns = {"E": Engine(path, resident=36), "R": ROOT, "torch": torch, "MODEL": path, "__name__": "job"}
    print("ready", flush=True)
    while not (JOBS / "stop").exists():
        todo = sorted(p for p in JOBS.glob("*.py") if not p.with_suffix(".done").exists())
        if not todo: time.sleep(0.5); continue
        job = todo[0]; t = time.time()
        with job.with_suffix(".log").open("w", buffering=1) as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            try: exec(compile(job.read_text(encoding="utf-8"), str(job), "exec"), ns); state = "ok"
            except BaseException: traceback.print_exc(); state = "error"
            print(f"[{state} {time.time() - t:.1f}s, peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB]", flush=True)
        gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); job.with_suffix(".done").write_text(state); print(job.stem, state, f"{time.time() - t:.1f}s", flush=True)


main()
