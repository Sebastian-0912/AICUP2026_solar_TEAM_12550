"""Run a Python script and report its wall time and peak GPU memory.

Usage: python tools/measure.py <label> <script.py> [arguments of the script ...]
Appends one line to the file named by the environment variable MEASURE_LOG (default: logs/measure.tsv):
  label <TAB> seconds <TAB> peak allocated GPU memory (MiB) <TAB> peak reserved GPU memory (MiB) <TAB> exit status <TAB> start time (epoch seconds)
The GPU numbers cover the PyTorch process of the script itself (torch.cuda.max_memory_allocated / max_memory_reserved).
"""
import os, runpy, sys, time


def main():
    label, script = sys.argv[1], sys.argv[2]
    log = os.environ.get("MEASURE_LOG", "logs/measure.tsv")
    log = os.path.abspath(log)
    os.makedirs(os.path.dirname(log), exist_ok=True)
    sys.argv = sys.argv[2:]
    sys.path.insert(0, os.path.dirname(os.path.abspath(script)))
    t0, status = time.time(), 0
    try:
        runpy.run_path(script, run_name="__main__")
    except SystemExit as e:
        status = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
    except BaseException:
        import traceback
        traceback.print_exc()
        status = 1
    alloc = reserved = 0.0
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available() and torch.cuda.is_initialized():
        alloc, reserved = torch.cuda.max_memory_allocated() / 2 ** 20, torch.cuda.max_memory_reserved() / 2 ** 20
    with open(log, "a") as f:
        f.write(f"{label}\t{time.time() - t0:.1f}\t{alloc:.0f}\t{reserved:.0f}\t{status}\t{t0:.1f}\n")
    sys.exit(status)


if __name__ == "__main__":
    main()
