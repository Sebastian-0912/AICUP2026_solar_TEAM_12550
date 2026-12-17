"""Record the peak GPU memory in use on device 0 while other programs run (all processes together).

Usage: python tools/gpu_poll.py <output file> [interval seconds] [timeline file]     (stop it with SIGTERM or Ctrl-C)
With a timeline file, every sample is appended to it as "<epoch seconds>\t<used MiB>".
Writes "<peak used MiB>\t<used at start MiB>\t<samples>" to the output file every 10 samples and on exit.
Uses torch.cuda.mem_get_info (total - free), so it also works where nvidia-smi is not available.
"""
import signal, sys, time
import torch


def main():
    out = sys.argv[1]
    dt = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5
    used = lambda: (lambda f, t: (t - f) / 2 ** 20)(*torch.cuda.mem_get_info(0))
    start = peak = used()
    n = 0
    stop = []
    tl = open(sys.argv[3], "a") if len(sys.argv) > 3 else None
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
    try:
        while not stop:
            u = used()
            peak = max(peak, u)
            n += 1
            if tl:
                tl.write(f"{time.time():.1f}\t{u:.0f}\n")
                tl.flush()
            if n % 10 == 0:
                open(out, "w").write(f"{peak:.0f}\t{start:.0f}\t{n}\n")
            time.sleep(dt)
    except KeyboardInterrupt:
        pass
    open(out, "w").write(f"{peak:.0f}\t{start:.0f}\t{n}\n")


if __name__ == "__main__":
    main()
