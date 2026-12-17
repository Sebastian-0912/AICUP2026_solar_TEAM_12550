"""Check the package or a new v42 training run using only the standard library."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

BASE = Path(__file__).resolve().parent


def digest(path):
    h = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", type=Path, help="Check the outputs of train.py")
    options = ap.parse_args()
    failed = []

    def check(root, rel, expected):
        src = root / rel
        ok = src.is_file() and digest(src) == expected
        if not ok:
            failed.append(str(src))
        print("OK" if ok else "DIFF/MISSING", rel)

    if options.work is None:
        for line in (BASE / "SHA256SUMS").read_text().splitlines():
            expected, rel = line.split("  ", 1)
            check(BASE, rel, expected)
    else:
        work = options.work.resolve()
        timing = work / "elapsed_seconds.json"
        if not timing.is_file():
            ap.error("Missing elapsed_seconds.json. Select a completed run directory.")
        stages = json.loads(timing.read_text())
        if not {"selector", "prepare"}.intersection(stages):
            ap.error("No selector or edge preparation stage in this directory")
        ref = json.loads((BASE / "evidence/verification.json").read_text())
        for rel, value in ref["files"].items():
            if "localization_ensemble_" in rel and "selector" not in stages:
                continue
            if "localization_round2_" in rel and "prepare" not in stages:
                continue
            check(work, rel, value["original_sha256"])
        for rel, expected in ref["weight_digests_in_v42_bbox"].items():
            if rel.endswith(".pt"):
                variant = Path(rel).parent.name
                if ("plain" if variant == "edges" else variant) in stages:
                    check(work, rel, expected)
    if failed:
        raise SystemExit(f"{len(failed)} file(s) missing or different")


if __name__ == "__main__":
    main()
