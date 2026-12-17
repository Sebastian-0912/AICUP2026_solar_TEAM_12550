"""Fit v42 models using the original training programs and cached train proposals."""
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zipfile

HERE = Path(__file__).resolve().parent
EPOCHS = {"plain": 8, "position": 8, "position_long": 32}
BASELINE = "sam_sam2_full_all_unionfree3"
EDGE_DIR = Path("outputs/localization_round2_20261201/edges")
SELECTOR_DIR = Path("outputs/localization_ensemble_20261202")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE.parent / "data",
                        help="Directory containing train/ and supplement/train_groups.csv")
    parser.add_argument("--work", required=True, type=Path, help="New run directory")
    parser.add_argument("--model", required=True,
                        choices=["selector", "prepare", *EPOCHS, "all"])
    args = parser.parse_args()
    data = args.data.expanduser().resolve()
    work = args.work.expanduser().resolve()
    use_edges = args.model != "selector"
    use_selector = args.model in ("selector", "all")
    group_file = data / "supplement/train_groups.csv"
    if not group_file.is_file():
        parser.error(f"Missing {group_file}")
    for mod in ("EO", "IR"):
        for name in (("label", "image") if use_edges else ("label",)):
            directory = data / "train" / mod / name
            if not directory.is_dir():
                parser.error(f"Missing {directory}")
    if work.exists():
        parser.error(f"Use a new --work directory to avoid overwriting files: {work}")
    if work.is_relative_to(data) or work.is_relative_to(HERE / "analysis"):
        parser.error("Keep --work outside the source and training data directories")
    for k, v in {"OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "1",
                 "OPENBLAS_NUM_THREADS": "1"}.items():
        os.environ.setdefault(k, v)
    if args.model in (*EPOCHS, "all"):
        import torch
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            parser.error("The original CNN trainer requires CUDA and BF16. Use --model prepare for CPU checks.")
    work.mkdir(parents=True)
    scripts = work / "analysis"
    shutil.copytree(HERE / "analysis", scripts, ignore=shutil.ignore_patterns("__pycache__"))
    (work / "data/supplement").mkdir(parents=True)
    shutil.copyfile(group_file, work / "data/supplement/train_groups.csv")
    (work / "data/train").symlink_to(data / "train", target_is_directory=True)
    with zipfile.ZipFile(HERE / "train_inputs.zip") as archive:
        for member in archive.namelist():
            edge_file = member == f"outputs/localization_refine_20261201/predictions/{BASELINE}.json"
            sel_file = (member == "outputs/localization_fusion_20261202/scan_train.json"
                        or member.startswith(f"{SELECTOR_DIR}/candidates/train/"))
            if (edge_file and use_edges) or (sel_file and use_selector):
                archive.extract(member, work)

    sys.path.insert(0, str(scripts))
    import localization_refine as lr
    if lr.ROOT != work:
        raise RuntimeError("Unexpected module search path")
    with group_file.open(encoding="utf-8-sig") as fh:
        groups = {r["frame_id"]: r["group"] for r in csv.DictReader(fh)}
    gt = {k: v for k, v in lr.fa.load_gt(str(data / "train")).items() if not k.endswith("#size")}
    if len(gt) != 2092 or any(key.split("/")[1] not in groups for key in gt):
        raise ValueError("Expected 2,092 training annotations and their site assignments")
    lr.write(lr.OUT / "gt.json", gt)
    lr.write(lr.OUT / "protocol.json", dict(groups=groups, calibration_groups=sorted(lr.CALIBRATION)))
    print(f"{len(gt)} images, {sum(map(len,gt.values()))} GT objects", flush=True)
    timings = {}

    def run(name, script, *options):
        start = time.monotonic()
        subprocess.run([sys.executable, "-B", str(scripts / script), *options], cwd=work, check=True)
        timings[name] = time.monotonic() - start
        lr.write(work / "elapsed_seconds.json", timings)
        print(f"{name} took {timings[name]:.2f} s", flush=True)

    if use_selector:
        run("selector", "localization_ensemble_select.py")
        print(work / SELECTOR_DIR / "selector.joblib", flush=True)
    if use_edges:
        pred = json.loads((lr.OUT / f"predictions/{BASELINE}.json").read_text())
        if gt.keys() != pred.keys():
            raise ValueError("Training proposals and labels refer to different images")
        start = time.monotonic()
        lr.evaluate(BASELINE, pred, sorted(pred))
        timings["match_gt"] = time.monotonic() - start
        run("prepare", "localization_edges.py", "prepare")
        for variant, epochs in EPOCHS.items():
            if args.model in (variant, "all"):
                run(variant, "localization_edges.py", "train", "--variant", variant,
                    "--folds", "all", "--epochs", str(epochs))
                print(work / EDGE_DIR / ("" if variant == "plain" else variant) / "foldall.pt")


if __name__ == "__main__":
    main()
