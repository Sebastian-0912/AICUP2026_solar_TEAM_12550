"""由單張原圖或一個影像目錄推論太陽能板輪廓。預設完整執行 PRB、ensemble 與 v42 修正。"""
import argparse
from functools import lru_cache
from pathlib import Path
import subprocess
import sys

from boxes import ROOT, export
from prepare import ASSETS, verify

PRB = "baseline/prb/runs/train/pv/weights/best.pt"
sys.path.insert(0, str(ROOT / "analysis"))
from localization import common, legacy


def detect(source, run, device):
    """沿用 2026-12-02 test 的 PRB 設定，直接讀取原始 EO 或 IR。"""
    prb = ROOT / "baseline/prb"
    subprocess.run([
        sys.executable, str(prb / "detect.py"),
        "--weights", str(ROOT / PRB), "--source", str(source),
        "--img-size", "1280", "--conf-thres", "0.05", "--iou-thres", "0.45",
        "--device", device, "--no-trace", "--save-txt", "--save-conf", "--nosave",
        "--project", str(run), "--name", "detector",
    ], cwd=prb, check=True)


@lru_cache(maxsize=1)
def cleanup_rule():
    return legacy.module("train_geometry_eval").load_cleanup()


def initial(image, txt, modality):
    """重用原始 prepare() 的過濾、輪廓轉換及去重流程，另保留低信心框供補框。"""
    fa = legacy.module("failure_analysis")
    geometry = legacy.module("train_geometry_eval")
    polygon = legacy.module("poly_refine").refine
    to_poly = legacy.module("tiou").to_poly
    h, w = image.shape[:2]
    raw = legacy.module("complete_boxes").load_raw(txt, w, h) if txt.is_file() else []
    rects = fa.apply({modality: raw}, {label: 0.25 for label in fa.CLASSES})[modality]
    gray = image.max(axis=2)
    objects = []
    for obj in rects:
        points = polygon(gray, obj["box"], **geometry.KW[modality])
        objects.append(dict(obj, points=[[round(x, 1), round(y, 1)] for x, y in points]))
    if objects:
        changes, _ = cleanup_rule()([to_poly(o["points"]) for o in objects],
                                    [o["label"] for o in objects])
        objects = [o for i, o in enumerate(objects)
                   if changes.get(i) not in ("group", "fragment", "double")]
    return objects, raw


def ensemble(image, path, modality, objects, raw, work):
    refine = legacy.module("refine_auto").refine
    accepted = refine(image, objects, modality, fold="all", shape_mode="native",
                      recall_policy="selected", raw_candidates=raw,
                      rotation_mode="auto", rescue_mode="auto")
    if not accepted:
        raise ValueError(f"{path} 沒有初始實例可精修")
    combined, trace = legacy.module("refine_auto_ensemble").refine_ensemble(
        image, accepted, modality, path, sam2_cache=work / "independent_sam2.json")
    common.write_json(work / "ensemble_trace.json", trace)
    return combined


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True, help="單張影像或同一模態的資料夾")
    parser.add_argument("--modality", choices=["EO", "IR"], required=True)
    parser.add_argument("--out", type=Path, required=True, help="套件 outputs 下的新目錄")
    parser.add_argument("--stage", choices=["initial", "ensemble", "final"], default="final")
    parser.add_argument("--cpu", action="store_true", help="只支援 --stage initial")
    args = parser.parse_args()
    if args.cpu and args.stage != "initial":
        parser.error("SAM 與邊線 CNN 需要 CUDA，CPU 請搭配 --stage initial")
    source, out = args.image.resolve(strict=True), args.out.resolve()
    if not out.is_relative_to(ROOT / "outputs") or out.exists():
        parser.error("--out 必須是此資料夾 outputs 下尚未存在的目錄")
    paths = sorted(source.iterdir()) if source.is_dir() else [source]
    paths = [p for p in paths if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}]
    if not paths or len({p.stem for p in paths}) != len(paths):
        parser.error("找不到影像，或有影像主檔名重複")
    if source.is_dir() and len(paths) != sum(p.is_file() and not p.name.startswith(".") for p in source.iterdir()):
        parser.error("請使用只含 jpg、jpeg、png 或 bmp 的影像目錄")
    verify({k: v for k, v in ASSETS["bundled"].items()
            if k == PRB or k.startswith("outputs/localization_")})
    common.install_inference_guard()
    import cv2
    import torch
    if not args.cpu and not torch.cuda.is_available():
        parser.error("找不到 CUDA 裝置。可用 --stage initial --cpu 試跑前段。")
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    if args.stage != "initial":
        common.verify_resources()
        # Cache only the model, never the embedding of the previous image.
        lr = legacy.module("localization_refine")
        lr.sam_model = lru_cache(maxsize=2)(lr.sam_model)
        legacy.module("refine_boxes").sam_model = lr.sam_model
    out.mkdir(parents=True)
    detect(source, out, "cpu" if args.cpu else "0")
    results = {}
    for i, path in enumerate(paths, 1):
        key = f"{args.modality}/{path.stem}"
        work = out / "work" / key
        work.mkdir(parents=True)
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"影像無法讀取 {path}")
        txt = out / "detector/labels" / (path.stem + ".txt")
        objects, raw = initial(image, txt, args.modality)
        common.write_json(work / "initial.json", objects)
        if args.stage != "initial":
            objects = ensemble(image, path, args.modality, objects, raw, work)
            common.write_json(work / "ensemble.json", objects)
        if args.stage == "final":
            from localization import refine
            objects, trace = refine(image, objects, args.modality, path, workdir=work / "v42")
            common.write_json(work / "trace.json", trace)
        results[key] = objects
        common.write_json(work / "objects.json", objects)
        print(f"{i}/{len(paths)} {key}  {len(objects)}", flush=True)
    common.write_json(out / "geometry.json", results)
    export(results, out)


if __name__ == "__main__":
    main()
