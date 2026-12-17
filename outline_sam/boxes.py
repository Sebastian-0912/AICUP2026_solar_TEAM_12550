"""把提交檔或定位輸出的多邊形轉成原圖 xyxy，保留原始頂點與索引。"""
import argparse
import collections
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
V42 = ROOT / "reference/20261203_v42_sam2-sam3_latest-localization.json"


def bbox(points):
    if not isinstance(points, list) or len(points) < 3:
        raise ValueError("輪廓至少需要三個點")
    if not all(isinstance(p, list) and len(p) == 2 and
               all(type(t) in (int, float) and math.isfinite(t) for t in p) for p in points):
        raise ValueError("每個點須為兩個有限數值")
    x, y = zip(*points)
    return [min(x), min(y), max(x), max(y)]


def export(data, outdir):
    if not isinstance(data, dict) or not data:
        raise ValueError("請輸入以影像名稱為鍵的非空 JSON 字典")
    objects, counts = {}, collections.Counter()
    for image, rows in data.items():
        if not isinstance(rows, list):
            raise ValueError(f"{image} 沒有物件陣列")
        objects[image] = []
        for index, obj in enumerate(rows):
            try:
                rect = bbox(obj["points"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{image} #{index} 的 points 無效") from exc
            label = obj.get("label")
            counts[label] += 1
            row = dict(index=index, label=label, bbox=rect, points=obj["points"])
            for field in ("reason", "needs_classification"):
                if field in obj:
                    row[field] = obj[field]
            objects[image].append(row)
    outdir.mkdir(parents=True, exist_ok=True)
    with (outdir / "boxes.json").open("x", encoding="utf-8") as f:
        json.dump(objects, f, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    with (outdir / "boxes.csv").open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "index", "label", "xmin", "ymin", "xmax", "ymax",
                         "n_points", "needs_classification"])
        for image, rows in objects.items():
            for row in rows:
                writer.writerow([image, row["index"], row["label"], *row["bbox"],
                                 len(row["points"]), row.get("needs_classification", False)])
    print(f"{len(objects):,} 張影像，{sum(counts.values()):,} 個物件，{dict(counts)}")
    print(outdir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", type=Path, default=V42)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/boxes_v42")
    args = parser.parse_args()
    if any((args.out / name).exists() for name in ("boxes.csv", "boxes.json")):
        parser.error("已經有匯出檔，請用 --out 指定新目錄")
    export(json.loads(args.source.read_text(encoding="utf-8")), args.out)
