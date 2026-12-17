"""用已保存的 v42 幾何、分類與原因紀錄重建提交檔並比對 SHA-256。此步不跑模型。"""
import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys

from boxes import ROOT, V42, bbox
from prepare import ASSETS, sha256, verify


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def indexed(records):
    index = {(r["image"], r["index"]): r for r in records}
    if len(index) != len(records):
        raise ValueError("分類或原因紀錄有重複索引")
    return index


def rebuild(path):
    labels = read(ROOT / "reference/classification_completion.json")
    if sha256(path) != labels["source_sha256"]:
        raise ValueError("幾何檔 SHA-256 和 v42 不一致，無法按索引安全套用既有分類")
    pending = indexed(labels["records"])
    reasons = indexed(read(ROOT / "reference/reason_predictions.json")["records"])
    result = {}
    for key, objects in read(path).items():
        modality, stem = key.split("/")
        image = f"test/{modality}/image/{stem}.jpg"
        width, height = {"EO": (1920, 1080), "IR": (640, 512)}[modality]
        result[image] = []
        for i, obj in enumerate(objects):
            xmin, ymin, xmax, ymax = bbox(obj["points"])
            if not (0 <= xmin < xmax <= width and 0 <= ymin < ymax <= height):
                raise ValueError(f"{key} #{i} 外接框無效")
            label = obj.get("label")
            if obj.get("needs_classification") or label not in ("crack", "hotspot", "solar_panel"):
                record = pending.pop((key, i))
                if record["label_before"] != label:
                    raise ValueError(f"{key} #{i} 的分類前標籤不符")
                label = record["label"]
            output = {"label": label, "points": obj["points"]}
            if label in ("crack", "hotspot"):
                reason = reasons.pop((image, i))
                if reason["label"] != label:
                    raise ValueError(f"{key} #{i} 的原因類別不符")
                output["reason"] = reason["reason"]
            result[image].append(output)
    if pending or reasons:
        raise ValueError("部分分類或原因紀錄未被使用")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", type=Path, default=ROOT / "reference/geometry.json")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/rebuilt_v42.json")
    args = parser.parse_args()
    verify({k: v for k, v in ASSETS["bundled"].items()
            if k.startswith(("reference/", "data/evaluation_kit/"))})
    result = rebuild(args.geometry)
    payload = json.dumps(result, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
    if payload != V42.read_bytes():
        raise SystemExit("重建結果與原 v42 不一致")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as f:
        f.write(payload)
    print("與原始 v42 逐位元組相同", sha256(args.output), flush=True)
    print(dict(Counter(o["label"] for records in result.values() for o in records)), flush=True)
    subprocess.run([sys.executable, str(ROOT / "data/evaluation_kit/make_submission.py"),
                    "--check", str(args.output)], check=True)


if __name__ == "__main__":
    main()
