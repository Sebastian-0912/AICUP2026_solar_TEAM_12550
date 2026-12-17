"""Are panels rotated more often in the test set than in the training set?

Tilt = angle between the panel edges and the image axes, 0..45 degrees (0 = upright, edges parallel to the image borders).
  labels (train only)   tilt of the longest edge of every label polygon
  image-based (both)    dominant direction of the borders of the visible area (everything that is not the black background),
                        from the gradient of the mask; one value per image; checked against the labels on the training set
Also: share of panels whose long side is horizontal (landscape) or vertical (portrait), from labels (train) and detector boxes (test).
Outputs: outputs/analysis/rotation/{tilt.csv, examples_*.jpg}.  Usage (repo root, env AICUP): python analysis/rotation_check.py
"""
import csv, glob, json, os, sys
import cv2
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import failure_analysis as fa
ROOT = fa.ROOT
OUT = os.path.join(ROOT, "outputs/analysis/rotation")


def image_tilt(gray):
    m = cv2.GaussianBlur((gray > 8).astype(np.float32), (0, 0), 1.5)
    gx, gy = cv2.Sobel(m, cv2.CV_32F, 1, 0), cv2.Sobel(m, cv2.CV_32F, 0, 1)
    w = np.hypot(gx, gy)
    w[:3], w[-3:], w[:, :3], w[:, -3:] = 0, 0, 0, 0           # ignore the image border
    sel = w > 0.05
    if sel.sum() < 200:
        return None, 0.0
    ph = np.arctan2(gy[sel], gx[sel])
    z = (w[sel] * np.exp(4j * ph)).sum()
    return abs(np.degrees(np.angle(z)) / 4), float(abs(z) / w[sel].sum())   # tilt 0..45, coherence 0..1


def poly_tilt(pts):
    p = np.array(pts, float)
    if len(p) < 3:
        return None, None
    e = np.roll(p, -1, 0) - p
    L = np.hypot(e[:, 0], e[:, 1])
    v = e[L.argmax()]
    a = np.degrees(np.arctan2(v[1], v[0])) % 180
    t = a % 90
    return min(t, 90 - t), ("landscape" if (a < 45 or a > 135) else "portrait")


def main():
    os.makedirs(OUT, exist_ok=True)
    groups = {r["frame_id"]: r["group"] for r in csv.DictReader(open(os.path.join(ROOT, "data/supplement/train_groups.csv")))}
    gt = {k: v for k, v in fa.load_gt(os.path.join(ROOT, "data/train")).items() if not k.endswith("#size")}
    v6 = json.load(open(os.path.join(ROOT, "outputs/v6/detections.json")))
    rows = []
    for mod in ("EO", "IR"):
        for f in sorted(glob.glob(os.path.join(ROOT, "data/train", mod, "image/*.jpg"))):
            stem = os.path.basename(f)[:-4]
            t, c = image_tilt(cv2.imread(f).max(2))
            pt = [poly_tilt(o["points"]) for o in gt[f"{mod}/{stem}"]]
            lt = [a for a, _ in pt if a is not None]
            rows.append(dict(set="train", mod=mod, image=stem, site=groups[stem], tilt_img=t, coh=c, n=len(lt),
                             tilt_lab=float(np.median(lt)) if lt else None, landscape=float(np.mean([o == "landscape" for _, o in pt if o])) if lt else None))
        for f in sorted(glob.glob(os.path.join(ROOT, "data/test", mod, "image/*.jpg"))):
            stem = os.path.basename(f)[:-4]
            bgr = cv2.imread(f)
            t, c = image_tilt(bgr.max(2))
            a = bgr.astype(np.int16)
            colour = bool((np.abs(a[..., 0] - a[..., 1]).mean() + np.abs(a[..., 1] - a[..., 2]).mean()) / 2 > 2) if mod == "IR" else False
            objs = v6.get(f"test/{mod}/image/{stem}.jpg", {}).get("objects", [])
            ws = [(o["points"][2][0] - o["points"][0][0], o["points"][2][1] - o["points"][0][1]) for o in objs]
            rows.append(dict(set="test", mod=mod, image=stem, site="colour" if colour else "gray" if mod == "IR" else "", tilt_img=t, coh=c, n=len(objs),
                             tilt_lab=None, landscape=float(np.mean([w > h for w, h in ws])) if ws else None))
    with open(os.path.join(OUT, "tilt.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    tr = [r for r in rows if r["set"] == "train" and r["tilt_img"] is not None and r["tilt_lab"] is not None]
    d = np.array([abs(r["tilt_img"] - r["tilt_lab"]) for r in tr])
    print(f"check of the image-based tilt against the labels (train, {len(tr)} images): median difference {np.median(d):.1f} deg, 90% below {np.percentile(d, 90):.1f} deg, "
          f"correlation {np.corrcoef([r['tilt_img'] for r in tr], [r['tilt_lab'] for r in tr])[0, 1]:.2f}")
    q = lambda v: "  ".join(f"{np.percentile(v, p):5.1f}" for p in (50, 75, 90, 95, 99))

    def line(name, R, key="tilt_img"):
        v = np.array([r[key] for r in R if r[key] is not None])
        if not len(v):
            return
        print(f"   {name:28} images {len(v):5}  tilt percentiles 50/75/90/95/99: {q(v)}   share > 3 deg {np.mean(v > 3):5.1%}  > 5 deg {np.mean(v > 5):5.1%}  > 10 deg {np.mean(v > 10):5.1%}  > 20 deg {np.mean(v > 20):5.1%}")
    print("\ntilt per image, image-based (same method for train and test):")
    for mod in ("EO", "IR"):
        line(f"train {mod}", [r for r in rows if r["set"] == "train" and r["mod"] == mod])
        line(f"test  {mod}", [r for r in rows if r["set"] == "test" and r["mod"] == mod])
    line("test  IR gray", [r for r in rows if r["set"] == "test" and r["site"] == "gray"])
    line("test  IR false-colour", [r for r in rows if r["set"] == "test" and r["site"] == "colour"])
    print("\ntilt per image from the labels (train only):")
    for mod in ("EO", "IR"):
        line(f"train {mod}", [r for r in rows if r["set"] == "train" and r["mod"] == mod], "tilt_lab")
    print("\ntrain per site, image-based (EO / IR): median tilt, share of images > 5 deg, > 10 deg")
    for s in sorted(set(groups.values())):
        out = []
        for mod in ("EO", "IR"):
            v = np.array([r["tilt_img"] for r in rows if r["set"] == "train" and r["mod"] == mod and r["site"] == s and r["tilt_img"] is not None])
            out.append(f"{mod} n={len(v):3} median {np.median(v):4.1f}  >5: {np.mean(v > 5):4.0%}  >10: {np.mean(v > 10):4.0%}")
        print(f"   {s}  " + "   |   ".join(out))
    print("\nlong side of the panels: share that is horizontal (landscape); train = label polygons, test = detector boxes (upright rectangles)")
    for st in ("train", "test"):
        for mod in ("EO", "IR"):
            R = [r for r in rows if r["set"] == st and r["mod"] == mod and r["landscape"] is not None]
            n = sum(r["n"] for r in R)
            sh = sum(r["landscape"] * r["n"] for r in R) / max(n, 1)
            im = np.array([r["landscape"] for r in R])
            print(f"   {st} {mod}: panels {n:6}  landscape {sh:5.1%};  images mostly landscape {np.mean(im > 0.8):5.1%}, mostly portrait {np.mean(im < 0.2):5.1%}, mixed {np.mean((im >= 0.2) & (im <= 0.8)):5.1%}")
    # example pictures: the most tilted images of each set
    for st, mod in (("train", "IR"), ("test", "IR"), ("train", "EO"), ("test", "EO")):
        R = sorted([r for r in rows if r["set"] == st and r["mod"] == mod and r["tilt_img"] is not None], key=lambda r: -r["tilt_img"])
        pick = [R[i] for i in np.linspace(0, len(R) - 1, 12).astype(int)]      # from the most tilted to the least, evenly
        ts = []
        for r in pick:
            im = cv2.imread(os.path.join(ROOT, "data", st, mod, "image", r["image"] + ".jpg"))
            im = cv2.resize(im, (320, 256 if mod == "IR" else 180))
            cv2.putText(im, f"{r['image']} tilt {r['tilt_img']:.0f}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
            ts.append(im)
        cv2.imwrite(os.path.join(OUT, f"examples_{st}_{mod}.jpg"), np.vstack([np.hstack(ts[i:i + 6]) for i in (0, 6)]), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print("\nwrote", os.path.relpath(OUT, ROOT))


if __name__ == "__main__":
    main()
