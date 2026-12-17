"""All-image red outlines, actual review records and separate GT diagnostics."""
import argparse, concurrent.futures, hashlib, json, sys
from pathlib import Path
import cv2
import numpy as np
from shapely.geometry import Polygon
from shapely.strtree import STRtree
from .common import ROOT, AUDIT_OUT as OUT, read_json as read, write_json as write, sha, configuration, no_gt
from . import legacy as _legacy
from .scene import tiou__to_poly as to_poly
from .scene import audit_visual__geometry_hash as geometry_hash
from .scene import side_repair__side_error as side_error
from .evaluate import match

def draw(image, objects, color, ids=False):
    result = image.copy()
    for (index, obj) in enumerate(objects):
        poly = to_poly(obj['points'])
        pp = np.rint(np.asarray(poly.exterior.coords)).astype('int32')
        cv2.polylines(result, [pp], True, color, 4, cv2.LINE_AA)
        if ids:
            (x, y) = map(round, poly.representative_point().coords[0])
            cv2.putText(result, str(index), (x, y), 0, 0.42, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(result, str(index), (x, y), 0, 0.42, color, 1, cv2.LINE_AA)
    return result

def prepare_one(job):
    (key, objects, old, hint, folder, ordinal) = job
    cv2.setNumThreads(1)
    (m, s) = key.split('/')
    image = cv2.imread(str(ROOT / f'data/test/{m}/image/{s}.jpg'))
    (h, w) = image.shape[:2]
    polys = [to_poly(o['points']) for o in objects]
    median = float(np.median([p.area for p in polys])) if polys else 0.0
    final = draw(image, objects, (48, 48, 255), False)
    cv2.imwrite(str(folder / f'native/{m}_{s}.jpg'), final, [cv2.IMWRITE_JPEG_QUALITY, 95])
    flags = {}
    tree = STRtree(polys) if polys else None
    overlaps = []
    for (i, p) in enumerate(polys):
        for j in tree.query(p):
            j = int(j)
            if j <= i:
                continue
            q = polys[j]
            fraction = p.intersection(q).area / min(p.area, q.area)
            if fraction >= 0.08:
                overlaps.append(dict(indexes=[i, j], fraction=float(fraction)))
    if overlaps:
        flags['overlapping_instances'] = overlaps
    coarse = [i for (i, p) in enumerate(polys) if p.area >= 1.65 * median]
    if coarse:
        flags['large_instances'] = coarse
    invalid = []
    for (i, o) in enumerate(objects):
        pp = np.asarray(o['points'], float)
        if len(pp) < 3 or not np.isfinite(pp).all() or (not Polygon(pp).is_valid) or (pp[:, 0] < 0).any() or (pp[:, 1] < 0).any() or (pp[:, 0] > w).any() or (pp[:, 1] > h).any():
            invalid.append(i)
    if invalid:
        flags['invalid_geometry'] = invalid
    cover = np.zeros((h, w), np.uint8)
    background = []
    for (i, p) in enumerate(polys):
        shape = np.rint(np.asarray(p.exterior.coords)).astype('int32')
        cv2.fillPoly(cover, [shape], 1)
        (a, b, c, d) = p.bounds
        (a, b) = (max(0, int(a)), max(0, int(b)))
        (c, d) = (min(w, int(c) + 1), min(h, int(d) + 1))
        mask = np.zeros((d - b, c - a), np.uint8)
        if not mask.size:
            continue
        cv2.fillPoly(mask, [shape - [a, b]], 1)
        fraction = float(((image[b:d, a:c].max(2) > 8) & (mask > 0)).sum() / max((mask > 0).sum(), 1))
        if fraction < 0.85:
            background.append(dict(index=i, foreground_fraction=fraction))
    if background:
        flags['background_intrusion'] = background
    fg = image.max(2) > 8
    residual = (fg & (cv2.dilate(cover, np.ones((3, 3), np.uint8)) == 0)).astype('uint8')
    stats = cv2.connectedComponentsWithStats(residual, connectivity=8)[2]
    gaps = []
    for (x, y, ww, hh, area) in stats[1:]:
        camera = min(x, y, w - x - ww, h - y - hh) <= 1
        if area >= max(24, (0.015 if camera else 0.1) * median) and min(ww, hh) >= 3:
            gaps.append(dict(bounds=[int(x), int(y), int(x + ww), int(y + hh)], area=int(area), camera=bool(camera)))
    if gaps:
        flags['uncovered_foreground'] = gaps
    if hint and hint['confidence'] >= 0.8:
        skew = [dict(index=i, max_angle=float(side_error(p, hint, w, h))) for (i, p) in enumerate(polys) if p.area >= 256 and side_error(p, hint, w, h) >= 7]
        if skew:
            flags['side_direction'] = skew
    (tw, th) = (960, 590)
    tile = np.zeros((th, tw, 3), np.uint8)
    scale = min(tw / w, (th - 42) / h)
    (nw, nh) = (round(w * scale), round(h * scale))
    (x, y) = ((tw - nw) // 2, 42 + (th - 42 - nh) // 2)
    tile[y:y + nh, x:x + nw] = cv2.resize(final, (nw, nh), interpolation=cv2.INTER_AREA)
    text = f'{ordinal:04d} {key} {len(objects)} objects | flags {len(flags)}'
    cv2.putText(tile, text, (10, 28), 0, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(folder / f'tiles/{m}_{s}.jpg'), tile, [cv2.IMWRITE_JPEG_QUALITY, 94])
    return dict(image=key, ordinal=ordinal, sheet=(ordinal - 1) // 8 + 1, geometry_sha256=geometry_hash(objects), before=len(old), after=len(objects), automatic_flags=flags, status='pending', review_note=None, method=None, native=f'native/{m}_{s}.jpg')

def prepare_main():
    from .common import no_gt
    sys.addaudithook(no_gt)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--predictions', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--workers', type=int, default=4)
    args = ap.parse_args()
    predictions = read(args.predictions)
    input_hash = sha(args.predictions)
    old = read(ROOT / 'outputs/localization_ensemble_20261202/predictions/refined_test_all.json')
    scan = read(ROOT / 'outputs/localization_audit_20261202/scan_test.json')
    assert set(predictions) == set(old) and len(predictions) == 1392
    for name in ['native', 'tiles', 'sheets']:
        (args.output / name).mkdir(parents=True, exist_ok=True)
    jobs = [(key, predictions[key], old[key], scan[key]['scene_grid'], args.output, i + 1) for (i, key) in enumerate(sorted(predictions))]
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = []
        for (n, row) in enumerate(pool.map(prepare_one, jobs)):
            rows.append(row)
            if (n + 1) % 100 == 0:
                print('full review prepared', n + 1, flush=True)
    for start in range(0, len(rows), 8):
        sheet = np.zeros((590 * 4, 960 * 2, 3), np.uint8)
        for (offset, row) in enumerate(rows[start:start + 8]):
            tile = cv2.imread(str(args.output / f"tiles/{row['image'].replace('/', '_')}.jpg"))
            (y, x) = divmod(offset, 2)
            sheet[y * 590:(y + 1) * 590, x * 960:(x + 1) * 960] = tile
        cv2.imwrite(str(args.output / f'sheets/sheet_{start // 8 + 1:03d}.jpg'), sheet, [cv2.IMWRITE_JPEG_QUALITY, 95])
    assert sha(args.predictions) == input_hash, 'Predictions changed during review preparation'
    write(args.output / 'review.json', rows)
    write(args.output / 'manifest.json', dict(images=len(rows), sheets=(len(rows) + 7) // 8, predictions=str(args.predictions), predictions_sha256=input_hash, passed=False, all_entries_pending=True, policy='Actual visual review required; automatic flags are not proof of errors or absence of errors.'))
    print('all1392 review prepared; no visual approvals recorded', flush=True)


def _diagnose(args):
    args.output.mkdir(parents=True, exist_ok=True)
    gt_path = ROOT / 'outputs/localization_refine_20261201/gt.json'
    gt = read(gt_path)
    before = read(args.previous / 'refined_train_all.json')
    after = read(args.predictions / 'refined_train_all.json')
    old_metrics = read(args.previous / 'metrics_per_image.json')
    new_metrics = read(args.predictions / 'metrics_per_image.json')
    rows = []
    for key in gt:
        for (i, (a, b)) in enumerate(zip(old_metrics[key]['final']['per_gt'], new_metrics[key]['final']['per_gt'])):
            rows.append(dict(image=key, gt_index=i, before=a, after=b, delta=b - a))
    selected = {}

    def add(row, reason):
        key = (row['image'], row['gt_index'])
        if key not in selected:
            selected[key] = dict(row, reasons=[])
        selected[key]['reasons'].append(reason)
    for row in sorted([r for r in rows if r['delta'] < -1e-10], key=lambda r: r['delta'])[:24]:
        add(row, 'largest regression versus previous reviewed candidate')
    for row in sorted([r for r in rows if r['delta'] > 1e-10], key=lambda r: -r['delta'])[:12]:
        add(row, 'largest improvement versus previous reviewed candidate')
    for row in sorted([r for r in rows if 0 < r['after'] < 0.9], key=lambda r: r['after'])[:24]:
        add(row, 'lowest nonzero final GT overlap')
    by_key = {(r['image'], r['gt_index']): r for r in rows}
    for (key, i) in [('EO/train_0760', 19), ('EO/train_0692', 0), ('EO/train_0350', 5), ('EO/train_0332', 14), ('EO/train_0732', 0), ('IR/train_0546', 0)]:
        if (key, i) in by_key:
            add(by_key[key, i], 'user example or photo-cut regression guard')
    pairs = {}
    tiles = []
    cases = []
    for (number, ((key, i), row)) in enumerate(selected.items(), 1):
        if key not in pairs:
            gps = [to_poly(o['points']) for o in gt[key]]
            pairs[key] = []
            for data in [before, after]:
                pairs[key].append({gi: pi for (gi, pi, _, _) in match(gps, [to_poly(o['points']) for o in data[key]])})
        (m, s) = key.split('/')
        image = cv2.imread(str(ROOT / f'data/train/{m}/image/{s}.jpg'))
        target = to_poly(gt[key][i]['points'])
        (xmin, ymin, xmax, ymax) = target.bounds
        extent = max(xmax - xmin, ymax - ymin, 24) * 1.4
        (cx, cy) = target.centroid.coords[0]
        (x0, y0) = (cx - extent / 2, cy - extent / 2)
        scale = 400 / extent
        transform = np.float32([[scale, 0, -x0 * scale], [0, scale, -y0 * scale]])
        panels = []
        points = [gt[key][i]['points']]
        for (stage, data) in enumerate([before, after]):
            index = pairs[key][stage].get(i)
            points.append(data[key][index]['points'] if index is not None else None)
        for (label, pts, color) in zip(['GT (red)', 'Previous candidate (cyan)', 'Final candidate (red)'], points, [(32, 32, 255), (255, 220, 0), (32, 32, 255)]):
            panel = cv2.warpAffine(image, transform, (400, 400), borderValue=(20, 20, 20))
            if pts is not None:
                cv2.polylines(panel, [np.rint((np.asarray(pts) - [x0, y0]) * scale).astype('int32')], True, color, 3, cv2.LINE_AA)
            bar = np.full((32, 400, 3), 20, np.uint8)
            cv2.putText(bar, label, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 240, 240), 1, cv2.LINE_AA)
            panels.append(np.vstack([bar, panel]))
        title = np.full((56, 1200, 3), 20, np.uint8)
        cv2.putText(title, f"{number:03d} {key} GT#{i} | IoU {row['before']:.6f} -> {row['after']:.6f} | delta {row['delta']:+.6f}", (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (240, 240, 240), 1, cv2.LINE_AA)
        cv2.putText(title, ' / '.join(row['reasons']), (8, 47), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (210, 210, 210), 1, cv2.LINE_AA)
        tile = np.vstack([title, np.hstack(panels)])
        filename = f"{number:03d}_{key.replace('/', '_')}_gt{i}.jpg"
        cv2.imwrite(str(args.output / filename), tile, [cv2.IMWRITE_JPEG_QUALITY, 96])
        tiles.append(tile)
        cases.append(dict(row, file=filename))
    for start in range(0, len(tiles), 2):
        page = np.vstack(tiles[start:start + 2])
        cv2.imwrite(str(args.output / f'sheet_{start // 2 + 1:03d}.jpg'), page, [cv2.IMWRITE_JPEG_QUALITY, 96])
    write(args.output / 'cases.json', cases)
    write(args.output / 'manifest.json', dict(predictions_sha256=sha(args.predictions / 'refined_train_all.json'), previous_sha256=sha(args.previous / 'refined_train_all.json'), gt_sha256=sha(gt_path), cases=len(cases), pairing='Greedy one-to-one descending polygon IoU with deterministic ties, identical to metrics', inspected=False, note='Rendered only. Actual review must be recorded separately. Existing GT read solely for this diagnostic.'))
    print('train diagnostic cases', len(cases), 'sheets', (len(tiles) + 1) // 2, flush=True)

def diagnose_main():
    p=argparse.ArgumentParser(description='Separate GT/previous/final train diagnostic photos')
    p.add_argument('--predictions',type=Path,required=True)
    p.add_argument('--previous',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    _diagnose(p.parse_args())

def record_main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--directory', type=Path, required=True)
    ap.add_argument('--first', type=int, required=True)
    ap.add_argument('--last', type=int, required=True)
    ap.add_argument('--flags', default='{}')
    args = ap.parse_args()
    manifest = read(args.directory / 'manifest.json')
    assert sha(Path(manifest['predictions'])) == manifest['predictions_sha256']
    flags = json.loads(args.flags)
    rows = read(args.directory / 'review.json')
    keys = {r['image'] for r in rows if args.first <= r['sheet'] <= args.last}
    assert set(flags) <= keys
    for row in rows:
        if row['image'] not in keys:
            continue
        row['status'] = 'flagged' if row['image'] in flags else 'overview_pass'
        row['review_note'] = flags.get(row['image'], 'Actual indexed full-image view inspected; no obvious extra, missing, merged or crossing instance seen at this overview scale. Native subpixel precision is not established.')
        row['method'] = 'Codex actual visual inspection of each indexed image on the saved contact sheet'
    write(args.directory / 'review.json', rows)
    with (args.directory / 'review_events.jsonl').open('a') as stream:
        stream.write(json.dumps(dict(first=args.first, last=args.last, flags=flags, reviewed_images=sorted(keys), predictions_sha256=manifest['predictions_sha256']), ensure_ascii=False) + '\n')
    print({s: sum((r['status'] == s for r in rows)) for s in ['pending', 'overview_pass', 'flagged', 'resolved']})
