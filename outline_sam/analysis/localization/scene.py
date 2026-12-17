"""Consolidated scene policies; functions retain descriptive source-family prefixes."""
from . import common as _common
from . import legacy as _legacy
from shapely.geometry import box as box
from shapely.geometry import Polygon as Polygon
from shapely.ops import unary_union as unary_union
from collections import defaultdict as defaultdict
import numpy as np
import cv2 as cv2
from shapely.geometry import MultiPoint as MultiPoint
import hashlib as hashlib
import json as json
import sys as sys
from pathlib import Path as Path
from itertools import combinations as combinations
_frozen_failure_analysis = _legacy.module('failure_analysis')
_frozen_localization_audit_grid = _legacy.module('localization_audit_grid')
_frozen_localization_audit_semantic_context = _legacy.module('localization_audit_semantic_context')
_frozen_localization_camera_recovery = _legacy.module('localization_camera_recovery')
_frozen_localization_camera_semantic = _legacy.module('localization_camera_semantic')
_frozen_localization_instance_resegment = _legacy.module('localization_instance_resegment')
_frozen_localization_recall = _legacy.module('localization_recall')
_frozen_localization_refine = _legacy.module('localization_refine')
_frozen_localization_shape_sam = _legacy.module('localization_shape_sam')
_frozen_sam2_auto = _legacy.module('sam2_auto')
_frozen_sam2_auto_eval = _legacy.module('sam2_auto_eval')
_frozen_sam_auto_fusion = _legacy.module('sam_auto_fusion')

# ============================================================================
# tiou
# ============================================================================
"""Local implementation of the official F1_TIoU localization score.

Follows data/evaluation_kit/README.md section 3.1 (points -> polygon) and section 5 (TIoU).
Returns per-class R/P/F1 plus per-GT r(g) and per-prediction s(p) for failure analysis.

gt / pred format: {image_key: [{"label": str, "points": [[x, y], ...]}, ...]}
"""
tiou__CLASSES = ('solar_panel', 'hotspot', 'crack')

def tiou__to_poly(points):
    """Kit section 3.1: 2 points = axis-aligned rectangle; >=3 = polygon; invalid -> buffer(0); area 0 -> None."""
    try:
        if len(points) == 2:
            ((x0, y0), (x1, y1)) = points
            p = box(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
        elif len(points) >= 3:
            p = Polygon(points)
            if not p.is_valid:
                p = p.buffer(0)
        else:
            return None
    except Exception:
        return None
    return p if p.area > 0 else None




# ============================================================================
# recall_edges
# ============================================================================
"""Image/detector-supported splitting of narrow IR panel strips at photo edges."""





# ============================================================================
# complete_boxes
# ============================================================================
"""Automatically supplement existing panel polygons; no GT files are read.

  python analysis/complete_boxes.py --image image.jpg --boxes refined.json       --raw-labels detector_conf005.txt --modality IR --output complete.json

Raw YOLO labels use the frozen model class order and confidence >=0.05. New
geometry-only proposals carry needs_classification=true; defect classification
and reason generation must handle them downstream. Existing objects are intact.
"""
complete_boxes__COMPLETE = 'cc_small_split_seam_inside'

def complete_boxes__load_raw(path, width, height):
    result = []
    for line in path.read_text().splitlines():
        values = line.split()
        if len(values) < 6:
            raise ValueError('Raw YOLO labels must include saved confidences')
        label = _frozen_failure_analysis.NAMES[int(float(values[0]))]
        (xc, yc, w, h, confidence) = map(float, values[1:6])
        box = [max(0.0, (xc - w / 2) * width), max(0.0, (yc - h / 2) * height), min(width, (xc + w / 2) * width), min(height, (yc + h / 2) * height)]
        if box[2] - box[0] >= 1 and box[3] - box[1] >= 1:
            result.append(dict(label=label, conf=confidence, box=box))
    return result



# ============================================================================
# glare_guard
# ============================================================================
"""Image-only protection against masks deleting large overexposed panel areas.

No annotations, class labels or image identifiers are inputs. Thresholds are
fixed image/area heuristics, not fitted on the illustrated object's GT.
"""
glare_guard__BRIGHT_MIN = 240
glare_guard__MIN_REMOVED = 0.02
glare_guard__MIN_BRIGHT_REMOVED = 0.02
glare_guard__BRIGHT_SHARE = 0.5

def glare_guard__raster_roi(image, points):
    p = tiou__to_poly(points)
    (height, width) = image.shape[:2]
    (a, b, c, d) = p.bounds
    (a, b) = (max(0, int(np.floor(a))), max(0, int(np.floor(b))))
    (c, d) = (min(width, int(np.ceil(c)) + 1), min(height, int(np.ceil(d)) + 1))
    mask = np.zeros((d - b, c - a), np.uint8)
    q = (np.asarray(points) - [a, b]) * 256
    cv2.fillPoly(mask, [np.rint(q).astype(np.int32)], 1, shift=8)
    return (p, (a, b, c, d), mask)


def glare_guard__protect_glare(image, original, proposed):
    """Keep the prior polygon if a shrink discards a large, mostly white region."""
    (p, q) = (tiou__to_poly(original), tiou__to_poly(proposed))
    removed = p.difference(q).area
    info = dict(rejected=False, removed_fraction=float(removed / p.area))
    if removed / p.area < glare_guard__MIN_REMOVED:
        return (proposed, info)
    (p, (a, b, c, d), mask) = glare_guard__raster_roi(image, original)
    other = np.zeros_like(mask)
    pp = (np.asarray(proposed) - [a, b]) * 256
    cv2.fillPoly(other, [np.rint(pp).astype(np.int32)], 1, shift=8)
    radius = max(1, min(4, int(np.sqrt(p.area) * 0.015)))
    core = cv2.erode(mask, np.ones((2 * radius + 1, 2 * radius + 1), np.uint8))
    deleted = (core > 0) & (other == 0)
    bright = image[b:d, a:c].min(2) >= glare_guard__BRIGHT_MIN
    count = int(deleted.sum())
    white = int((deleted & bright).sum())
    info.update(removed_core_pixels=count, bright_removed_pixels=white, bright_share=float(white / max(count, 1)), bright_removed_fraction=float(white / max(mask.sum(), 1)))
    reject = count >= 16 and white / max(count, 1) >= glare_guard__BRIGHT_SHARE and (white / max(mask.sum(), 1) >= glare_guard__MIN_BRIGHT_REMOVED)
    info['rejected'] = bool(reject)
    return (original if reject else proposed, info)


# ============================================================================
# shape_refine
# ============================================================================
"""Image-supported frame-line correction for large, frame-clipped EO panels.

The local edge CNN cannot search far enough when a detector rectangle misses
a tilted side by tens of pixels. This optional branch searches complete white
frame ridges. It keeps a variable number of sides and clips to the image plane.
No labels, GT points, frame IDs or manual corner selections enter inference.
"""

def shape_refine__ridge_scores(gray, a, u, n, length, d0, d1, radius):
    t = np.linspace(0.12, 0.88, 48)
    offsets = d0[:, None] * (1 - t) + d1[:, None] * t
    xy = a + t[None, :, None] * length * u + offsets[:, :, None] * n

    def sample(delta):
        q = xy + delta * n
        return cv2.remap(gray, q[:, :, 0].astype(np.float32), q[:, :, 1].astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    central = (sample(-radius * 0.18) + sample(0) + sample(radius * 0.18)) / 3
    surround = (sample(-radius) + sample(radius)) / 2
    return (central - surround).mean(1) / 255

def shape_refine__search_side(gray, a, b, size, maximum_band=64.0):
    vector = b - a
    length = np.linalg.norm(vector)
    u = vector / length
    n = np.array([-u[1], u[0]])
    band = min(float(maximum_band), size * 0.25)
    radius = max(4.0, min(18.0, size * 0.08))
    grid = np.arange(-band, band + 0.01, 2.0)
    (d0, d1) = np.meshgrid(grid, grid)
    d0 = d0.ravel()
    d1 = d1.ravel()

    def score(x, y):
        evidence = shape_refine__ridge_scores(gray, a, u, n, length, x, y, radius)
        return evidence - 0.035 * (abs(x) + abs(y)) / (2 * band)
    scores = score(d0, d1)
    best = int(scores.argmax())
    fine = np.arange(-2.0, 2.01, 0.25)
    (x, y) = np.meshgrid(fine + d0[best], fine + d1[best])
    x = x.ravel()
    y = y.ravel()
    fine_scores = score(x, y)
    i = int(fine_scores.argmax())
    evidence = float(shape_refine__ridge_scores(gray, a, u, n, length, x[i:i + 1], y[i:i + 1], radius)[0])
    original = float(shape_refine__ridge_scores(gray, a, u, n, length, np.array([0.0]), np.array([0.0]), radius)[0])
    if evidence < 0.14 or evidence - original < 0.025:
        return (a, u, dict(changed=False, evidence=evidence, original=original))
    ends = np.array([a + n * x[i], b + n * y[i]])
    direction = ends[1] - ends[0]
    direction /= np.linalg.norm(direction)
    if abs(direction @ u) < 0.9:
        return (a, u, dict(changed=False, evidence=evidence, original=original))
    return (ends[0], direction, dict(changed=True, evidence=evidence, original=original, offsets=[float(x[i]), float(y[i])]))



# ============================================================================
# rotation_refine
# ============================================================================
"""Image-grid-supported SAM2 replacement of oversized axis-aligned polygons.

Unlike conservative union refinement, this branch can remove the extra corner
regions of an upright detector box around a tilted panel. No GT or image IDs
enter eligibility, prompting, mask selection or geometry acceptance.
"""

def rotation_refine__angular_distance(a, b):
    return abs((np.asarray(a) - b + 45.0) % 90.0 - 45.0)

def rotation_refine__grid_hint(image, points=None):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if points is not None:
        p = tiou__to_poly(points)
        (a, b, c, d) = p.bounds
        (a, b) = (max(0, int(a)), max(0, int(b)))
        (c, d) = (min(image.shape[1], int(c) + 1), min(image.shape[0], int(d) + 1))
        gray = gray[b:d, a:c]
        origin = np.array([a, b])
        mask = np.zeros(gray.shape, np.uint8)
        cv2.fillPoly(mask, [np.rint(np.asarray(points) - origin).astype(np.int32)], 1)
        mask = cv2.erode(mask, np.ones((5, 5), np.uint8))
    else:
        mask = None
    scale = min(1.0, 512 / max(gray.shape))
    if scale < 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale)
        if mask is not None:
            mask = cv2.resize(mask, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_NEAREST)
    if min(gray.shape) < 5:
        return None
    lines = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(gray)[0]
    if lines is None:
        return None
    lines = lines.reshape(-1, 4)
    vectors = lines[:, 2:] - lines[:, :2]
    length = np.linalg.norm(vectors, axis=1)
    good = length >= max(6.0, max(gray.shape) * 0.025)
    if mask is not None:
        center = (lines[:, :2] + lines[:, 2:]) / 2
        (xx, yy) = np.rint(center).astype(int).T
        good &= mask[np.clip(yy, 0, mask.shape[0] - 1), np.clip(xx, 0, mask.shape[1] - 1)] > 0
    if good.sum() < 4:
        return None
    angles = np.degrees(np.arctan2(vectors[good, 1], vectors[good, 0])) % 90
    weights = length[good]
    centers = np.arange(0, 90, 2.5)
    scores = np.array([weights[rotation_refine__angular_distance(angles, angle) < 8].sum() for angle in centers])
    peak = centers[int(scores.argmax())]
    use = rotation_refine__angular_distance(angles, peak) < 8
    z = np.sum(weights[use] * np.exp(angles[use] * 4j * np.pi / 180))
    angle = float(np.angle(z) * 180 / (4 * np.pi) % 90)
    return dict(angle=angle, confidence=float(weights[use].sum() / weights.sum()), lines=int(good.sum()))


def rotation_refine__fit_mask_frame(image, points, hint, fit_side=None):
    """Fit supported mask sides to white panel frames, keeping camera-cut sides.

    Bevels with no grid-aligned support are omitted. The retained number of
    physical/camera sides is variable; no four-corner target is requested.
    """
    (height, width) = image.shape[:2]
    p = tiou__to_poly(points)
    size = np.sqrt(p.area)
    pp = np.asarray(p.exterior.coords)[:-1].copy()
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    supports = []
    for (a, b) in zip(pp, np.roll(pp, -1, axis=0)):
        vector = b - a
        length = np.linalg.norm(vector)
        if length < 1:
            continue
        camera = _frozen_localization_shape_sam.is_frame(a, b, width, height, max(3.0, min(8.0, size * 0.04)))
        angle = np.degrees(np.arctan2(vector[1], vector[0])) % 90
        if camera is None and (length < size * 0.15 or rotation_refine__angular_distance(angle, hint['angle']) > 10):
            continue
        supports.append(dict(a=a, b=b, camera=camera))
    if len(supports) < 3:
        return (points, dict(applied=False, reason='insufficient_sides'))
    for _ in range(len(supports)):
        changed = False
        for i in range(len(supports)):
            if len(supports) <= 3:
                break
            j = (i + 1) % len(supports)
            (a, b) = (supports[i], supports[j])
            u = a['b'] - a['a']
            v = b['b'] - b['a']
            cosine = u @ v / (np.linalg.norm(u) * np.linalg.norm(v))
            if cosine > np.cos(np.deg2rad(10)) and a['camera'] == b['camera']:
                supports[i] = dict(a=a['a'], b=b['b'], camera=a['camera'])
                supports.pop(j)
                changed = True
                break
        if not changed:
            break
    lines = []
    details = []
    for edge in supports:
        (a, b) = (edge['a'], edge['b'])
        if edge['camera'] is not None:
            (axis, bound) = edge['camera']
            a = a.copy()
            b = b.copy()
            a[axis] = bound
            b[axis] = bound
            u = b - a
            u /= max(np.linalg.norm(u), 1e-06)
            detail = dict(camera=True)
        else:
            (a, u, detail) = (fit_side or shape_refine__search_side)(gray, a, b, size, maximum_band=16.0)
        lines.append((a, u))
        details.append(detail)
    corners = [_frozen_localization_shape_sam.line_intersection(*lines[i - 1], *lines[i]) for i in range(len(lines))]
    if any((c is None for c in corners)):
        return (points, dict(applied=False, reason='parallel', sides=details))
    q = Polygon(corners)
    if not q.is_valid or not 0.8 < q.area / p.area < 1.5:
        return (points, dict(applied=False, reason='invalid', sides=details))
    if q.hausdorff_distance(p) > max(12.0, size * 0.2):
        return (points, dict(applied=False, reason='excess_change', sides=details))
    result = _frozen_localization_shape_sam.clip_points(np.round(np.asarray(q.exterior.coords)[:-1], 3).tolist(), width, height)
    return (result, dict(applied=True, sides=details))







# ============================================================================
# tail_refine
# ============================================================================
"""Recover image-supported clipped, dark and narrow panels, without GT."""

def tail_refine__mismatch(points, hint, width, height):
    p = tiou__to_poly(points)
    pp = np.asarray(p.exterior.coords)[:-1]
    lengths = []
    bad = []
    for (a, b) in zip(pp, np.roll(pp, -1, axis=0)):
        length = np.linalg.norm(b - a)
        if length < max(6.0, np.sqrt(p.area) * 0.15) or _frozen_localization_shape_sam.is_frame(a, b, width, height, 3.0):
            continue
        angle = np.degrees(np.arctan2(*(b - a)[::-1])) % 90
        lengths.append(length)
        bad.append(rotation_refine__angular_distance(angle, hint['angle']) > 12)
    return float(np.average(bad, weights=lengths)) if lengths else 0.0



def tail_refine__boundary_side(gray, a, b, size, center, maximum_band=16.0):
    vector = b - a
    length = np.linalg.norm(vector)
    u = vector / length
    n = np.array([-u[1], u[0]])
    if n @ (center - (a + b) / 2) > 0:
        n = -n
    band = min(float(maximum_band), 12.0, size * 0.2)
    ts = np.linspace(0.12, 0.88, 48)

    def score(d0, d1):
        offsets = d0[:, None] * (1 - ts) + d1[:, None] * ts
        xy = a + ts[None, :, None] * length * u + offsets[:, :, None] * n

        def sample(d):
            q = xy + d * n
            return cv2.remap(gray, q[:, :, 0].astype(np.float32), q[:, :, 1].astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        evidence = (sample(-1.25) - sample(1.25)).mean(1) / 255
        return (evidence - 0.02 * (abs(d0) + abs(d1)) / (2 * band), evidence)
    grid = np.arange(-band, band + 0.1, 1.5)
    (d0, d1) = np.meshgrid(grid, grid)
    (d0, d1) = (d0.ravel(), d1.ravel())
    (coarse, _) = score(d0, d1)
    best = coarse.argmax()
    fine = np.arange(-1.5, 1.51, 0.25)
    (x, y) = np.meshgrid(fine + d0[best], fine + d1[best])
    (x, y) = (x.ravel(), y.ravel())
    (scores, evidence) = score(x, y)
    i = scores.argmax()
    (_, original) = score(np.array([0.0]), np.array([0.0]))
    if evidence[i] < 0.12 or evidence[i] - original[0] < 0.025:
        return (a, u, dict(changed=False, evidence=float(evidence[i])))
    ends = np.array([a + n * x[i], b + n * y[i]])
    direction = ends[1] - ends[0]
    direction /= np.linalg.norm(direction)
    if abs(direction @ u) < 0.95:
        return (a, u, dict(changed=False, reason='angle'))
    return (ends[0], direction, dict(changed=True, evidence=float(evidence[i]), offsets=[float(x[i]), float(y[i])]))

def tail_refine__fit_boundary(image, points, hint):
    center = np.array(tiou__to_poly(points).centroid.coords[0])

    def fit(gray, a, b, size, maximum_band=16.0):
        return tail_refine__boundary_side(gray, a, b, size, center, maximum_band)
    return rotation_refine__fit_mask_frame(image, points, hint, fit_side=fit)





# ============================================================================
# audit_refine
# ============================================================================
"""Image/geometry audit for local overlapping fragments and background bridges.

This layer has no image-ID, label, reason or GT rules. It runs after the frozen
SAM2/SAM3 ensemble and reuses independent image-only proposals when needed.
"""
audit_refine__OUT = _common.ROOT / 'outputs/localization_audit_20261202'

def audit_refine__major_axis(p):
    box = cv2.boxPoints(cv2.minAreaRect(np.asarray(p.exterior.coords, dtype=np.float32)))
    vectors = np.roll(box, -1, axis=0) - box
    lengths = np.linalg.norm(vectors, axis=1)
    i = int(lengths.argmax())
    angle = float(np.degrees(np.arctan2(vectors[i, 1], vectors[i, 0])) % 180)
    return (angle, float(lengths.min()), float(lengths.max()))

def audit_refine__platform_evidence(features, objects, width, height):
    pp = [tiou__to_poly(o['points']) for o in objects]
    median = features['median_area']
    anchors = [(i, p, audit_refine__major_axis(p)) for (i, p) in enumerate(pp) if 0.75 * median <= p.area <= 1.25 * median and features['objects'][i]['foreground_fraction'] >= 0.95]
    if len(anchors) < 4:
        return []
    z = sum((np.exp(2j * np.deg2rad(a[0])) for (_, _, a) in anchors))
    coherence = float(abs(z) / len(anchors))
    if coherence < 0.9:
        return []
    angle = float(np.angle(z) * 90 / np.pi % 180)
    reference = float(np.median([a[1] for (_, _, a) in anchors]))
    result = []
    for (i, p) in enumerate(pp):
        if p.area > 0.3 * median or min(p.bounds[0], p.bounds[1], width - p.bounds[2], height - p.bounds[3]) <= 3:
            continue
        (axis, minor, major) = audit_refine__major_axis(p)
        delta = abs((axis - angle + 90) % 180 - 90)
        if delta < 75 or minor > 0.4 * reference:
            continue
        unit = np.array([np.cos(np.deg2rad(axis)), np.sin(np.deg2rad(axis))])
        center = np.array(p.centroid.coords[0])
        peers = []
        signs = []
        for (j, q, _) in anchors:
            if i == j or q.distance(p) > 0.5 * reference:
                continue
            projection = float((np.array(q.centroid.coords[0]) - center) @ unit)
            peers.append(j)
            signs.append(projection)
        if len(peers) >= 2 and min(signs) < 0 < max(signs):
            result.append(dict(index=i, axis_difference=delta, minor_ratio=minor / reference, area_ratio=p.area / median, neighbour_indexes=peers, scene_axis_coherence=coherence))
    return result

def audit_refine__candidates(image, source, boundary=True, typical=None):
    """Keep module-sized masks before containment NMS can favour a whole array.

    The size reference comes from input geometry, never annotations. Original
    candidates remain available for genuinely large or camera-cut instances.
    """
    result = _frozen_sam_auto_fusion.candidates(image, source, boundary)
    metadata = _common.read_json(source)
    variant = metadata.get('variant') or ('default32' if metadata['config']['points_per_side'] == 32 else 'dense64_crop1')
    for row in result:
        row['variant'] = variant
    if not typical:
        return result
    automatic_indexes = _frozen_sam2_auto_eval.automatic_indexes
    polygon_from_mask = _frozen_localization_shape_sam.polygon_from_mask
    clip_points = _frozen_localization_shape_sam.clip_points
    fit_boundary = tail_refine__fit_boundary
    items = [(r, m) for (r, m) in _frozen_sam2_auto.masks(source) if 0.65 * typical <= r['features']['area'] <= 1.4 * typical]
    chosen = automatic_indexes(items, 'rect_quality')
    (h, w) = image.shape[:2]
    hint = rotation_refine__grid_hint(image)
    for i in chosen:
        (record, mask) = items[i]
        (a, b, c, d) = record['crop_bounds']
        (yy, xx) = np.where(mask)
        points = polygon_from_mask(mask, np.array([a, b]), 1.0, w, h, np.array([xx.mean() + a, yy.mean() + b]), False)
        if points is None:
            continue
        if boundary and hint and (hint['confidence'] >= 0.5):
            (proposed, detail) = fit_boundary(image, points, hint)
            if detail.get('applied'):
                points = proposed
        points = clip_points(points, w, h)
        p = tiou__to_poly(points)
        if p is None or not p.is_valid:
            continue
        if any((p.intersection(tiou__to_poly(q['points'])).area / p.union(tiou__to_poly(q['points'])).area >= 0.97 for q in result)):
            continue
        result.append(dict(points=points, quality=record['predicted_iou'], stability=record['stability_score'], index=record['index'], features=record['features'], cache=str(source.relative_to(_common.ROOT)), variant=variant, module_first_nms=True))
    return result

def audit_refine__needs_global(features):
    return any((features.get(name) for name in ['background_bridges', 'redundant_fragments', 'fragment_pairs', 'contained_candidates', 'offgrid_candidates', 'empty_background', 'adjacent_fragments', 'background_edges', 'coarse_candidates']))

def audit_refine__routes(features, objects=None, width=None, height=None):
    rows = features['objects']
    features['contained_candidates'] = [r['index'] for r in rows if r['area'] >= 64 and r['covered_visible_fraction'] >= 0.95 and (r['exclusive_foreground_fraction'] <= 0.025) and (len(r['peers']) >= 1)]
    features['offgrid_candidates'] = [r['index'] for r in rows if r['area'] >= 1024 and r['grid_mismatch'] >= 0.12]
    features['empty_background'] = [r['index'] for r in rows if r['area'] >= 1 and r['foreground_fraction'] <= 0.005]
    features['background_edges'] = [r['index'] for r in rows if r['area'] >= 16 and r['foreground_fraction'] <= 0.4 and (r['covered_visible_fraction'] >= 0.95) and (len(r['peers']) >= 1)]
    features['coarse_candidates'] = [r['index'] for r in rows if r['area'] >= 1.65 * features['median_area'] and features['median_area'] > 0]
    features.setdefault('adjacent_fragments', [])
    features['small_interior'] = []
    if objects is not None:
        median = features['median_area']
        pp = [tiou__to_poly(o['points']) for o in objects]
        features['adjacent_fragments'] = []
        features['small_interior'] = [i for (i, p) in enumerate(pp) if p.area <= 0.8 * median and min(p.bounds[0], p.bounds[1], width - p.bounds[2], height - p.bounds[3]) > 3 and (rows[i]['foreground_fraction'] >= 0.95)]
        features['platform_candidates'] = audit_refine__platform_evidence(features, objects, width, height)
        small = [i for (i, p) in enumerate(pp) if 0.15 * median <= p.area <= 0.8 * median]
        anchors = [sorted(cv2.minAreaRect(np.asarray(p.exterior.coords, dtype=np.float32))[1]) for p in pp if 0.85 * median <= p.area <= 1.15 * median]
        reference = np.median(anchors, axis=0) if anchors else None
        for (z, i) in enumerate(small):
            for j in small[z + 1:]:
                (p, q) = (pp[i], pp[j])
                union = p.union(q)
                dims = np.array(sorted(cv2.minAreaRect(np.asarray(union.convex_hull.exterior.coords, dtype=np.float32))[1]))
                dimensions_ok = reference is not None and np.all(dims / reference >= 0.8) and np.all(dims / reference <= 1.2)
                if dimensions_ok and p.distance(q) <= 0.08 * median ** 0.5 and (0.7 <= union.area / median <= 1.35) and (union.area / union.minimum_rotated_rectangle.area >= 0.85):
                    features['adjacent_fragments'].append(dict(indexes=[i, j]))
    features['eligible'] = bool(features['background_bridges'] or features.get('redundant_fragments') or features['fragment_pairs'] or features['contained_candidates'] or features['offgrid_candidates'] or features['empty_background'] or features['adjacent_fragments'] or features['background_edges'] or features['coarse_candidates'] or features['small_interior'])
    return features

def audit_refine__cache_path(split, key, typical=None):
    variant = 'default32' if key.startswith('EO/') or (typical is not None and typical >= 2500) else 'dense64_crop1'
    name = key.replace('/', '_') + '.json'
    for root in [_common.SAM_OUT / 'raw', _frozen_sam_auto_fusion.OUT / 'sam_cache', audit_refine__OUT / 'sam_cache']:
        path = root / variant / split / name
        if path.exists():
            return path
    return audit_refine__OUT / 'sam_cache' / variant / split / name

def audit_refine__inspect(image, objects):
    (h, w) = image.shape[:2]
    foreground = image.max(2) > 8
    coverage = np.zeros((h, w), np.uint16)
    polys = [tiou__to_poly(o['points']) for o in objects]
    median = float(np.median([p.area for p in polys])) if polys else 0.0
    hint = rotation_refine__grid_hint(image)
    rows = []
    masks = []
    for (obj, p) in zip(objects, polys):
        (x0, y0, x1, y1) = p.bounds
        (a, b) = (max(0, int(x0)), max(0, int(y0)))
        (c, d) = (min(w, int(x1) + 2), min(h, int(y1) + 2))
        mask = np.zeros((d - b, c - a), np.uint8)
        cv2.fillPoly(mask, [np.rint(np.asarray(p.exterior.coords) - [a, b]).astype(np.int32)], 1)
        coverage[b:d, a:c] += mask
        masks.append((a, b, c, d, mask))
    for (i, (p, (a, b, c, d, mask))) in enumerate(zip(polys, masks)):
        pixels = mask > 0
        visible = pixels & foreground[b:d, a:c]
        exclusive = visible & (coverage[b:d, a:c] == 1)
        area = max(int(pixels.sum()), 1)
        disagreement = tail_refine__mismatch(objects[i]['points'], hint, w, h) if hint and hint['confidence'] >= 0.6 else 0.0
        peers = []
        for (j, q) in enumerate(polys):
            if j == i or not p.intersects(q):
                continue
            common = p.intersection(q).area
            if common / p.area >= 0.08:
                peers.append(dict(index=j, overlap=common / p.area, area=q.area))
        rows.append(dict(index=i, area=p.area, foreground_fraction=float(visible.sum() / area), exclusive_foreground_fraction=float(exclusive.sum() / area), exclusive_foreground_pixels=int(exclusive.sum()), covered_visible_fraction=float(1 - exclusive.sum() / max(visible.sum(), 1)), grid_mismatch=disagreement, peers=peers))
    bridges = [r['index'] for r in rows if r['area'] >= 1024 and 0.1 <= r['foreground_fraction'] <= 0.65 and (r['exclusive_foreground_fraction'] <= 0.025) and (r['covered_visible_fraction'] >= 0.95) and (r['grid_mismatch'] >= 0.5) and (len(r['peers']) >= 2)]
    redundant = [r['index'] for r in rows if r['area'] >= 128 and r['area'] <= 0.8 * median and (r['foreground_fraction'] > 0.1) and (r['exclusive_foreground_fraction'] <= 0.025) and (r['covered_visible_fraction'] >= 0.95) and (r['grid_mismatch'] >= 0.25) and (len(r['peers']) >= 2)]
    pairs = []
    if hint and hint['confidence'] >= 0.6:
        for (i, p) in enumerate(polys):
            if not 1024 <= p.area <= 0.75 * median or rows[i]['grid_mismatch'] < 0.25:
                continue
            for j in range(i + 1, len(polys)):
                q = polys[j]
                if not 1024 <= q.area <= 0.75 * median or rows[j]['grid_mismatch'] < 0.25:
                    continue
                overlap = p.intersection(q).area / min(p.area, q.area)
                if overlap >= 0.25:
                    pairs.append(dict(indexes=[i, j], overlap=float(overlap)))
    return audit_refine__routes(dict(background_bridges=bridges, redundant_fragments=redundant, fragment_pairs=pairs, objects=rows, scene_grid=hint, median_area=median), objects, w, h)

def audit_refine__repartition(image, objects, proposals, features):
    """Compete local sets: a coarse group may split, fragments may merge.

    Only normal-sized, image-aligned independent masks enter the competition.
    Mutual coverage and isolation protect neighbouring instances. Good input
    geometries within a larger conflict component are retained verbatim.
    """
    typical = features['median_area']
    hint = features['scene_grid']
    (h, w) = image.shape[:2]
    if not typical or not hint or hint['confidence'] < 0.6:
        return (objects, [])
    old = [tiou__to_poly(o['points']) for o in objects]
    good = []
    for (i, c) in sorted(enumerate(proposals), key=lambda z: -z[1]['quality']):
        q = tiou__to_poly(c['points'])
        f = c['features']
        floor = 0.87 if f['min_side'] < 25 else 0.93
        if c['quality'] < floor or not 0.65 <= q.area / typical <= 1.4:
            continue
        if f['foreground_fraction'] < 0.98 or f['rectangularity'] < 0.85 or f['largest_component_fraction'] < 0.75:
            continue
        if not 1.15 <= f['aspect'] <= 3.2 or tail_refine__mismatch(c['points'], hint, w, h) > 0.15:
            continue
        if any((q.intersection(r).area / min(q.area, r.area) >= 0.85 for (_, r) in good)):
            continue
        good.append((i, q))
    links = {i: [] for i in range(len(old))}
    reverse = {j: [] for j in range(len(good))}
    for (i, p) in enumerate(old):
        for (j, (_, q)) in enumerate(good):
            if p.intersection(q).area / min(p.area, q.area) >= 0.45:
                links[i].append(j)
                reverse[j].append(i)
    seen = set()
    removed = set()
    additions = []
    actions = []
    for start in range(len(old)):
        if start in seen or not links[start]:
            continue
        oi = {start}
        qi = set()
        todo = [start]
        while todo:
            i = todo.pop()
            seen.add(i)
            for j in links[i]:
                qi.add(j)
                for other in reverse[j]:
                    if other not in oi:
                        oi.add(other)
                        todo.append(other)
        if len(oi) == len(qi):
            continue
        pu = unary_union([old[i] for i in oi])
        qu = unary_union([good[j][1] for j in qi])
        common = pu.intersection(qu).area
        fill_fragments = len(oi) >= 2 and len(qi) == 1 and (max((old[i].area for i in oi)) <= 0.7 * typical) and (min((proposals[good[j][0]]['quality'] for j in qi)) >= 0.95)
        if common / pu.area < 0.8 or common / qu.area < (0.65 if fill_fragments else 0.85):
            continue
        if len(oi) > len(qi) and sum((min(old[i].bounds[0], old[i].bounds[1], w - old[i].bounds[2], h - old[i].bounds[3]) <= 2 for i in oi)) >= 2:
            anchors = [sorted(cv2.minAreaRect(np.asarray(p.exterior.coords, dtype=np.float32))[1]) for (i, p) in enumerate(old) if i not in oi and 0.85 * typical <= p.area <= 1.15 * typical and (min(p.bounds[0], p.bounds[1], w - p.bounds[2], h - p.bounds[3]) > 2)]
            if len(anchors) < 3:
                continue
            reference = np.median(anchors, axis=0)
            if any((np.any(np.array(sorted(cv2.minAreaRect(np.asarray(good[j][1].exterior.coords, dtype=np.float32))[1])) / reference < 0.85) or np.any(np.array(sorted(cv2.minAreaRect(np.asarray(good[j][1].exterior.coords, dtype=np.float32))[1])) / reference > 1.15) for j in qi)):
                continue
        if any((qu.intersection(p).area > 0.03 * p.area for (i, p) in enumerate(old) if i not in oi and i not in removed)):
            continue
        if len(oi) == 1 and len(qi) > 1 and (max((old[i].area for i in oi)) < 1.5 * typical):
            continue
        if len(qi) == 1 and len(oi) > 1 and (max((old[i].area for i in oi)) > 0.8 * typical) and (not any((old[i].area > 1.5 * typical for i in oi))):
            continue
        kept = []
        created = []
        for j in sorted(qi):
            (index, q) = good[j]
            matches = sorted([(old[i].intersection(q).area / old[i].union(q).area, i) for i in oi], reverse=True)
            (score, i) = matches[0]
            if score >= 0.85 and tail_refine__mismatch(objects[i]['points'], hint, w, h) <= 0.12:
                additions.append(dict(objects[i]))
                kept.append(i)
            else:
                additions.append(_frozen_sam_auto_fusion.automatic_object(proposals[index], 'repartition_local_instances', sorted(oi)))
                created.append(index)
        removed.update(oi)
        actions.append(dict(action='repartition_local_instances', removed=sorted(oi), proposals=[good[j][0] for j in sorted(qi)], retained_original_indexes=kept, new_proposals=created, before=len(oi), after=len(qi), input_coverage=common / pu.area, proposal_coverage=common / qu.area))
    return ([dict(o) for (i, o) in enumerate(objects) if i not in removed] + additions, actions)

def audit_refine__refine(image, objects, proposals, inspection=None, semantic=None, grid_refiner=None):
    (height, width) = image.shape[:2]
    features = audit_refine__routes(inspection, objects, width, height) if inspection else audit_refine__inspect(image, objects)
    polys = [tiou__to_poly(o['points']) for o in objects]
    dimensions = [audit_refine__major_axis(p)[1:] for (i, p) in enumerate(polys) if 0.85 * features['median_area'] <= p.area <= 1.15 * features['median_area'] and features['objects'][i]['foreground_fraction'] >= 0.95 and (features['objects'][i]['grid_mismatch'] <= 0.12) and (min(p.bounds[0], p.bounds[1], width - p.bounds[2], height - p.bounds[3]) > 3)]
    rejected = []
    if len(dimensions) >= 4:
        reference = np.median(dimensions, axis=0)
        checked = []
        for (i, c) in enumerate(proposals):
            q = tiou__to_poly(c['points'])
            ratio = np.asarray(audit_refine__major_axis(q)[1:]) / np.maximum(reference, 1.0)
            bad = 0.65 * features['median_area'] <= q.area <= 1.4 * features['median_area'] and (np.any(ratio < 0.65) or np.any(ratio > 1.4))
            if bad:
                rejected.append(dict(proposal=i, dimension_ratios=ratio.tolist()))
            checked.append(dict(c, quality=0.0) if bad else c)
        proposals = checked
    features['proposal_dimension_rejections'] = rejected
    actions = []
    removed = set()
    hint = features['scene_grid']
    proposal_polys = [tiou__to_poly(c['points']) for c in proposals]
    if semantic:
        for route in semantic['routed']:
            index = route['index']
            rr = [r for r in semantic['records'] if r['index'] == index]
            positive = max((r['visible_coverage'] for r in rr if r['prompt'] == 'solar panel'), default=0.0)
            ground = max((r['visible_coverage'] for r in rr if r['prompt'] in ['ground', 'soil', 'dirt', 'grass']), default=0.0)
            vegetation = max((r['visible_coverage'] for r in rr if r['prompt'] == 'vegetation'), default=0.0)
            color = route['nonpanel_color_fraction']
            if positive < 0.1 and (color >= 0.6 and ground >= 0.25 or (color >= 0.4 and vegetation >= 0.8)):
                removed.add(index)
                actions.append(dict(action='remove_semantic_background', index=index, solar_coverage=positive, ground_coverage=ground, vegetation_coverage=vegetation, nonpanel_color_fraction=color))
            platform = next((r for r in features.get('platform_candidates', []) if r['index'] == index), None)
            if index not in removed and positive < 0.1 and platform:
                removed.add(index)
                actions.append(dict(action='remove_cross_array_platform', index=index, solar_coverage=positive, structural_evidence=platform))
    for index in features.get('empty_background', []):
        removed.add(index)
        actions.append(dict(action='remove_empty_background', index=index, evidence=features['objects'][index]))
    for index in features.get('background_edges', []):
        if index in removed:
            continue
        p = polys[index]
        supported = []
        stats = features['objects'][index]
        if p.area <= 0.1 * features['median_area'] and stats['foreground_fraction'] < 0.1 and (stats['covered_visible_fraction'] >= 0.99):
            removed.add(index)
            actions.append(dict(action='remove_redundant_background_sliver', index=index, evidence=stats))
            continue
        for peer in features['objects'][index]['peers']:
            j = peer['index']
            q = polys[j]
            if q.area < 1.3 * p.area:
                continue
            if any((c['quality'] >= 0.9 and q.intersection(r).area / q.union(r).area >= 0.8 for (c, r) in zip(proposals, proposal_polys))):
                supported.append(j)
        if supported and (not any((c['quality'] >= 0.9 and p.intersection(q).area / p.union(q).area >= 0.65 for (c, q) in zip(proposals, proposal_polys)))):
            removed.add(index)
            actions.append(dict(action='remove_background_edge', index=index, sam_supported_peers=supported, evidence=features['objects'][index]))
    for index in sorted(set(features['background_bridges'] + features.get('redundant_fragments', []))):
        obj = features['objects'][index]
        p = polys[index]
        supported = []
        aligned = []
        distinct = False
        for proposal in proposals:
            q = tiou__to_poly(proposal['points'])
            if proposal['quality'] < 0.9:
                continue
            overlap = p.intersection(q).area / p.union(q).area
            if overlap >= 0.65 and tail_refine__mismatch(proposal['points'], hint, width, height) < 0.15:
                distinct = True
        for peer in obj['peers']:
            q = polys[peer['index']]
            if any((c['quality'] >= 0.9 and q.intersection(tiou__to_poly(c['points'])).area / q.union(tiou__to_poly(c['points'])).area >= 0.75 for c in proposals)):
                supported.append(peer['index'])
            stats = features['objects'][peer['index']]
            if stats['foreground_fraction'] >= 0.9 and stats['grid_mismatch'] <= 0.15:
                aligned.append(peer['index'])
        if not distinct and len(aligned) >= 2 and (len(supported) >= 1):
            action = 'remove_background_bridge' if index in features['background_bridges'] else 'remove_redundant_fragment'
            removed.add(index)
            actions.append(dict(action=action, index=index, evidence=obj, sam_supported_peers=supported, aligned_peers=aligned))
    for index in features.get('contained_candidates', []):
        if index in removed:
            continue
        p = polys[index]
        supported = []
        distinct = False
        for (c, q) in zip(proposals, proposal_polys):
            if c['quality'] < 0.95:
                continue
            if p.intersection(q).area / p.union(q).area >= 0.7:
                distinct = True
        for peer in features['objects'][index]['peers']:
            j = peer['index']
            q = polys[j]
            if j in removed:
                continue
            matches = [p2 for (c, p2) in zip(proposals, proposal_polys) if c['quality'] >= 0.95 and q.intersection(p2).area / q.union(p2).area >= 0.8]
            if matches:
                supported.append(j)
        nested = any((polys[j].area >= 1.3 * p.area and p.intersection(polys[j]).area / p.area >= 0.95 for j in supported))
        group = p.area >= 1.6 * features['median_area'] and len(supported) >= 2
        tiny_supported = []
        if p.area <= 0.15 * features['median_area'] and min(p.bounds[0], p.bounds[1], width - p.bounds[2], height - p.bounds[3]) > 3:
            for peer in features['objects'][index]['peers']:
                j = peer['index']
                q = polys[j]
                if j in removed or q.area < 0.65 * features['median_area']:
                    continue
                if any((c['quality'] >= 0.93 and q.intersection(r).area / q.union(r).area >= 0.7 for (c, r) in zip(proposals, proposal_polys))):
                    tiny_supported.append(j)
        tiny = len(tiny_supported) >= 2 and features['objects'][index]['covered_visible_fraction'] >= 0.98
        if not distinct and (nested or group or tiny):
            removed.add(index)
            actions.append(dict(action='remove_contained_fragment' if nested or tiny else 'remove_coarse_group', index=index, sam_supported_peers=sorted(set(supported + tiny_supported)), evidence=features['objects'][index]))
    edge_properties = _frozen_sam_auto_fusion.edge_properties
    adjusted = {}
    for index in features.get('offgrid_candidates', []):
        if index in removed or not hint or hint['confidence'] < 0.6:
            continue
        p = polys[index]
        before = edge_properties(image, objects[index]['points'], hint)
        choices = []
        for (n, (c, q)) in enumerate(zip(proposals, proposal_polys)):
            if c['quality'] < 0.9:
                continue
            overlap = p.intersection(q).area / p.union(q).area
            if overlap < 0.8 or not 0.8 <= q.area / p.area <= 1.15:
                continue
            after_mismatch = tail_refine__mismatch(c['points'], hint, width, height)
            if after_mismatch > 0.08:
                continue
            after = edge_properties(image, c['points'], hint)
            if after['edge_evidence'] - before['edge_evidence'] < 0.02:
                continue
            if any((q.intersection(peer).area - p.intersection(peer).area > 0.01 * q.area for (j, peer) in enumerate(polys) if j != index and j not in removed)):
                continue
            choices.append((overlap, n, after))
        if choices:
            (overlap, n, after) = max(choices, key=lambda x: x[0])
            c = proposals[n]
            q = proposal_polys[n]
            adjusted[index] = dict(objects[index], points=c['points'], bbox=list(q.bounds), geometry_source='audit_independent_sam2', needs_recrop=True)
            actions.append(dict(action='repair_offgrid_corner', index=index, proposal=n, iou_to_input=overlap, before=before, after=after))
    kept = [i for i in range(len(objects)) if i not in removed]
    result = [adjusted.get(i, dict(objects[i])) for i in kept]
    if features['fragment_pairs'] or features.get('adjacent_fragments') or features.get('small_interior'):
        original = _frozen_sam_auto_fusion.risk(image, result)
        original['eligible'] = True
        original['reasons'] = original['reasons'] + ['local_overlapping_fragments']
        (proposed, trace) = _frozen_sam_auto_fusion.fuse(image, result, proposals, 'balanced', original)
        if any((a['action'] == 'merge_fragments' for a in trace['actions'])):
            result = proposed
            actions.extend((dict(a, input_indexes=[kept[i] for i in a.get('removed', [])]) for a in trace['actions']))
    (result, partition_actions) = audit_refine__repartition(image, result, proposals, features)
    actions.extend(partition_actions)
    if any((a['action'] == 'remove_coarse_group' for a in actions)) or _frozen_sam_auto_fusion.risk(image, result)['components']:
        covered = unary_union([tiou__to_poly(o['points']) for o in result])
        retained = [tiou__to_poly(o['points']) for o in result]
        for (index, c) in sorted(enumerate(proposals), key=lambda z: -z[1]['quality']):
            q = tiou__to_poly(c['points'])
            f = c['features']
            if c['quality'] < 0.9 or not 0.65 <= q.area / features['median_area'] <= 1.4:
                continue
            if f['foreground_fraction'] < 0.98 or f['largest_component_fraction'] < 0.75 or f['rectangularity'] < 0.85:
                continue
            if not hint or hint['confidence'] < 0.6 or tail_refine__mismatch(c['points'], hint, width, height) > 0.15:
                continue
            if q.intersection(covered).area / q.area > 0.1 or any((q.intersection(p).area / p.area > 0.15 for p in retained)):
                continue
            result.append(_frozen_sam_auto_fusion.automatic_object(c, 'complete_after_audit', []))
            covered = covered.union(q)
            retained.append(q)
            actions.append(dict(action='complete_after_audit', proposal=index))
    refine_grid = _frozen_localization_audit_grid.refine
    (result, grid_actions) = (grid_refiner or refine_grid)(image, result, audit_refine__inspect(image, result))
    actions.extend(grid_actions)
    return (result, dict(inspection=features, actions=actions, before=len(objects), after=len(result), retained_input_indexes=kept))


# ============================================================================
# audit_visual
# ============================================================================
"""Deterministic, individually indexed full-test contact sheets and review log.

Preparing sheets never marks an image reviewed. The reviewer must explicitly
record viewed sheets, and separately resolve any flagged image after inspection.
"""

def audit_visual__geometry_hash(objects):
    return hashlib.sha256(json.dumps([o['points'] for o in objects], sort_keys=True).encode()).hexdigest()




# ============================================================================
# background_strips
# ============================================================================
"""Reject interior boxes containing only empty space and transverse strips.

Scene peers and the observed foreground shape must corroborate removal. Photo
edge pieces are protected, and a competing independent panel mask vetoes it.
"""

def background_strips__refine(image, objects, proposals, features):
    (h, w) = image.shape[:2]
    median = features['median_area']
    old = [tiou__to_poly(o['points']) for o in objects]
    anchors = [audit_refine__major_axis(p) for (i, p) in enumerate(old) if 0.75 * median <= p.area <= 1.25 * median and features['objects'][i]['foreground_fraction'] >= 0.95]
    if len(anchors) < 4:
        return (objects, [])
    coherence = sum((np.exp(2j * np.deg2rad(a[0])) for a in anchors))
    if abs(coherence) / len(anchors) < 0.95:
        return (objects, [])
    angle = np.angle(coherence) * 90 / np.pi % 180
    minor = float(np.median([a[1] for a in anchors]))
    normal_masks = [tiou__to_poly(c['points']) for c in proposals if c['quality'] >= 0.9 and c['features']['foreground_fraction'] >= 0.95 and (c['features']['rectangularity'] >= 0.8)]
    removed = set()
    actions = []
    for (i, p) in enumerate(old):
        fraction = features['objects'][i]['foreground_fraction']
        if p.area < 64 or fraction >= 0.4 or min(p.bounds[0], p.bounds[1], w - p.bounds[2], h - p.bounds[3]) <= 3:
            continue
        if fraction >= 0.1 and audit_refine__major_axis(p)[1] > 0.65 * minor:
            continue
        if any((q.intersection(p).area / p.area >= 0.3 and q.area >= 0.5 * median for q in normal_masks)):
            continue
        (a, b, c, d) = p.bounds
        (a, b) = (max(0, int(a)), max(0, int(b)))
        (c, d) = (min(w, int(c) + 1), min(h, int(d) + 1))
        mask = np.zeros((d - b, c - a), np.uint8)
        cv2.fillPoly(mask, [np.rint(np.asarray(p.exterior.coords) - [a, b]).astype('int32')], 1)
        visible = (mask & (image[b:d, a:c].max(2) > 8)).astype('uint8')
        (n, labels, stats, _) = cv2.connectedComponentsWithStats(visible, connectivity=8)
        explained = 0
        strips = []
        for (k, (x, y, ww, hh, area)) in enumerate(stats[1:], 1):
            if area < 8:
                continue
            (yy, xx) = np.where(labels == k)
            if len(xx) < 3:
                continue
            rectangle = cv2.minAreaRect(np.column_stack([xx, yy]).astype('float32'))
            box = cv2.boxPoints(rectangle)
            v = np.roll(box, -1, axis=0) - box
            lengths = np.linalg.norm(v, axis=1)
            axis = v[int(lengths.argmax())]
            direction = float(np.degrees(np.arctan2(axis[1], axis[0])) % 180)
            difference = abs((direction - angle + 90) % 180 - 90)
            if min(rectangle[1]) <= 0.5 * minor and difference >= 70:
                explained += int(area)
                strips.append(dict(area=int(area), minor=float(min(rectangle[1])), axis_difference=difference))
        ratio = explained / max(int(visible.sum()), 1)
        if ratio >= 0.9 and strips:
            removed.add(i)
            actions.append(dict(action='remove_background_transverse_strip_box', index=i, foreground_fraction=fraction, visible_strip_fraction=ratio, strips=strips))
    return ([dict(o) for (i, o) in enumerate(objects) if i not in removed], actions)


# ============================================================================
# camera_cut
# ============================================================================
"""Check that a short module dimension is actually cut by the photo border."""

def camera_cut__axes_supported(poly, hint, ratios, width, height, tolerance=0.51):
    angle = np.deg2rad(hint['angle'])
    axes = [np.array([np.cos(angle), np.sin(angle)]), np.array([-np.sin(angle), np.cos(angle)])]
    points = np.asarray(poly.exterior.coords)[:-1]
    frames = []
    for (a, b) in zip(points, np.roll(points, -1, axis=0)):
        for (axis, edge, normal) in [(0, 0, np.array([1.0, 0.0])), (0, width, np.array([1.0, 0.0])), (1, 0, np.array([0.0, 1.0])), (1, height, np.array([0.0, 1.0]))]:
            if max(abs(a[axis] - edge), abs(b[axis] - edge)) <= tolerance and np.linalg.norm(b - a) >= 2:
                frames.append(normal)
    return all((ratio >= 0.75 or any((abs(axes[axis] @ normal) >= 0.5 for normal in frames)) for (axis, ratio) in enumerate(ratios)))


# ============================================================================
# camera_adopt
# ============================================================================
"""Adopt independently discovered camera masks with pixel/peer corroboration.

Model silence is not background evidence. Alternative masks are deduplicated;
new objects remain unclassified until a separate crop-classification stage.
"""

def camera_adopt__refine(objects, raw, semantic):
    evidence = {}
    for row in semantic['records']:
        evidence.setdefault(row['route'], {})[row['prompt']] = row
    old = [tiou__to_poly(o['points']) for o in objects]
    selected = []
    decisions = []
    for c in sorted(raw['proposals'], key=lambda c: c['quality'], reverse=True):
        route = raw['identity']['routes'][c['route']]
        records = evidence[c['route']]
        solar = records['solar panel']['visible_coverage']
        negative = max((records[p]['strong_visible_coverage'] for p in ('ground', 'platform')))
        f = c['features']
        q = tiou__to_poly(c['points'])
        (height, width) = (raw['height'], raw['width'])
        hint = dict(angle=route['grid_angle'])
        ratios = _frozen_localization_camera_recovery.scene_dimensions(q, hint) / route['reference_grid_dimensions']
        if negative >= 0.5 and solar < 0.2:
            reason = 'strong_independent_background_evidence'
        elif f['foreground_fraction'] < 0.98 or f['solidity'] < 0.95 or f['rectangularity'] < 0.45:
            reason = 'weak_mask_shape_or_visible_support'
        elif not camera_cut__axes_supported(q, hint, ratios, width, height):
            reason = 'short_side_not_cut_by_photo_border'
        elif not (c['quality'] >= 0.93 and (solar >= 0.5 or (route['same_component_anchors'] >= 2 and route['color_distance'] <= 0.15)) or (c['quality'] >= 0.9 and f['rectangularity'] >= 0.95 and (route['same_component_anchors'] >= 1) and (route['nearby_anchors'] >= 2) and (route['color_distance'] <= 0.04))):
            reason = 'insufficient_independent_panel_and_peer_support'
        elif any((q.intersection(p).area > 0.12 * min(q.area, p.area) for p in old)):
            reason = 'overlaps_existing_instance'
        elif any((q.intersection(p).area > 0.3 * min(q.area, p.area) for (_, p) in selected)):
            reason = 'alternative_of_selected_mask'
        else:
            reason = 'accepted'
            selected.append((c, q))
        decisions.append(dict(route=c['route'], candidate=c['index'], candidate_source=c.get('candidate_source', 'full'), quality=c['quality'], decision=reason, solar_coverage=solar, strong_negative_coverage=negative, same_component_anchors=route['same_component_anchors'], color_distance=route['color_distance']))
    result = [dict(o) for o in objects]
    for (c, q) in selected:
        result.append(dict(points=c['points'], bbox=list(q.bounds), box=list(q.bounds), geometry_source='independent_camera_sam2_peer_confirmed', independent_instance=True, new_instance=True, needs_recrop=True, needs_classification=True, source_candidate_index=c['index'], source_route_index=c['route']))
        result[-1]['source_candidate_kind'] = c.get('candidate_source', 'full')
    return (result, decisions)



# ============================================================================
# camera_expansion
# ============================================================================
"""Expand an underfilled camera instance from independently seeded SAM masks.

Raw masks rejected by the addition path can still explain a larger version of
an existing instance. They cannot merge already represented neighboring panels.
"""

def camera_expansion__load_masks(image, discovery, paths, hashes):
    (h, w) = image.shape[:2]
    result = []
    provenance = []
    for (kind, path) in paths:
        raw = _common.read_json(path)
        identity = raw['identity']
        assert identity['image_sha256'] == hashes['image']
        assert identity['geometry_sha256'] == _frozen_localization_audit_semantic_context.geometry_hash(discovery)
        assert identity['weights'] == {'sam2': hashes['weights']}
        assert identity['source_sha256'] == hashes[kind]
        if kind == 'crop':
            assert identity['route_source_sha256'] == hashes['full']
        if not raw['records']:
            continue
        provenance.append(dict(kind=kind, metadata_sha256=_common.sha(path), archive_sha256=_common.sha(path.with_suffix('.npz'))))
        with np.load(path.with_suffix('.npz'), allow_pickle=False) as archive:
            for row in raw['records']:
                if row['quality'] < 0.94:
                    continue
                shape = tuple(row['mask_shape'])
                n = int(np.prod(shape))
                mask = np.unpackbits(archive[f"mask_{row['index']}"])[:n].reshape(shape).astype('uint8')
                (a, b, c, d) = row['crop_bounds']
                assert shape == (d - b, c - a)
                f = _frozen_sam2_auto.features(mask, image, (a, b))
                if f['foreground_fraction'] < 0.98 or f['solidity'] < 0.95 or f['rectangularity'] < 0.45:
                    continue
                points = _frozen_localization_camera_recovery.mask_polygon(mask, np.array([a, b]), w, h)
                if points is None:
                    continue
                q = tiou__to_poly(points)
                route = identity['routes'][row['route']]
                hint = dict(angle=route['grid_angle'])
                ratios = _frozen_localization_camera_recovery.scene_dimensions(q, hint) / route['reference_grid_dimensions']
                if np.any(ratios > 1.3) or not camera_cut__axes_supported(q, hint, ratios, w, h):
                    continue
                if min(q.bounds[0], q.bounds[1], w - q.bounds[2], h - q.bounds[3]) > 2:
                    continue
                if _frozen_sam_auto_fusion.edge_properties(image, points, hint)['angle_error'] > 4:
                    continue
                result.append(dict(points=points, quality=row['quality'], features=f, source_kind=kind, route=row['route'], index=row['index'], dimension_ratios=ratios.tolist()))
    return (result, provenance)

def camera_expansion__refine(image, objects, candidates, features):
    (h, w) = image.shape[:2]
    median = features['median_area']
    old = [tiou__to_poly(o['points']) for o in objects]
    if not median:
        return (objects, [])
    choices = []
    for (j, c) in enumerate(candidates):
        q = tiou__to_poly(c['points'])
        if not 0.02 * median <= q.area <= 1.45 * median:
            continue
        for (i, p) in enumerate(old):
            if p.area < 32 or min(p.bounds[0], p.bounds[1], w - p.bounds[2], h - p.bounds[3]) > 2:
                continue
            ratio = q.area / p.area
            common = q.intersection(p).area
            overlap = common / p.union(q).area
            if not 1.04 <= ratio <= 4.0 or overlap < 0.24 or common / p.area < 0.95:
                continue
            if any((q.intersection(r).area > 0.03 * min(q.area, r.area) and q.intersection(r).area - p.intersection(r).area > 0.005 * min(q.area, r.area) for (k, r) in enumerate(old) if k != i)):
                continue
            choices.append((overlap + 0.05 * c['quality'], i, j, c, q, ratio))
    result = [dict(o) for o in objects]
    used = set()
    actions = []
    for (score, i, j, c, q, ratio) in sorted(choices, key=lambda r: r[0], reverse=True):
        if i in used:
            continue
        used.add(i)
        result[i] = dict(objects[i], points=c['points'], bbox=list(q.bounds), box=list(q.bounds), geometry_source='independently_seeded_sam2_camera_expansion', needs_recrop=True)
        actions.append(dict(action='expand_underfilled_camera_instance', index=i, source_kind=c['source_kind'], raw_mask_index=c['index'], route=c['route'], quality=c['quality'], area_ratio=ratio, dimension_ratios=c['dimension_ratios']))
    return (result, actions)



# ============================================================================
# shared_seam
# ============================================================================
"""Reconcile two conflicting parallel shared sides without fitting the array.

Only a thin overlapping strip between similarly sized, aligned modules is
removed. Outer sides and genuine gaps do not move. Experimental; score saved
geometry separately before adoption.
"""

def shared_seam__edge_pair(p, q):
    center = np.asarray(q.centroid.coords[0]) - np.asarray(p.centroid.coords[0])
    distance = np.linalg.norm(center)
    if distance < 1:
        return None
    direction = center / distance
    choices = []
    for (poly, sign) in [(p, 1), (q, -1)]:
        points = np.asarray(poly.exterior.coords)[:-1]
        rows = []
        for (a, b) in zip(points, np.roll(points, -1, axis=0)):
            v = b - a
            length = np.linalg.norm(v)
            if length < 4:
                continue
            tangent = v / length
            normal = np.array([-tangent[1], tangent[0]])
            if normal @ direction < 0:
                normal = -normal
            if normal @ direction < 0.9:
                continue
            midpoint = (a + b) / 2
            if sign * (midpoint - np.asarray(poly.centroid.coords[0])) @ direction <= 0:
                continue
            rows.append((length, a, b, normal))
        if not rows:
            return None
        choices.append(max(rows, key=lambda r: r[0]))
    (lp, a, b, n) = choices[0]
    (lq, c, d, m) = choices[1]
    if n @ m < np.cos(np.deg2rad(3.0)):
        return None
    normal = n + m
    normal /= np.linalg.norm(normal)
    tangent = np.array([-normal[1], normal[0]])
    p_range = sorted([a @ tangent, b @ tangent])
    q_range = sorted([c @ tangent, d @ tangent])
    common = min(p_range[1], q_range[1]) - max(p_range[0], q_range[0])
    if common < 0.65 * min(lp, lq):
        return None
    pside = (a + b) / 2 @ normal
    qside = (c + d) / 2 @ normal
    return (normal, float((pside + qside) / 2), float(pside - qside))

def shared_seam__half_plane(poly, normal, position, less, span):
    tangent = np.array([-normal[1], normal[0]])
    center = position * normal
    side = -normal if less else normal
    points = [center - span * tangent, center + span * tangent, center + span * tangent + 2 * span * side, center - span * tangent + 2 * span * side]
    return poly.intersection(Polygon(points))

def shared_seam__refine(image, objects, proposals, features):
    (h, w) = image.shape[:2]
    median = features['median_area']
    hint = features['scene_grid']
    if not median or not hint or hint['confidence'] < 0.8:
        return (objects, [])
    old = [tiou__to_poly(o['points']) for o in objects]
    current = list(old)
    actions = []
    eligible = [i for (i, p) in enumerate(old) if 0.6 * median <= p.area <= 1.45 * median and features['objects'][i]['foreground_fraction'] >= 0.95]
    for (ii, i) in enumerate(eligible):
        for j in eligible[ii + 1:]:
            (p, q) = (current[i], current[j])
            if not p.intersects(q):
                continue
            common = p.intersection(q).area / min(p.area, q.area)
            if not 0.015 <= common <= 0.15:
                continue
            pair = shared_seam__edge_pair(p, q)
            if pair is None:
                continue
            (normal, position, thickness) = pair
            if not 0.5 <= thickness <= max(4.0, 0.08 * np.sqrt(median)):
                continue
            a = shared_seam__half_plane(p, normal, position, True, 4 * max(h, w))
            b = shared_seam__half_plane(q, normal, position, False, 4 * max(h, w))
            if a.geom_type != 'Polygon' or b.geom_type != 'Polygon' or (not a.is_valid) or (not b.is_valid):
                continue
            if a.area < 0.95 * p.area or b.area < 0.95 * q.area or a.intersection(b).area > 1e-05:
                continue
            (current[i], current[j]) = (a, b)
            actions.append(dict(action='reconcile_thin_parallel_shared_seam', indexes=[i, j], input_overlap_fraction=common, overlap_thickness=thickness, retained_fractions=[a.area / p.area, b.area / q.area]))
    result = [dict(o) for o in objects]
    for (i, p) in enumerate(current):
        if p.equals(old[i]):
            continue
        points = np.round(np.asarray(p.exterior.coords)[:-1], 3).tolist()
        result[i] = dict(objects[i], points=points, bbox=list(p.bounds), box=list(p.bounds), geometry_source='thin_shared_seam_consensus', needs_recrop=True)
    return (result, actions)


# ============================================================================
# camera_seam
# ============================================================================
"""Resolve shared-side overlaps involving photo-clipped panel fragments."""

def camera_seam__at_frame(poly, width, height):
    (x0, y0, x1, y1) = poly.bounds
    return min(x0, y0, width - x1, height - y1) <= 1.0

def camera_seam__refine(image, objects, proposals, features):
    (h, w) = image.shape[:2]
    median = features['median_area']
    hint = features['scene_grid']
    if not median or not hint or hint['confidence'] < 0.8:
        return (objects, [])
    old = [tiou__to_poly(o['points']) for o in objects]
    current = list(old)
    actions = []
    remove = set()
    foreground = [r['foreground_fraction'] for r in features['objects']]
    cameras = {i for (i, p) in enumerate(old) if camera_seam__at_frame(p, w, h)}
    eligible = [i for (i, p) in enumerate(old) if max(16, 0.005 * median) <= p.area <= 1.45 * median and foreground[i] >= 0.95]
    for i in cameras:
        p = old[i]
        if p.area > 0.02 * median:
            continue
        parents = [q for (j, q) in enumerate(old) if j != i and q.area > 5 * p.area and q.intersects(p)]
        if parents and p.intersection(unary_union(parents)).area >= 0.98 * p.area:
            remove.add(i)
            actions.append(dict(action='remove_contained_camera_sliver', index=i))
    for (ii, i) in enumerate(eligible):
        if i in remove:
            continue
        for j in eligible[ii + 1:]:
            if j in remove or not {i, j} & cameras:
                continue
            (p, q) = (current[i], current[j])
            if not p.intersects(q):
                continue
            overlap = p.intersection(q).area / min(p.area, q.area)
            if not 0.015 <= overlap <= 0.5:
                continue
            pair = shared_seam__edge_pair(p, q)
            if pair is None:
                continue
            (normal, position, thickness) = pair
            dimensions = [np.ptp(np.asarray(r.exterior.coords)[:-1] @ normal) for r in [p, q]]
            if not 0.5 <= thickness <= max(4.0, 0.18 * max(dimensions)):
                continue
            a = shared_seam__half_plane(p, normal, position, True, 4 * max(h, w))
            b = shared_seam__half_plane(q, normal, position, False, 4 * max(h, w))
            minimum = [0.65 if index in cameras and old[index].area < 0.6 * median else 0.9 for index in [i, j]]
            if any((r.geom_type != 'Polygon' or not r.is_valid or r.area < limit * before.area for (r, before, limit) in zip([a, b], [p, q], minimum))):
                continue
            if a.intersection(b).area > 1e-05:
                continue
            (current[i], current[j]) = (a, b)
            actions.append(dict(action='reconcile_photo_clipped_shared_seam', indexes=[i, j], input_overlap_fraction=overlap, overlap_thickness=thickness, retained_fractions=[a.area / p.area, b.area / q.area]))
    result = []
    for (i, p) in enumerate(current):
        if i in remove:
            continue
        if p.equals(old[i]):
            result.append(dict(objects[i]))
            continue
        pts = np.round(np.asarray(p.exterior.coords)[:-1], 3).tolist()
        rounded = tiou__to_poly(pts)
        result.append(dict(objects[i], points=pts, bbox=list(rounded.bounds), box=list(rounded.bounds), geometry_source='photo_clipped_shared_seam', needs_recrop=True))
    return (result, actions)


# ============================================================================
# camera_image_split
# ============================================================================
"""Partition clipped multi-panel parents using sustained visible frame bands.

Neighboring complete panels supply scale and orientation. Cuts must cross a
wide bright/dark frame band in the image, and every resulting piece must have
normal dimensions or a demonstrable short axis at the photo border.
"""

def camera_image_split__band_profile(gray, p, normal, positions, contrast_floor=12):
    tangent = np.array([-normal[1], normal[0]])
    extent = np.asarray(p.exterior.coords) @ tangent
    ts = np.linspace(extent.min() + 0.12 * np.ptp(extent), extent.max() - 0.12 * np.ptp(extent), 40)
    xy = positions[:, None, None] * normal + ts[None, :, None] * tangent

    def sample(offset):
        pp = xy + offset * normal
        return cv2.remap(gray, pp[:, :, 0].astype('float32'), pp[:, :, 1].astype('float32'), cv2.INTER_LINEAR)
    center = sum((sample(z) for z in [-2, -1, 0, 1, 2])) / 5
    side = (sample(-7) + sample(7)) / 2
    contrast = center - side
    polarity = np.sign(np.median(contrast, axis=1))
    aligned = contrast * polarity[:, None]
    return (np.mean(aligned, axis=1) / 255.0, np.mean(aligned > contrast_floor, axis=1))

def camera_image_split__cut_axis(gray, p, axis, axes, reference, hint, width, height, peers=(), require_peers=False):
    normal = axes[axis]
    extent = np.asarray(p.exterior.coords) @ normal
    (lo, hi) = (extent.min(), extent.max())
    length = hi - lo
    ratio = length / reference[axis]
    if not 1.3 < ratio <= 3.2:
        return []
    positions = np.arange(np.ceil(lo + 0.1 * reference[axis]), np.floor(hi - 0.1 * reference[axis]) + 1)
    if not len(positions):
        return []
    (scores, support) = camera_image_split__band_profile(gray, p, normal, positions)
    (_, weak_support) = camera_image_split__band_profile(gray, p, normal, positions, 6)
    choices = []
    tangent = axes[1 - axis]
    center = np.asarray(p.centroid.coords[0])

    def corroborated(position, minimum=2):
        votes = []
        for (index, peer) in enumerate(peers):
            if abs((np.asarray(peer.centroid.coords[0]) - center) @ tangent) > 4 * reference[1 - axis]:
                continue
            pp = np.asarray(peer.exterior.coords)[:-1]
            for (a, b) in zip(pp, np.roll(pp, -1, axis=0)):
                v = b - a
                length = np.linalg.norm(v)
                if length < 0.6 * reference[1 - axis] or abs(v @ normal) / length > np.sin(np.deg2rad(4)):
                    continue
                midpoint = (a + b) / 2
                if abs(midpoint @ normal - position) <= max(3.0, 0.05 * reference[axis]):
                    votes.append((index, float(midpoint @ tangent)))
        return len({v[0] for v in votes}) >= minimum and np.ptp([v[1] for v in votes]) >= 0.6 * reference[1 - axis]
    for j in np.argsort(scores)[::-1]:
        if scores[j] < 0.025 or weak_support[j] < 0.25:
            continue
        strong = scores[j] >= 0.1 and support[j] >= 0.8
        minimum = 2 if weak_support[j] >= 0.8 or (scores[j] >= 0.04 and weak_support[j] >= 0.65) else 3
        verified = corroborated(positions[j], minimum) if require_peers or not strong else False
        if (require_peers or not strong) and (not verified):
            continue
        if any((abs(positions[j] - position) < 0.3 * reference[axis] for (_, position, _, _) in choices)):
            continue
        choices.append((float(scores[j]), float(positions[j]), float(support[j] if strong else weak_support[j]), bool(verified)))
        if len(choices) >= 12:
            break
    best = None
    for number in [1, 2]:
        for group in combinations(choices, number):
            cuts = sorted(group, key=lambda r: r[1])
            pieces = [p]
            for (_, position, _, _) in cuts:
                parts = []
                for part in pieces:
                    parts.extend((q for q in [shared_seam__half_plane(part, normal, position, True, 4 * max(width, height)), shared_seam__half_plane(part, normal, position, False, 4 * max(width, height))] if q.geom_type == 'Polygon' and q.area > 4))
                pieces = parts
            if len(pieces) != number + 1:
                continue
            valid = True
            for q in pieces:
                dim = _frozen_localization_camera_recovery.scene_dimensions(q, hint) / reference
                if dim[axis] > 1.3:
                    valid = False
                    break
                check = np.ones(2)
                check[axis] = dim[axis]
                near_frame = min(q.bounds[0], q.bounds[1], width - q.bounds[2], height - q.bounds[3]) <= 6.51
                if not camera_cut__axes_supported(q, hint, check, width, height, tolerance=6.51) or (not near_frame and dim[axis] < 0.75):
                    valid = False
                    break
            if not valid:
                continue
            value = float(np.mean([r[0] for r in cuts]))
            if best is None or value > best[0]:
                best = (value, cuts)
    return [] if best is None else [dict(normal=normal, position=pos, band_contrast=score, ray_support=support, axis=axis, peer_edges_corroborated=verified) for (score, pos, support, verified) in best[1]]

def camera_image_split__refine(image, objects, proposals, features):
    (h, w) = image.shape[:2]
    hint = features['scene_grid']
    if not hint or hint['confidence'] < 0.8:
        return (objects, [])
    old = [tiou__to_poly(o['points']) for o in objects]
    dims = [_frozen_localization_camera_recovery.scene_dimensions(p, hint) for p in old]
    complete = [i for (i, p) in enumerate(old) if features['objects'][i]['foreground_fraction'] >= 0.98 and min(p.bounds[0], p.bounds[1], w - p.bounds[2], h - p.bounds[3]) > 2]
    if len(complete) < 4:
        complete = [i for (i, p) in enumerate(old) if features['objects'][i]['foreground_fraction'] >= 0.98 and 0.75 * features['median_area'] <= p.area <= 1.25 * features['median_area']]
    if len(complete) < 4:
        return (objects, [])
    reference = np.median([dims[i] for i in complete], axis=0)
    anchors = [i for (i, p) in enumerate(old) if features['objects'][i]['foreground_fraction'] >= 0.98 and np.all(dims[i] / reference <= 1.3) and camera_cut__axes_supported(p, hint, dims[i] / reference, w, h, tolerance=6.51)]
    if sum((np.all(dims[i] / reference >= 0.75) for i in anchors)) < 4:
        return (objects, [])
    angle = np.deg2rad(hint['angle'])
    axes = [np.array([np.cos(angle), np.sin(angle)]), np.array([-np.sin(angle), np.cos(angle)])]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype('float32')
    replacements = {}
    actions = []
    for (i, p) in enumerate(old):
        ratios = dims[i] / reference
        camera = min(p.bounds[0], p.bounds[1], w - p.bounds[2], h - p.bounds[3]) <= 6.51
        if ratios.max() <= (1.3 if camera else 1.65) or ratios.max() > 3.2 or features['objects'][i]['foreground_fraction'] < 0.95:
            continue
        cuts = []
        for axis in [0, 1]:
            if ratios[axis] > 1.3:
                cuts.extend(camera_image_split__cut_axis(gray, p, axis, axes, reference, hint, w, h, [old[j] for j in anchors if j != i], not camera))
        if not cuts:
            continue
        pieces = [p]
        for cut in cuts:
            parts = []
            for part in pieces:
                parts.extend((q for q in [shared_seam__half_plane(part, cut['normal'], cut['position'], True, 4 * max(w, h)), shared_seam__half_plane(part, cut['normal'], cut['position'], False, 4 * max(w, h))] if q.geom_type == 'Polygon' and q.area > 4))
            pieces = parts
        if any((not q.is_valid or np.any(_frozen_localization_camera_recovery.scene_dimensions(q, hint) / reference > 1.3) or (not camera_cut__axes_supported(q, hint, _frozen_localization_camera_recovery.scene_dimensions(q, hint) / reference, w, h, tolerance=6.51)) or (min(q.bounds[0], q.bounds[1], w - q.bounds[2], h - q.bounds[3]) > 6.51 and np.any(_frozen_localization_camera_recovery.scene_dimensions(q, hint) / reference < 0.65)) for q in pieces)):
            continue
        peers = [old[j] for j in anchors if j != i]
        represented = unary_union(peers) if peers else None
        retained = []
        covered = []
        conflict = False
        for q in pieces:
            coverage = q.intersection(represented).area / q.area if represented is not None else 0.0
            if coverage >= 0.85:
                covered.append(float(coverage))
            elif any((q.intersection(r).area > 0.15 * min(q.area, r.area) for r in peers)):
                conflict = True
                break
            else:
                retained.append(q)
        if conflict:
            continue
        replacements[i] = retained
        actions.append(dict(action='split_photo_clipped_merge_at_visible_frame_bands', index=i, pieces=len(pieces), retained_pieces=len(retained), represented_piece_coverage=covered, dimension_ratios=ratios.tolist(), reference_dimensions=reference.tolist(), cuts=[dict(c, normal=c['normal'].tolist()) for c in cuts]))
    result = []
    for (i, o) in enumerate(objects):
        if i not in replacements:
            result.append(dict(o))
            continue
        for q in replacements[i]:
            pts = np.round(np.asarray(q.exterior.coords)[:-1], 3).tolist()
            rounded = tiou__to_poly(pts)
            result.append(dict(points=pts, bbox=list(rounded.bounds), box=list(rounded.bounds), geometry_source='camera_visible_frame_band_split', needs_recrop=True, needs_classification=True, classification_status='unclassified', new_instance=True))
    return (result, actions)


# ============================================================================
# camera_overlap_split
# ============================================================================
"""Repair clipped coarse parents that partly duplicate a neighboring panel.

A visible physical frame supplies the cut. The represented child is discarded,
and a conflicting neighboring side is clipped at that same verified frame.
This handles a detector parent ending inside an already represented module.
"""

def camera_overlap_split__refine(image, objects, proposals, features):
    (h, w) = image.shape[:2]
    hint = features['scene_grid']
    if not hint or hint['confidence'] < 0.8:
        return (objects, [])
    old = [tiou__to_poly(o['points']) for o in objects]
    dims = [_frozen_localization_camera_recovery.scene_dimensions(p, hint) for p in old]
    complete = [i for (i, p) in enumerate(old) if features['objects'][i]['foreground_fraction'] >= 0.98 and (not camera_seam__at_frame(p, w, h))]
    if len(complete) < 4:
        return (objects, [])
    reference = np.median([dims[i] for i in complete], axis=0)
    anchors = [i for (i, p) in enumerate(old) if features['objects'][i]['foreground_fraction'] >= 0.98 and np.all(dims[i] / reference <= 1.3) and camera_cut__axes_supported(p, hint, dims[i] / reference, w, h)]
    if sum((np.all(dims[i] / reference >= 0.75) for i in anchors)) < 4:
        return (objects, [])
    angle = np.deg2rad(hint['angle'])
    axes = [np.array([np.cos(angle), np.sin(angle)]), np.array([-np.sin(angle), np.cos(angle)])]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype('float32')
    current = list(old)
    replacements = {}
    actions = []
    changed_peers = set()
    for (i, p) in enumerate(old):
        ratios = dims[i] / reference
        if i in changed_peers or not camera_seam__at_frame(p, w, h) or features['objects'][i]['foreground_fraction'] < 0.95:
            continue
        for axis in [0, 1]:
            if not 1.3 < ratios[axis] <= 3.2 or ratios[1 - axis] > 1.3:
                continue
            normal = axes[axis]
            extent = np.asarray(p.exterior.coords) @ normal
            (lo, hi) = (extent.min(), extent.max())
            positions = np.arange(np.ceil(lo + 0.1 * reference[axis]), np.floor(hi - 0.1 * reference[axis]) + 1)
            if not len(positions):
                continue
            (scores, support) = camera_image_split__band_profile(gray, p, normal, positions)
            success = False
            for candidate in np.argsort(scores)[::-1]:
                if scores[candidate] < 0.1:
                    break
                if support[candidate] < 0.8:
                    continue
                position = float(positions[candidate])
                pieces = [shared_seam__half_plane(p, normal, position, less, 4 * max(w, h)) for less in [True, False]]
                if any((q.geom_type != 'Polygon' or q.area < 4 for q in pieces)):
                    continue
                coverage = [max([q.intersection(current[j]).area / q.area for j in anchors if j != i] + [0.0]) for q in pieces]
                if sum((c >= 0.85 for c in coverage)) != 1:
                    continue
                kept = 0 if coverage[0] < 0.85 else 1
                q = pieces[kept]
                discarded = pieces[1 - kept]
                dim = _frozen_localization_camera_recovery.scene_dimensions(q, hint) / reference
                if np.any(dim > 1.3) or not camera_cut__axes_supported(q, hint, dim, w, h):
                    continue
                updates = {}
                valid = True
                for (j, r) in enumerate(current):
                    if j == i or q.intersection(r).area <= 0.01 * min(q.area, r.area):
                        continue
                    if j not in anchors or j in replacements or (not camera_seam__at_frame(r, w, h)) or (discarded.intersection(r).area < 0.85 * discarded.area):
                        valid = False
                        break
                    adjusted = shared_seam__half_plane(r, normal, position, kept != 0, 4 * max(w, h))
                    if adjusted.geom_type != 'Polygon' or not adjusted.is_valid or adjusted.area < 0.65 * r.area:
                        valid = False
                        break
                    adim = _frozen_localization_camera_recovery.scene_dimensions(adjusted, hint) / reference
                    if np.any(adim > 1.3) or not camera_cut__axes_supported(adjusted, hint, adim, w, h):
                        valid = False
                        break
                    updates[j] = adjusted
                if not valid:
                    continue
                replacements[i] = q
                current[i] = q
                for (j, r) in updates.items():
                    current[j] = r
                    changed_peers.add(j)
                actions.append(dict(action='split_partial_camera_duplicate_at_visible_frame', index=i, adjusted_peers=sorted(updates), dimension_ratios=ratios.tolist(), represented_child_coverage=coverage, retained_area_fraction=q.area / p.area, cut=dict(normal=normal.tolist(), position=position, band_contrast=float(scores[candidate]), ray_support=float(support[candidate]))))
                success = True
                break
            if success:
                break
    result = []
    for (i, p) in enumerate(current):
        if p.equals(old[i]):
            result.append(dict(objects[i]))
            continue
        points = np.round(np.asarray(p.exterior.coords)[:-1], 3).tolist()
        rounded = tiou__to_poly(points)
        if i in replacements:
            result.append(dict(points=points, bbox=list(rounded.bounds), box=list(rounded.bounds), geometry_source='camera_partial_duplicate_split', needs_recrop=True, needs_classification=True, classification_status='unclassified', new_instance=True))
        else:
            result.append(dict(objects[i], points=points, bbox=list(rounded.bounds), box=list(rounded.bounds), geometry_source='camera_visible_shared_frame', needs_recrop=True))
    return (result, actions)


# ============================================================================
# visible_loss
# ============================================================================
"""Measure visible pixels that a geometry edit would leave unrepresented."""

def visible_loss__visible_loss(image, old, proposal, others, padding=1):
    (h, w) = image.shape[:2]
    (a, b, c, d) = old.bounds
    (a, b) = (max(0, int(a) - 3), max(0, int(b) - 3))
    (c, d) = (min(w, int(c) + 4), min(h, int(d) + 4))
    target = np.zeros((d - b, c - a), np.uint8)
    claimed = np.zeros_like(target)

    def paint(mask, poly):
        if poly.geom_type == 'Polygon':
            cv2.fillPoly(mask, [np.rint(np.asarray(poly.exterior.coords) - [a, b]).astype('int32')], 1)
        elif hasattr(poly, 'geoms'):
            for part in poly.geoms:
                paint(mask, part)
    paint(target, old)
    for poly in [proposal] + others:
        paint(claimed, poly)
    if padding:
        claimed = cv2.dilate(claimed, np.ones((2 * padding + 1, 2 * padding + 1), np.uint8))
    lost = ((target > 0) & (claimed == 0) & (image[b:d, a:c].max(2) > 8)).astype('uint8')
    return (int(lost.sum()), float(cv2.distanceTransform(lost, cv2.DIST_L2, 5).max()))


# ============================================================================
# camera_ownership
# ============================================================================
"""Reconcile thin photo-edge leftovers with an already deeply clipped panel.

A complete normal-size unit can have a real preceding border sliver, which is
preserved. A deeply clipped unit cannot contain a second thin unit at the same
photo edge. Local complete peers and a visible opposite frame must confirm it.
"""

def camera_ownership__refine(image, objects, proposals, features):
    normal_state = _frozen_localization_instance_resegment.normal_reference(image, objects, features)
    if normal_state is None:
        return (objects, [])
    (hint, typical, global_reference) = normal_state
    (h, w) = image.shape[:2]
    old = [tiou__to_poly(o['points']) for o in objects]
    current = list(old)
    angle = np.deg2rad(hint['angle'])
    axes = [np.array([np.cos(angle), np.sin(angle)]), np.array([-np.sin(angle), np.cos(angle)])]
    fg = (image.max(2) > 8).astype('uint8')
    labels = cv2.connectedComponents(cv2.dilate(fg, np.ones((5, 5), np.uint8)), 8)[1]
    components = [int(labels[min(h - 1, max(0, round(p.centroid.y))), min(w - 1, max(0, round(p.centroid.x)))]) for p in old]
    complete = [i for (i, p) in enumerate(old) if features['objects'][i]['foreground_fraction'] >= 0.98 and min(p.bounds[0], p.bounds[1], w - p.bounds[2], h - p.bounds[3]) > 6.51 and np.all(_frozen_localization_camera_recovery.scene_dimensions(p, hint) / global_reference >= 0.6) and np.all(_frozen_localization_camera_recovery.scene_dimensions(p, hint) / global_reference <= 1.4)]
    references = {}
    for component in set(components):
        peers = [i for i in complete if components[i] == component]
        if component and len(peers) >= 3:
            references[component] = np.median([_frozen_localization_camera_recovery.scene_dimensions(old[i], hint) for i in peers], 0)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype('float32')
    removed = set()
    merged = {}
    actions = []

    def frame_edge(poly, axis, edge, minimum):
        pp = np.asarray(poly.exterior.coords)[:-1]
        return any((max(abs(a[axis] - edge), abs(b[axis] - edge)) <= 6.51 and np.linalg.norm(b - a) >= minimum for (a, b) in zip(pp, np.roll(pp, -1, axis=0))))

    def confirmed_far_side(poly, normal, reference, normal_axis, component, owner, child):
        tangent = np.array([-normal[1], normal[0]])
        pp = np.asarray(poly.exterior.coords)[:-1]
        sides = []
        for (a, b) in zip(pp, np.roll(pp, -1, axis=0)):
            vector = b - a
            length = np.linalg.norm(vector)
            if length >= 0.6 * reference[1 - normal_axis] and abs(vector @ normal) / length <= np.sin(np.deg2rad(5)):
                sides.append(float((a + b) / 2 @ normal))
        if not sides:
            return False
        initial = max(sides)
        slack = max(3.0, 0.03 * reference[normal_axis])
        positions = np.arange(initial - slack, initial + slack + 0.1, 0.5)
        (scores, support) = camera_image_split__band_profile(gray, poly, normal, positions)
        center = np.asarray(poly.centroid.coords[0])
        for k in np.argsort(scores)[::-1]:
            if scores[k] < 0.08:
                break
            if support[k] < 0.6:
                continue
            position = positions[k]
            votes = []
            for i in complete:
                if i in [owner, child] or components[i] != component:
                    continue
                q = current[i]
                if abs((np.asarray(q.centroid.coords[0]) - center) @ tangent) > 4 * reference[1 - normal_axis]:
                    continue
                qq = np.asarray(q.exterior.coords)[:-1]
                for (a, b) in zip(qq, np.roll(qq, -1, axis=0)):
                    v = b - a
                    length = np.linalg.norm(v)
                    mid = (a + b) / 2
                    if length >= 0.5 * reference[1 - normal_axis] and abs(v @ normal) / length <= np.sin(np.deg2rad(3)) and (abs(mid @ normal - position) <= max(2.0, 0.03 * reference[normal_axis])):
                        votes.append((i, float(mid @ tangent)))
            if len({v[0] for v in votes}) >= 2 and np.ptp([v[1] for v in votes]) >= 0.5 * reference[1 - normal_axis]:
                return True
        return False
    for (i, p) in sorted(enumerate(old), key=lambda item: item[1].area):
        if i in removed or i in merged or features['objects'][i]['foreground_fraction'] < 0.95:
            continue
        reference = references.get(components[i])
        if reference is None:
            continue
        dim = _frozen_localization_camera_recovery.scene_dimensions(p, hint)
        for (coordinate, edge, inward) in [(0, 0, np.array([1.0, 0.0])), (0, w, np.array([-1.0, 0.0])), (1, 0, np.array([0.0, 1.0])), (1, h, np.array([0.0, -1.0]))]:
            normal_axis = int(np.argmax([abs(a @ inward) for a in axes]))
            normal = axes[normal_axis] * (1 if axes[normal_axis] @ inward >= 0 else -1)
            if abs(normal @ inward) < np.cos(np.deg2rad(15)) or dim[normal_axis] > 0.25 * reference[normal_axis] or dim[1 - normal_axis] < 0.6 * reference[1 - normal_axis]:
                continue
            if not frame_edge(p, coordinate, edge, 0.5 * reference[1 - normal_axis]):
                continue
            owners = []
            for (j, r) in enumerate(current):
                if i == j or j in removed or components[j] != components[i] or (features['objects'][j]['foreground_fraction'] < 0.95) or (r.area < 3 * p.area):
                    continue
                ratios = _frozen_localization_camera_recovery.scene_dimensions(r, hint) / reference
                if not 0.1 <= ratios[normal_axis] < 0.75 or not 0.8 <= ratios[1 - normal_axis] <= 1.25:
                    continue
                if not frame_edge(r, coordinate, edge, 0.6 * reference[1 - normal_axis]) or not confirmed_far_side(r, normal, reference, normal_axis, components[i], j, i):
                    continue
                if p.intersection(r).area > 0.05 * p.area:
                    owners.append(j)
            if not owners:
                continue
            represented = unary_union([current[j] for j in owners])
            (loss, radius) = visible_loss__visible_loss(image, p, represented, [])
            if loss <= max(4, 0.02 * p.area) and radius <= 1.5:
                removed.add(i)
                actions.append(dict(action='remove_thin_duplicate_of_deeply_clipped_unit', index=i, owners=owners, normal_axis=normal_axis, visible_thickness=float(dim[normal_axis]), normal_unit_extent=float(reference[normal_axis]), unrepresented_pixels=loss))
                break
            if len(owners) != 1:
                continue
            j = owners[0]
            r = current[j]
            if p.intersection(r).area < 0.7 * p.area:
                continue
            union = r.union(p)
            q = union.convex_hull
            ratios = _frozen_localization_camera_recovery.scene_dimensions(q, hint) / reference
            if q.area > 1.1 * union.area or ratios[normal_axis] >= 0.8 or (not 0.8 <= ratios[1 - normal_axis] <= 1.25) or (not camera_cut__axes_supported(q, hint, ratios, w, h, tolerance=6.51)):
                continue
            (a, b, c, d) = q.bounds
            (a, b) = (max(0, int(a)), max(0, int(b)))
            (c, d) = (min(w, int(c) + 1), min(h, int(d) + 1))
            mask = np.zeros((d - b, c - a), np.uint8)
            cv2.fillPoly(mask, [np.rint(np.asarray(q.exterior.coords) - [a, b]).astype('int32')], 1)
            if ((mask > 0) & (image[b:d, a:c].max(2) > 8)).sum() / max((mask > 0).sum(), 1) < 0.99:
                continue
            if any((q.intersection(s).area - r.intersection(s).area - p.intersection(s).area > 0.01 * min(q.area, s.area) for (k, s) in enumerate(current) if k not in [i, j] and k not in removed)):
                continue
            points = np.round(np.asarray(q.exterior.coords)[:-1], 3).tolist()
            q = tiou__to_poly(points)
            current[j] = q
            merged[j] = dict(points=points, bbox=list(q.bounds), box=list(q.bounds), geometry_source='deep_camera_unit_ownership', new_instance=True, needs_recrop=True, needs_classification=True, classification_status='unclassified')
            removed.add(i)
            actions.append(dict(action='merge_leftover_into_deeply_clipped_unit', index=i, parent=j, normal_axis=normal_axis, normal_unit_extent=float(reference[normal_axis]), photo_extent_ratio=float(ratios[normal_axis])))
            break
    result = []
    for (i, o) in enumerate(objects):
        if i in removed:
            continue
        result.append(merged.get(i, dict(o)))
    return (result, actions)


# ============================================================================
# side_repair
# ============================================================================
"""Repair a conflicting single wrong side hidden by a good average angle.

Long physical sides are checked independently. Camera clipping edges are not
panel directions and are excluded. The replacement must be an independent SAM
proposal, fit the scene dimensions and reduce overlap with neighboring panels.
"""

def side_repair__side_error(poly, hint, width, height):
    points = np.asarray(poly.simplify(1.0, preserve_topology=True).exterior.coords)[:-1]
    errors = []
    for (a, b) in zip(points, np.roll(points, -1, axis=0)):
        delta = b - a
        if np.linalg.norm(delta) < max(6.0, 0.2 * np.sqrt(poly.area)):
            continue
        if _frozen_localization_shape_sam.is_frame(a, b, width, height, 2.0):
            continue
        errors.append(float(rotation_refine__angular_distance(np.degrees(np.arctan2(delta[1], delta[0])) % 90, hint['angle'])))
    return max(errors, default=0.0)

def side_repair__refine(image, objects, proposals, features):
    hint = features['scene_grid']
    median = features['median_area']
    (h, w) = image.shape[:2]
    if not hint or hint['confidence'] < 0.8 or (not median):
        return (objects, [])
    old = [tiou__to_poly(o['points']) for o in objects]
    references = [audit_refine__major_axis(p)[1:] for (i, p) in enumerate(old) if 0.85 * median <= p.area <= 1.15 * median and features['objects'][i]['foreground_fraction'] >= 0.95]
    if len(references) < 4:
        return (objects, [])
    reference = np.median(references, axis=0)
    candidates = []
    for (j, c) in enumerate(proposals):
        if c['quality'] < 0.94 or c['features']['foreground_fraction'] < 0.95:
            continue
        q = tiou__to_poly(c['points'])
        error = side_repair__side_error(q, hint, w, h)
        edge = _frozen_sam_auto_fusion.edge_properties(image, c['points'], hint)
        if error > 4.5 or edge['edge_evidence'] < 0.1:
            continue
        if min(q.bounds[0], q.bounds[1], w - q.bounds[2], h - q.bounds[3]) > 2:
            ratios = np.asarray(audit_refine__major_axis(q)[1:]) / reference
            if np.any(ratios < 0.75) or np.any(ratios > 1.25):
                continue
        candidates.append((j, c, q, error, edge))
    options = []
    for (i, p) in enumerate(old):
        if p.area < 256 or features['objects'][i]['foreground_fraction'] < 0.9:
            continue
        before = side_repair__side_error(p, hint, w, h)
        if before < 7.0:
            continue
        if not any((p.intersection(r).area / min(p.area, r.area) >= 0.03 for (k, r) in enumerate(old) if i != k and p.intersects(r))):
            continue
        for (j, c, q, after, edge) in candidates:
            overlap = p.intersection(q).area / p.union(q).area
            if overlap < 0.7 or not 0.75 <= q.area / p.area <= 1.25 or before - after < 3.0:
                continue
            if glare_guard__protect_glare(image, objects[i]['points'], c['points'])[1]['rejected']:
                continue
            options.append((before - after, edge['edge_evidence'], i, j, c, q, before, after, overlap))
    current = list(old)
    result = [dict(o) for o in objects]
    (actions, done) = ([], set())
    for _ in range(2):
        for (_, _, i, j, c, q, before, after, overlap) in sorted(options, key=lambda r: r[:2], reverse=True):
            if i in done:
                continue
            p = current[i]
            a = sum((p.intersection(r).area for (k, r) in enumerate(current) if i != k))
            b = sum((q.intersection(r).area for (k, r) in enumerate(current) if i != k))
            if a - b < 0.02 * p.area:
                continue
            if any((q.intersection(r).area - p.intersection(r).area > 0.02 * min(q.area, r.area) for (k, r) in enumerate(current) if i != k)):
                continue
            current[i] = q
            result[i] = dict(objects[i], points=c['points'], bbox=list(q.bounds), geometry_source='independent_sam_single_side', needs_recrop=True)
            done.add(i)
            actions.append(dict(action='repair_single_side_conflict', index=i, proposal=j, iou_to_input=overlap, before_max_angle=before, after_max_angle=after, old_overlap_area=a, new_overlap_area=b, model_quality=c['quality']))
    return (result, actions)


# ============================================================================
# camera_realign
# ============================================================================
"""Replace a severely misaligned camera fragment with independent SAM geometry.

Low IoU with an inaccurate input box is allowed only when the candidate owns
that location, has stronger visible sides, and removed foreground belongs to
other independently confirmed instances or thin contour margins.
"""

def camera_realign__refine(image, objects, proposals, features, minimum_quality=0.94):
    (h, w) = image.shape[:2]
    median = features['median_area']
    hint = features['scene_grid']
    if not median or not hint or hint['confidence'] < 0.8:
        return (objects, [])
    old = [tiou__to_poly(o['points']) for o in objects]
    anchors = [p for (i, p) in enumerate(old) if 0.75 * median <= p.area <= 1.25 * median and features['objects'][i]['foreground_fraction'] >= 0.95]
    if len(anchors) < 4:
        return (objects, [])
    reference = np.median([_frozen_localization_camera_recovery.scene_dimensions(p, hint) for p in anchors], axis=0)
    candidates = []
    for (j, c) in enumerate(proposals):
        if c['quality'] < minimum_quality or c['features']['foreground_fraction'] < 0.95:
            continue
        q = tiou__to_poly(c['points'])
        edge = _frozen_sam_auto_fusion.edge_properties(image, c['points'], hint)
        if edge['angle_error'] > 6 or edge['edge_evidence'] < 0.12:
            continue
        candidates.append((j, c, q, edge))
    result = [dict(o) for o in objects]
    current = list(old)
    actions = []
    for (i, p) in enumerate(old):
        if p.area < 256 or min(p.bounds[0], p.bounds[1], w - p.bounds[2], h - p.bounds[3]) > 2:
            continue
        before = _frozen_sam_auto_fusion.edge_properties(image, objects[i]['points'], hint)
        if side_repair__side_error(p, hint, w, h) < 7 or before['angle_error'] < 5:
            continue
        options = []
        for (j, c, q, edge) in candidates:
            common = p.intersection(q).area
            overlap = common / p.union(q).area
            ratios = _frozen_localization_camera_recovery.scene_dimensions(q, hint) / reference
            if not 0.35 <= q.area / p.area <= 1.15 or overlap < 0.3 or common / q.area < 0.75:
                continue
            if min(q.bounds[0], q.bounds[1], w - q.bounds[2], h - q.bounds[3]) > 2 or np.any(ratios > 1.3) or ratios.max() < 0.75:
                continue
            if not camera_cut__axes_supported(q, hint, ratios, w, h, tolerance=2.0):
                continue
            if before['angle_error'] - edge['angle_error'] < 3 or edge['edge_evidence'] < before['edge_evidence'] + 0.08:
                continue
            if glare_guard__protect_glare(image, objects[i]['points'], c['points'])[1]['rejected']:
                continue
            if any((q.intersection(r).area - p.intersection(r).area > 0.02 * min(q.area, r.area) for (k, r) in enumerate(current) if k != i)):
                continue
            peers = [r for (k, r) in enumerate(current) if k != i and r.intersects(p)]
            confirmed = [r for (_, cc, r, _) in candidates if any((r.intersection(s).area / r.union(s).area >= 0.8 for s in peers))]
            explained = unary_union(peers + confirmed) if peers or confirmed else None
            (a, b, cc, d) = p.bounds
            (a, b) = (max(0, int(a) - 3), max(0, int(b) - 3))
            (cc, d) = (min(w, int(cc) + 4), min(h, int(d) + 4))
            target = np.zeros((d - b, cc - a), np.uint8)
            covered = np.zeros_like(target)
            other = np.zeros_like(target)

            def paint(mask, poly):
                if poly.geom_type == 'Polygon':
                    cv2.fillPoly(mask, [np.rint(np.asarray(poly.exterior.coords) - [a, b]).astype('int32')], 1)
                elif poly.geom_type in ['MultiPolygon', 'GeometryCollection']:
                    for part in poly.geoms:
                        paint(mask, part)
            paint(target, p)
            paint(covered, q)
            if explained is not None:
                paint(other, explained)
            other = cv2.dilate(other, np.ones((5, 5), np.uint8))
            loss = ((target > 0) & (covered == 0) & (other == 0) & (image[b:d, a:cc].max(2) > 8)).astype('uint8')
            radius = float(cv2.distanceTransform(loss, cv2.DIST_L2, 5).max())
            if loss.sum() > max(32, 0.08 * p.area) or radius > max(3.0, 0.025 * np.sqrt(p.area)):
                continue
            options.append((edge['edge_evidence'] + 0.03 * c['quality'], j, c, q, edge, overlap, int(loss.sum()), radius))
        if not options:
            continue
        (_, j, c, q, edge, overlap, lost, radius) = max(options, key=lambda r: r[0])
        current[i] = q
        result[i] = dict(objects[i], points=c['points'], bbox=list(q.bounds), box=list(q.bounds), geometry_source='independent_sam_camera_side_realign', needs_recrop=True)
        actions.append(dict(action='realign_severely_wrong_camera_side_from_sam', index=i, proposal=j, quality=c['quality'], input_iou=overlap, area_ratio=q.area / p.area, before_edge=before, after_edge=edge, unexplained_foreground_loss=lost, unexplained_loss_radius=radius))
    return (result, actions)
