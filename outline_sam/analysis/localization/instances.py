"""Consolidated instances policies; functions retain descriptive source-family prefixes."""
from . import common as _common
from . import legacy as _legacy
from . import geometry as _geometry
from . import scene as _scene
import numpy as np
from shapely.ops import unary_union as unary_union
import cv2 as cv2
from shapely.geometry import box as box
from shapely.geometry import Polygon as Polygon
from pathlib import Path as Path
from PIL import Image as Image
from itertools import product as product
import sys as sys
import csv as csv
import torch as torch
_frozen_localization_audit = _legacy.module('localization_audit')
_frozen_localization_audit_local_sam = _legacy.module('localization_audit_local_sam')
_frozen_localization_audit_semantic_context = _legacy.module('localization_audit_semantic_context')
_frozen_localization_camera_recovery = _legacy.module('localization_camera_recovery')
_frozen_localization_fusion_eval = _legacy.module('localization_fusion_eval')
_frozen_localization_instance_resegment = _legacy.module('localization_instance_resegment')
_frozen_localization_refine = _legacy.module('localization_refine')
_frozen_localization_shape_sam = _legacy.module('localization_shape_sam')
_frozen_localization_shape_select = _legacy.module('localization_shape_select')
_frozen_sam2_auto = _legacy.module('sam2_auto')
_frozen_sam_auto_fusion = _legacy.module('sam_auto_fusion')

# ============================================================================
# mask_conflicts
# ============================================================================
"""Resolve overlapping module borders with independent SAM masks and pixels.

Experimental. No labels, reasons, image IDs or annotations are inspected.
"""

def mask_conflicts__refine(image, objects, proposals, features):
    (h, w) = image.shape[:2]
    median = features['median_area']
    hint = features['scene_grid']
    if not hint or hint['confidence'] < 0.8 or len(objects) < 4:
        return (objects, [])
    old = [_scene.tiou__to_poly(o['points']) for o in objects]
    anchors = [_scene.audit_refine__major_axis(p)[1:] for (i, p) in enumerate(old) if 0.75 * median <= p.area <= 1.25 * median and features['objects'][i]['foreground_fraction'] >= 0.95]
    if len(anchors) < 4:
        return (objects, [])
    reference = np.median(anchors, axis=0)

    def overlap(a, b):
        return a.intersection(b).area / min(a.area, b.area) if a.intersects(b) else 0.0
    peers = [{j for (j, q) in enumerate(old) if j != i and overlap(p, q) >= 0.025} for (i, p) in enumerate(old)]
    if not any(peers) and (not any((p.area >= 1.65 * median for p in old))):
        return (objects, [])
    edges = [_frozen_sam_auto_fusion.edge_properties(image, o['points'], hint) for o in objects]
    errors = [_scene.side_repair__side_error(p, hint, w, h) for p in old]
    valid = []
    for (j, c) in enumerate(proposals):
        f = c['features']
        if c['quality'] < 0.94 or f['foreground_fraction'] < 0.95 or f['rectangularity'] < 0.8:
            continue
        q = _scene.tiou__to_poly(c['points'])
        if not q or not q.is_valid or q.area < max(32, 0.025 * median):
            continue
        camera = min(q.bounds[0], q.bounds[1], w - q.bounds[2], h - q.bounds[3]) <= 2
        ratios = np.asarray(_scene.audit_refine__major_axis(q)[1:]) / reference
        if np.any(ratios > 1.3) or (not camera and (np.any(ratios < 0.75) or not 0.65 <= q.area / median <= 1.4)):
            continue
        edge = _frozen_sam_auto_fusion.edge_properties(image, c['points'], hint)
        error = _scene.side_repair__side_error(q, hint, w, h)
        if edge['angle_error'] > 4 or edge['edge_evidence'] < 0.08:
            continue
        valid.append((j, c, q, edge, error))
    choices = []
    for (i, p) in enumerate(old):
        if not peers[i]:
            continue
        for (j, c, q, edge, error) in valid:
            iou = p.intersection(q).area / p.union(q).area
            if iou < 0.7:
                continue
            angle_gain = errors[i] - error
            edge_gain = edge['edge_evidence'] - edges[i]['edge_evidence']
            before = sum((p.intersection(old[k]).area for k in peers[i]))
            after = sum((q.intersection(old[k]).area for k in peers[i]))
            if before - after < 0.005 * p.area:
                continue
            if not (angle_gain >= 1.0 and errors[i] >= 2.0 or edge_gain >= 0.15):
                continue
            if any((overlap(q, r) > 0.03 and q.intersection(r).area - p.intersection(r).area > 0.01 * min(q.area, r.area) for (k, r) in enumerate(old) if k != i and k not in peers[i])):
                continue
            score = 2 * iou + 0.05 * c['quality'] + 0.1 * min(edge_gain, 1) + 0.03 * min(angle_gain, 5)
            choices.append((score, i, j, c, q, edge, error, before, after))
    selected = {}
    used = []
    for row in sorted(choices, key=lambda r: r[0], reverse=True):
        (_, i, j, c, q, *_) = row
        if i in selected or any((overlap(q, r) >= 0.6 for r in used)):
            continue
        selected[i] = row
        used.append(q)
    changed = True
    while changed:
        changed = False
        for (i, row) in list(selected.items()):
            q = row[4]
            for (k, p) in enumerate(old):
                if k == i:
                    continue
                r = selected[k][4] if k in selected else p
                if overlap(q, r) > 0.05 and q.intersection(r).area - old[i].intersection(p).area > 0.005 * min(q.area, r.area):
                    del selected[i]
                    changed = True
                    break
    result = [dict(o) for o in objects]
    actions = []
    for (i, row) in selected.items():
        (_, _, j, c, q, edge, error, before, after) = row
        result[i] = dict(objects[i], points=c['points'], bbox=list(q.bounds), box=list(q.bounds), geometry_source='independent_sam2_conflict_border', needs_recrop=True)
        actions.append(dict(action='repair_overlapping_border_from_mask', index=i, proposal=j, quality=c['quality'], before_side_error=errors[i], after_side_error=error, before_edge=edges[i]['edge_evidence'], after_edge=edge['edge_evidence'], before_overlap_area=before, after_overlap_area=after))
    return (result, actions)


# ============================================================================
# mask_unit_ownership
# ============================================================================
"""Reconcile complete physical SAM2 masks with fragmented instance inventories.

Candidates are independent pixel masks already generated by the pipeline. Image
names and labels never select geometry. A full-size photo-edge owner cannot
absorb a preceding real sliver; only a demonstrably clipped owner can do so.
"""

def mask_unit_ownership__refine(image, objects, proposals, features=None):
    state = features or _scene.audit_refine__inspect(image, objects)
    normal = _frozen_localization_instance_resegment.normal_reference(image, objects, state)
    if normal is None:
        return ([dict(o) for o in objects], [])
    (hint, typical, reference) = normal
    (h, w) = image.shape[:2]
    old = [_scene.tiou__to_poly(o['points']) for o in objects]
    current = list(old)
    dims = [_frozen_localization_camera_recovery.scene_dimensions(p, hint) for p in old]
    references = [reference]
    for (i, p) in enumerate(old):
        d = dims[i]
        if state['objects'][i]['foreground_fraction'] < 0.98 or p.area < 0.5 * state['median_area'] or p.area > 3 * state['median_area'] or (not 1.35 <= max(d) / min(d) <= 2.25):
            continue
        peers = [dims[j] for (j, r) in enumerate(old) if state['objects'][j]['foreground_fraction'] >= 0.98 and np.all(np.abs(dims[j] / d - 1) <= 0.12)]
        if len(peers) >= 4:
            r = np.median(peers, axis=0)
            if not any((np.all(np.abs(r / v - 1) < 0.1) for v in references)):
                references.append(r)
    pool = []
    for c in proposals:
        f = c.get('features', {})
        if c.get('quality', 0) < 0.94 or f.get('foreground_fraction', 0) < 0.98 or f.get('solidity', 0) < 0.95 or (f.get('rectangularity', 0) < 0.85):
            continue
        q = _scene.tiou__to_poly(c['points'])
        if not q or not q.is_valid or q.area < 32:
            continue
        d = _frozen_localization_camera_recovery.scene_dimensions(q, hint)
        plausible = []
        for ref in references:
            ratios = d / ref
            if np.any(ratios > 1.25) or ratios.max() < 0.8 or (not _scene.camera_cut__axes_supported(q, hint, ratios, w, h, tolerance=6.51)):
                continue
            if np.all(ratios >= 0.8) or min(q.bounds[0], q.bounds[1], w - q.bounds[2], h - q.bounds[3]) <= 6.51:
                plausible.append(ref)
        if not plausible:
            continue
        edge = _frozen_sam_auto_fusion.edge_properties(image, c['points'], hint)
        if edge['angle_error'] > 4:
            continue
        pool.append((c, q, d, plausible, edge))
    removed = set()
    replacements = {}
    actions = []
    for (i, p) in enumerate(old):
        if i in replacements:
            continue
        peers = [j for (j, r) in enumerate(old) if j != i and j not in replacements and (p.intersection(r).area > 0.08 * min(p.area, r.area))]
        if len(peers) != 1:
            continue
        j = peers[0]
        r = old[j]
        candidates = []
        for (index, target) in [(i, p), (j, r)]:
            options = []
            for (c, q, d, refs, edge) in pool:
                overlap = q.intersection(target).area / q.union(target).area
                if overlap >= 0.6:
                    options.append((overlap + 0.02 * c['quality'], c, q, d, edge))
            candidates.append(sorted(options, key=lambda x: -x[0])[:8])
        choices = []
        for a in candidates[0]:
            for b in candidates[1]:
                (qa, qb) = (a[2], b[2])
                if qa.intersection(qb).area > 0.03 * min(qa.area, qb.area):
                    continue
                others = [s for (k, s) in enumerate(current) if k not in [i, j]]
                after = qa.union(qb)
                before = p.union(r)
                if any((after.intersection(s).area - before.intersection(s).area > 0.01 * min(after.area, s.area) for s in others)):
                    continue
                (loss, radius) = _scene.visible_loss__visible_loss(image, before, after, others)
                if loss > max(16, 0.03 * before.area) or radius > max(2.5, 0.025 * min(reference)):
                    continue
                if qa.intersection(qb).area > 0.3 * p.intersection(r).area:
                    continue
                choices.append((a[0] + b[0], a, b, loss, radius))
        if not choices:
            continue
        (_, a, b, loss, radius) = max(choices, key=lambda x: x[0])
        for (index, choice) in [(i, a), (j, b)]:
            (c, q) = (choice[1], choice[2])
            current[index] = q
            replacements[index] = dict(objects[index], points=c['points'], bbox=list(q.bounds), box=list(q.bounds), geometry_source='joint_independent_sam2_unit_ownership', needs_recrop=True)
        actions.append(dict(action='jointly_resegment_overlapping_physical_units', indexes=[i, j], qualities=[a[1]['quality'], b[1]['quality']], unexplained_visible_pixels=loss, unexplained_max_radius=radius))
    for (c, q, d, refs, edge) in sorted(pool, key=lambda row: (-row[0]['quality'], -row[1].area)):
        ids = [i for (i, p) in enumerate(current) if i not in removed and i not in replacements and (p.area <= 1.25 * q.area) and (q.intersection(p).area >= 0.86 * p.area)]
        if len(ids) < 2:
            continue
        union = unary_union([current[i] for i in ids])
        overlap = q.intersection(union).area / q.union(union).area
        if overlap < 0.8:
            continue
        other = [r for (j, r) in enumerate(current) if j not in ids and j not in removed]
        if any((q.intersection(r).area > 0.04 * min(q.area, r.area) for r in other)):
            continue
        protected = False
        for i in ids:
            p = current[i]
            pd = _frozen_localization_camera_recovery.scene_dimensions(p, hint)
            for (coordinate, bound, axis) in [(0, 0, 0), (0, w, 0), (1, 0, 1), (1, h, 1)]:
                pts = np.asarray(p.exterior.coords)[:-1]
                at_photo = any((max(abs(a[coordinate] - bound), abs(b[coordinate] - bound)) <= 6.51 and np.linalg.norm(b - a) > 0.5 * min(reference) for (a, b) in zip(pts, np.roll(pts, -1, axis=0))))
                if not at_photo:
                    continue
                angle = np.deg2rad(hint['angle'])
                axes = [np.array([np.cos(angle), np.sin(angle)]), np.array([-np.sin(angle), np.cos(angle)])]
                na = int(np.argmax([abs(a[coordinate]) for a in axes]))
                if pd[na] < 0.15 * reference[na] and d[na] >= 0.85 * reference[na]:
                    protected = True
        if protected:
            continue
        (loss, radius) = _scene.visible_loss__visible_loss(image, union, q, other)
        if loss > max(16, 0.03 * union.area) or radius > max(2.5, 0.025 * min(reference)):
            continue
        removed.update(ids)
        index = max(ids, key=lambda i: current[i].area)
        replacements[index] = dict(points=c['points'], bbox=list(q.bounds), box=list(q.bounds), geometry_source='independent_sam2_physical_unit_ownership', new_instance=True, needs_recrop=True, needs_classification=True, classification_status='unclassified')
        current[index] = q
        actions.append(dict(action='reconcile_fragments_with_independent_sam2_unit', indexes=ids, quality=c['quality'], input_union_iou=overlap, unexplained_visible_pixels=loss, unexplained_max_radius=radius, candidate_dimensions=d.tolist(), reference_dimensions=reference.tolist(), edge_evidence=edge['edge_evidence']))
    return ([replacements[i] if i in replacements else dict(o) for (i, o) in enumerate(objects) if i in replacements or i not in removed], actions)


# ============================================================================
# outer_expansion
# ============================================================================
"""Recover inset outer sides using independent masks and visible black borders.

An internal cell wire can have strong contrast, so gradient strength alone is
not sufficient. Expansion requires a real foreground-to-background boundary.
"""

def outer_expansion__outer_edges(image, poly, foreground=None):
    (h, w) = image.shape[:2]
    minor = _scene.audit_refine__major_axis(poly)[1]
    if minor < 12:
        return []
    pp = np.asarray(poly.exterior.coords)[:-1]
    center = np.asarray(poly.centroid.coords[0])
    if foreground is None:
        foreground = (image.max(2) > 8).astype('float32')
    offsets = np.arange(1, max(12, int(0.25 * minor)) + 1, dtype=float)
    rows = []
    for (a, b) in zip(pp, np.roll(pp, -1, axis=0)):
        v = b - a
        length = np.linalg.norm(v)
        if length < max(8, 0.6 * minor):
            continue
        if any((max(abs(a[axis] - bound), abs(b[axis] - bound)) <= 2 for (axis, bound) in [(0, 0), (1, 0), (0, w), (1, h)])):
            continue
        normal = np.array([-v[1], v[0]]) / length
        if normal @ (center - (a + b) / 2) > 0:
            normal = -normal
        samples = a + np.linspace(0.15, 0.85, 24)[:, None] * v
        xy = samples[None, :, :] + offsets[:, None, None] * normal
        values = cv2.remap(foreground, xy[:, :, 0].astype('float32'), xy[:, :, 1].astype('float32'), cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
        black = (values < 0.5).mean(axis=1)
        hits = [k for k in range(len(offsets) - 2) if np.all(black[k:k + 3] >= 0.8)]
        if hits:
            rows.append(dict(a=a, b=b, normal=normal, gap=float(offsets[hits[0]]), minor=minor))
    return rows

def outer_expansion__needs_outer(image, objects, features):
    median = features['median_area']
    foreground = (image.max(2) > 8).astype('float32')
    return any((0.65 * median <= _scene.tiou__to_poly(o['points']).area <= 1.4 * median and features['objects'][i]['foreground_fraction'] >= 0.98 and any((r['gap'] >= max(8.0, 0.04 * r['minor']) for r in outer_expansion__outer_edges(image, _scene.tiou__to_poly(o['points']), foreground))) for (i, o) in enumerate(objects)))

def outer_expansion__refine(image, objects, proposals, features):
    (h, w) = image.shape[:2]
    median = features['median_area']
    hint = features['scene_grid']
    old = [_scene.tiou__to_poly(o['points']) for o in objects]
    if not median or not hint or hint['confidence'] < 0.8:
        return (objects, [])
    foreground = (image.max(2) > 8).astype('float32')
    suspects = {i: [r for r in outer_expansion__outer_edges(image, p, foreground) if r['gap'] >= max(8.0, 0.04 * r['minor'])] for (i, p) in enumerate(old) if 0.65 * median <= p.area <= 1.4 * median and features['objects'][i]['foreground_fraction'] >= 0.98}
    suspects = {i: r for (i, r) in suspects.items() if r}
    if not suspects:
        return (objects, [])
    choices = []
    for (j, c) in enumerate(proposals):
        f = c['features']
        if c['quality'] < 0.94 or f['foreground_fraction'] < 0.98 or f['rectangularity'] < 0.8:
            continue
        q = _scene.tiou__to_poly(c['points'])
        if not q or not q.is_valid or _frozen_sam_auto_fusion.edge_properties(image, c['points'], hint)['angle_error'] > 4:
            continue
        edges = None
        for (i, outer) in suspects.items():
            p = old[i]
            common = p.intersection(q).area
            overlap = common / p.union(q).area
            if not 1.02 <= q.area / p.area <= 1.25 or overlap < 0.75 or common / p.area < 0.97:
                continue
            if any((q.intersection(r).area - p.intersection(r).area > 0.01 * min(q.area, r.area) for (k, r) in enumerate(old) if k != i)):
                continue
            if edges is None:
                edges = outer_expansion__outer_edges(image, q, foreground)
            agreements = []
            for before in outer:
                for after in edges:
                    if before['normal'] @ after['normal'] < 0.995 or after['gap'] > max(5.0, 0.03 * before['minor']):
                        continue
                    movement = (after['a'] + after['b'] - (before['a'] + before['b'])) / 2 @ before['normal']
                    if movement >= max(5.0, 0.03 * before['minor']) and abs(movement - (before['gap'] - after['gap'])) <= max(4.0, 0.04 * before['minor']):
                        agreements.append(dict(before_gap=before['gap'], after_gap=after['gap'], movement=float(movement)))
            if agreements:
                choices.append((overlap + 0.05 * c['quality'], i, j, c, q, agreements))
    result = [dict(o) for o in objects]
    used = set()
    actions = []
    for (score, i, j, c, q, agreements) in sorted(choices, key=lambda r: r[0], reverse=True):
        if i in used:
            continue
        used.add(i)
        result[i] = dict(objects[i], points=c['points'], bbox=list(q.bounds), box=list(q.bounds), geometry_source='independent_sam2_outer_boundary_expansion', needs_recrop=True)
        actions.append(dict(action='expand_inset_outer_side_from_mask', index=i, proposal=j, quality=c['quality'], area_ratio=q.area / old[i].area, outer_boundary_evidence=agreements))
    return (result, actions)


# ============================================================================
# outer_line
# ============================================================================
"""Fit a visible straight foreground/black exterior, keeping other sides fixed.

Only sustained black-background transitions support a fit. Cell wires, bright
inter-module seams, and ambiguous irregular silhouettes provide no evidence.
The inputs contain no image IDs, labels, prompts or annotation coordinates.
"""

def outer_line__fit_edge(foreground, a, b, center, minor):
    v = b - a
    length = np.linalg.norm(v)
    if length < max(24, 0.6 * minor):
        return None
    tangent = v / length
    normal = np.array([-tangent[1], tangent[0]])
    if normal @ (center - (a + b) / 2) > 0:
        normal = -normal
    distance = max(12, int(0.1 * minor))
    offsets = np.arange(-distance, distance + 1, dtype=float)
    samples = a + np.linspace(0.12, 0.88, 40)[:, None] * v
    xy = samples[:, None, :] + offsets[None, :, None] * normal
    values = cv2.remap(foreground, xy[:, :, 0].astype('float32'), xy[:, :, 1].astype('float32'), cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
    hits = []
    for (sample, row) in zip(samples, values):
        candidates = [j for j in range(8, len(offsets) - 8) if row[j - 8:j].mean() >= 0.95 and row[j:j + 8].mean() <= 0.05]
        if candidates:
            j = min(candidates, key=lambda j: abs(offsets[j]))
            hits.append(sample + (offsets[j] - 0.5) * normal)
    if len(hits) < 36:
        return None
    hits = np.asarray(hits, dtype='float32')
    line = cv2.fitLine(hits, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
    direction = line[:2].astype(float)
    origin = line[2:].astype(float)
    fitted = np.array([-direction[1], direction[0]])
    if fitted @ normal < 0:
        fitted = -fitted
    if fitted @ normal < np.cos(np.deg2rad(6)):
        return None
    residual = np.abs((hits - origin) @ fitted)
    good = residual <= 1.5
    if good.mean() < 0.9 or np.mean(residual[good]) > 0.7:
        return None
    position = float(origin @ fitted)
    movements = (position - samples @ fitted) / (normal @ fitted)
    if np.mean(np.abs(movements)) < 3 or np.max(np.abs(movements)) < max(5, 0.01 * minor):
        return None
    return (fitted, position, dict(rays=len(hits), inlier_fraction=float(good.mean()), mean_residual=float(np.mean(residual[good])), mean_absolute_movement=float(np.mean(np.abs(movements))), endpoint_movements=[float(movements[0]), float(movements[-1])]))

def outer_line__refine(image, objects, proposals, features):
    (h, w) = image.shape[:2]
    median = features['median_area']
    hint = features['scene_grid']
    if not median or not hint or hint['confidence'] < 0.8:
        return (objects, [])
    foreground = (image.max(2) > 8).astype('float32')
    old = [_scene.tiou__to_poly(o['points']) for o in objects]
    current = list(old)
    actions = []
    span = 4 * max(h, w)
    for (i, p) in enumerate(old):
        if not 0.6 * median <= p.area <= 1.65 * median or features['objects'][i]['foreground_fraction'] < 0.98:
            continue
        if p.area < 0.995 * p.convex_hull.area:
            continue
        minor = _scene.audit_refine__major_axis(p)[1]
        points = np.asarray(p.exterior.coords)[:-1]
        center = np.asarray(p.centroid.coords[0])
        lines = []
        fits = []
        for (a, b) in zip(points, np.roll(points, -1, axis=0)):
            v = b - a
            length = np.linalg.norm(v)
            if length < 1e-06:
                continue
            normal = np.array([-v[1], v[0]]) / length
            if normal @ (center - (a + b) / 2) > 0:
                normal = -normal
            at_camera = any((max(abs(a[axis] - bound), abs(b[axis] - bound)) <= 2 for (axis, bound) in [(0, 0), (1, 0), (0, w), (1, h)]))
            fitted = None if at_camera else outer_line__fit_edge(foreground, a, b, center, minor)
            if fitted is None:
                lines.append((normal, float(a @ normal)))
            else:
                (normal, position, evidence) = fitted
                lines.append((normal, position))
                fits.append(evidence)
        if not fits:
            continue
        q = box(0, 0, w, h)
        for (normal, position) in lines:
            q = _scene.shared_seam__half_plane(q, normal, position, True, span)
        if q.geom_type != 'Polygon' or not q.is_valid or (not 0.98 <= q.area / p.area <= 1.1):
            continue
        if q.intersection(p).area < 0.98 * p.area:
            continue
        if any((q.intersection(r).area - p.intersection(r).area > 0.005 * min(q.area, r.area) for (j, r) in enumerate(current) if j != i)):
            continue
        current[i] = q
        actions.append(dict(action='fit_verified_straight_black_exterior', index=i, area_ratio=q.area / p.area, evidence=fits))
    result = [dict(o) for o in objects]
    for (i, p) in enumerate(current):
        if p.equals(old[i]):
            continue
        pts = np.round(np.asarray(p.exterior.coords)[:-1], 3).tolist()
        rounded = _scene.tiou__to_poly(pts)
        result[i] = dict(objects[i], points=pts, bbox=list(rounded.bounds), box=list(rounded.bounds), geometry_source='verified_black_exterior_line', needs_recrop=True)
    return (result, actions)


# ============================================================================
# final_outer_line
# ============================================================================
"""Fit a visible straight foreground/black exterior, keeping other sides fixed.

Only sustained black-background transitions support a fit. Cell wires, bright
inter-module seams, and ambiguous irregular silhouettes provide no evidence.
The inputs contain no image IDs, labels, prompts or annotation coordinates.
"""

def final_outer_line__fit_edge(foreground, a, b, center, minor):
    v = b - a
    length = np.linalg.norm(v)
    if length < max(24, 0.6 * minor):
        return None
    tangent = v / length
    normal = np.array([-tangent[1], tangent[0]])
    if normal @ (center - (a + b) / 2) > 0:
        normal = -normal
    distance = max(12, int(0.1 * minor))
    offsets = np.arange(-distance - 8, distance + 9, dtype=float)
    samples = a + np.linspace(0.12, 0.88, 40)[:, None] * v
    xy = samples[:, None, :] + offsets[None, :, None] * normal
    values = cv2.remap(foreground, xy[:, :, 0].astype('float32'), xy[:, :, 1].astype('float32'), cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
    hits = []
    for (sample, row) in zip(samples, values):
        candidates = [j for j in range(8, len(offsets) - 8) if row[j - 8:j].mean() >= 0.95 and row[j:j + 8].mean() <= 0.05]
        if candidates:
            j = min(candidates, key=lambda j: abs(offsets[j]))
            hits.append(sample + (offsets[j] - 0.5) * normal)
    if len(hits) < 36:
        return None
    hits = np.asarray(hits, dtype='float32')
    line = cv2.fitLine(hits, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
    direction = line[:2].astype(float)
    origin = line[2:].astype(float)
    fitted = np.array([-direction[1], direction[0]])
    if fitted @ normal < 0:
        fitted = -fitted
    if fitted @ normal < np.cos(np.deg2rad(6)):
        return None
    residual = np.abs((hits - origin) @ fitted)
    good = residual <= 1.5
    if good.mean() < 0.9 or np.mean(residual[good]) > 0.7:
        return None
    position = float(origin @ fitted)
    movements = (position - samples @ fitted) / (normal @ fitted)
    if np.mean(np.abs(movements)) < 3 or np.max(np.abs(movements)) < max(5, 0.01 * minor):
        return None
    return (fitted, position, dict(rays=len(hits), inlier_fraction=float(good.mean()), mean_residual=float(np.mean(residual[good])), mean_absolute_movement=float(np.mean(np.abs(movements))), endpoint_movements=[float(movements[0]), float(movements[-1])]))

def final_outer_line__refine(image, objects, proposals=(), features=None):
    if features is None:
        from . import scene as _lazy_scene
        inspect = _lazy_scene.audit_refine__inspect
        features = inspect(image, objects)
    (h, w) = image.shape[:2]
    median = features['median_area']
    hint = features['scene_grid']
    if not median or not hint or hint['confidence'] < 0.8:
        return (objects, [])
    foreground = (image.max(2) > 8).astype('float32')
    old = [_scene.tiou__to_poly(o['points']) for o in objects]
    current = list(old)
    actions = []
    span = 4 * max(h, w)
    for (i, p) in enumerate(old):
        if not 0.6 * median <= p.area <= 1.65 * median or features['objects'][i]['foreground_fraction'] < 0.98:
            continue
        if p.area < 0.995 * p.convex_hull.area:
            continue
        minor = _scene.audit_refine__major_axis(p)[1]
        points = np.asarray(p.exterior.coords)[:-1]
        center = np.asarray(p.centroid.coords[0])
        lines = []
        fits = []
        for (a, b) in zip(points, np.roll(points, -1, axis=0)):
            v = b - a
            length = np.linalg.norm(v)
            if length < 1e-06:
                continue
            normal = np.array([-v[1], v[0]]) / length
            if normal @ (center - (a + b) / 2) > 0:
                normal = -normal
            at_camera = any((max(abs(a[axis] - bound), abs(b[axis] - bound)) <= 2 for (axis, bound) in [(0, 0), (1, 0), (0, w), (1, h)]))
            fitted = None if at_camera else final_outer_line__fit_edge(foreground, a, b, center, minor)
            if fitted is None:
                lines.append((normal, float(a @ normal)))
            else:
                (normal, position, evidence) = fitted
                lines.append((normal, position))
                fits.append(evidence)
        if not fits:
            continue
        q = box(0, 0, w, h)
        for (normal, position) in lines:
            q = _scene.shared_seam__half_plane(q, normal, position, True, span)
        if q.geom_type != 'Polygon' or not q.is_valid or (not 0.98 <= q.area / p.area <= 1.1):
            continue
        if q.intersection(p).area < 0.98 * p.area:
            continue
        if any((q.intersection(r).area - p.intersection(r).area > 0.005 * min(q.area, r.area) for (j, r) in enumerate(current) if j != i)):
            continue
        current[i] = q
        actions.append(dict(action='fit_verified_straight_black_exterior', index=i, area_ratio=q.area / p.area, evidence=fits))
    result = [dict(o) for o in objects]
    for (i, p) in enumerate(current):
        if p.equals(old[i]):
            continue
        pts = np.round(np.asarray(p.exterior.coords)[:-1], 3).tolist()
        rounded = _scene.tiou__to_poly(pts)
        result[i] = dict(objects[i], points=pts, bbox=list(rounded.bounds), box=list(rounded.bounds), geometry_source='verified_black_exterior_line', needs_recrop=True)
    return (result, actions)


# ============================================================================
# overlap_image_seam
# ============================================================================
"""Clip conflicting shared sides only at a sustained visible physical frame."""

def overlap_image_seam__refine(image, objects, proposals, features):
    (h, w) = image.shape[:2]
    median = features['median_area']
    hint = features['scene_grid']
    if not median or not hint or hint['confidence'] < 0.8:
        return (objects, [])
    old = [_scene.tiou__to_poly(o['points']) for o in objects]
    current = list(old)
    actions = []
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype('float32')
    eligible = [i for (i, p) in enumerate(old) if 0.6 * median <= p.area <= 1.65 * median and features['objects'][i]['foreground_fraction'] >= 0.95]
    for (ii, i) in enumerate(eligible):
        for j in eligible[ii + 1:]:
            (p, q) = (current[i], current[j])
            if not p.intersects(q):
                continue
            overlap = p.intersection(q).area / min(p.area, q.area)
            if not 0.015 <= overlap <= 0.25:
                continue
            pair = _scene.shared_seam__edge_pair(p, q)
            if pair is None:
                continue
            (normal, position, thickness) = pair
            widths = [np.ptp(np.asarray(r.exterior.coords) @ normal) for r in [p, q]]
            if not 0.5 <= thickness <= 0.25 * min(widths):
                continue
            positions = np.arange(position - thickness / 2 - 2, position + thickness / 2 + 2.1, 0.5)
            (scores, support) = _scene.camera_image_split__band_profile(gray, p.intersection(q).convex_hull, normal, positions)
            good = np.flatnonzero((scores >= 0.1) & (support >= 0.8))
            if not len(good):
                continue
            selected = max(good, key=lambda n: scores[n])
            pos = float(positions[selected])
            a = _scene.shared_seam__half_plane(p, normal, pos, True, 4 * max(w, h))
            b = _scene.shared_seam__half_plane(q, normal, pos, False, 4 * max(w, h))
            if any((r.geom_type != 'Polygon' or not r.is_valid or r.area < 0.85 * before.area for (r, before) in zip([a, b], [p, q]))) or a.intersection(b).area > 1e-05:
                continue
            (current[i], current[j]) = (a, b)
            actions.append(dict(action='clip_overlap_at_visible_physical_frame', indexes=[i, j], input_overlap_fraction=overlap, overlap_thickness=thickness, band_contrast=float(scores[selected]), ray_support=float(support[selected]), retained_fractions=[a.area / p.area, b.area / q.area]))
    result = [dict(o) for o in objects]
    for (i, p) in enumerate(current):
        if p.equals(old[i]):
            continue
        pts = np.round(np.asarray(p.exterior.coords)[:-1], 3).tolist()
        rounded = _scene.tiou__to_poly(pts)
        result[i] = dict(objects[i], points=pts, bbox=list(rounded.bounds), box=list(rounded.bounds), geometry_source='image_verified_overlap_seam', needs_recrop=True)
    return (result, actions)


# ============================================================================
# final_frame_gap
# ============================================================================
"""Close small facing-mask gaps only at a visible continuous physical frame.

Both units expand to the same measured seam; black collage/photo gaps remain
unfilled. This never shrinks an existing unit or divides a cell into instances.
"""

def final_frame_gap__foreground_fraction(image, poly):
    if poly.is_empty or poly.area < 1:
        return 1.0
    (h, w) = image.shape[:2]
    (a, b, c, d) = poly.bounds
    (a, b) = (max(0, int(a) - 1), max(0, int(b) - 1))
    (c, d) = (min(w, int(c) + 2), min(h, int(d) + 2))
    mask = np.zeros((d - b, c - a), np.uint8)
    parts = [poly] if poly.geom_type == 'Polygon' else list(poly.geoms) if hasattr(poly, 'geoms') else []
    for part in parts:
        if part.geom_type == 'Polygon' and (not part.is_empty):
            cv2.fillPoly(mask, [np.rint(np.asarray(part.exterior.coords) - [a, b]).astype('int32')], 1)
    return float(((mask > 0) & (image[b:d, a:c].max(2) > 8)).sum() / max(mask.sum(), 1))

def final_frame_gap__refine(image, objects, proposals=(), features=None):
    state = features or _scene.audit_refine__inspect(image, objects)
    normal = _frozen_localization_instance_resegment.normal_reference(image, objects, state)
    if normal is None:
        return ([dict(o) for o in objects], [])
    (hint, typical, reference) = normal
    (h, w) = image.shape[:2]
    ang = np.deg2rad(hint['angle'])
    axes = np.array([[np.cos(ang), np.sin(ang)], [-np.sin(ang), np.cos(ang)]])
    ps = [_scene.tiou__to_poly(o['points']) for o in objects]
    dims = [_frozen_localization_camera_recovery.scene_dimensions(p, hint) / reference for p in ps]
    sides = []
    for (i, p) in enumerate(ps):
        photo = min(p.bounds[0], p.bounds[1], w - p.bounds[2], h - p.bounds[3]) <= 6.51
        if state['objects'][i]['foreground_fraction'] < 0.98 or np.any(dims[i] >= 1.25) or dims[i].max() < 0.75 or (dims[i].min() < (0.1 if photo else 0.75)):
            continue
        pp = np.asarray(p.exterior.coords)[:-1]
        center = np.asarray(p.centroid.coords[0])
        for (side, (a, b)) in enumerate(zip(pp, np.roll(pp, -1, axis=0))):
            v = b - a
            length = np.linalg.norm(v)
            if length < 0.65 * min(reference):
                continue
            axis = int(np.argmin(abs(axes @ v) / length))
            (n, t) = (axes[axis], axes[1 - axis])
            if abs(v @ n) / length > np.sin(np.deg2rad(8)) or length < 0.65 * reference[1 - axis]:
                continue
            mid = (a + b) / 2
            sign = 1 if (mid - center) @ n > 0 else -1
            slope = float(v @ n / (v @ t))
            intercept = float(a @ n - slope * (a @ t))
            sides.append(dict(i=i, side=side, a=a, b=b, axis=axis, n=n, t=t, sign=sign, slope=slope, intercept=intercept, mid=mid))
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype('float32')
    options = []
    for (k, a) in enumerate(sides):
        for b in sides[k + 1:]:
            if a['i'] == b['i'] or a['axis'] != b['axis'] or a['sign'] == b['sign']:
                continue
            axis = a['axis']
            (n, t) = (a['n'], a['t'])
            width = reference[axis]
            height = min(reference[1 - axis], np.ptp(np.asarray(ps[a['i']].exterior.coords) @ t), np.ptp(np.asarray(ps[b['i']].exterior.coords) @ t))
            if abs((a['mid'] - b['mid']) @ t) > 0.15 * height:
                continue
            if abs(a['slope'] - b['slope']) > 0.06:
                continue
            sign = a['sign']
            ta = np.sort(np.array([a['a'] @ t, a['b'] @ t]))
            tb = np.sort(np.array([b['a'] @ t, b['b'] @ t]))
            (lo, hi) = (max(ta[0], tb[0]), min(ta[1], tb[1]))
            if hi - lo < 0.7 * height:
                continue
            ts = np.array([lo, hi])
            la = a['slope'] * ts + a['intercept']
            lb = b['slope'] * ts + b['intercept']
            gap = (lb - la) * sign
            if gap.min() < 0.25 or gap.mean() < 3.0 or gap.max() > min(64, 0.18 * width):
                continue
            slope = (a['slope'] + b['slope']) / 2
            intercept = (a['intercept'] + b['intercept']) / 2
            nn = n - slope * t
            norm = np.linalg.norm(nn)
            nn /= norm
            hull = unary_union([ps[a['i']], ps[b['i']]]).convex_hull
            for offset in np.linspace(-min(20.0, 0.06 * width), min(20.0, 0.06 * width), 21):
                position = intercept / norm + offset
                (score, support) = _scene.camera_image_split__band_profile(gray, hull, nn, np.array([position]), 6)
                if score[0] < 0.045 or support[0] < 0.8:
                    continue
                changed = []
                moves = []
                valid = True
                for edge in [a, b]:
                    pp = np.asarray(ps[edge['i']].exterior.coords)[:-1].copy()
                    movement = []
                    for index in [edge['side'], (edge['side'] + 1) % len(pp)]:
                        move = (position - pp[index] @ nn) / (n @ nn)
                        movement.append(move * edge['sign'])
                        pp[index] += move * n
                    movement = np.array(movement)
                    if movement.min() < 0.05 or movement.mean() < 1.2 or movement.max() > min(40, 0.12 * width):
                        valid = False
                        break
                    strip = Polygon([edge['a'], edge['b'], pp[(edge['side'] + 1) % len(pp)], pp[edge['side']]])
                    if not strip.is_valid:
                        valid = False
                        break
                    q = ps[edge['i']].union(strip).intersection(box(0, 0, w, h))
                    if q.geom_type != 'Polygon' or not q.is_valid or ps[edge['i']].intersection(q).area < 0.999 * ps[edge['i']].area:
                        valid = False
                        break
                    if final_frame_gap__foreground_fraction(image, q.difference(ps[edge['i']].buffer(0.2))) < 0.97:
                        valid = False
                        break
                    changed.append(q)
                    moves.append(movement.tolist())
                if not valid:
                    continue
                ids = [a['i'], b['i']]
                if any((q.intersection(p).area - ps[i].intersection(p).area > 0.01 * min(q.area, p.area) for (q, i) in zip(changed, ids) for (j, p) in enumerate(ps) if j not in ids)):
                    continue
                if changed[0].intersection(changed[1]).area > 1:
                    continue
                options.append((float(score[0]), -sum((sum(m) for m in moves)), ids, changed, dict(sides=[a['side'], b['side']], movement=moves, band_contrast=float(score[0]), ray_support=float(support[0]), normal=nn.tolist(), position=position)))
    used = set()
    current = list(ps)
    actions = []
    for (_, _, ids, changed, evidence) in sorted(options, key=lambda x: x[:2], reverse=True):
        edge_ids = list(zip(ids, evidence['sides']))
        if any((edge in used for edge in edge_ids)):
            continue
        changed = [current[i].union(q.difference(ps[i])) for (i, q) in zip(ids, changed)]
        if any((q.geom_type != 'Polygon' or not q.is_valid for q in changed)):
            continue
        if changed[0].intersection(changed[1]).area > 1:
            continue
        if any((q.intersection(p).area - ps[i].intersection(p).area > 0.01 * min(q.area, p.area) for (q, i) in zip(changed, ids) for (j, p) in enumerate(current) if j not in ids)):
            continue
        for (i, q) in zip(ids, changed):
            current[i] = q
        used.update(edge_ids)
        actions.append(dict(action='close_paired_gap_at_visible_continuous_frame', indexes=ids, **evidence))
    result = []
    for (i, o) in enumerate(objects):
        if current[i].equals(ps[i]):
            result.append(dict(o))
            continue
        q = current[i]
        result.append(dict(o, points=np.round(np.asarray(q.exterior.coords)[:-1], 3).tolist(), bbox=list(q.bounds), box=list(q.bounds), geometry_source='paired_visible_frame_gap', needs_recrop=True))
    return (result, actions)


# ============================================================================
# partial_sam_boundary
# ============================================================================
"""Repair overlapping photo cuts with mutually consistent SAM2 candidates.

Perspective can rotate a short photo cut beyond the global grid tolerance.
Only existing instances are refit; visible union, neighbor ownership, genuine
short units, and the original instance count are retained.
"""

def partial_sam_boundary__refine(image, objects, proposals, features=None):
    state = features or _scene.audit_refine__inspect(image, objects)
    normal = _frozen_localization_instance_resegment.normal_reference(image, objects, state)
    if normal is None:
        return ([dict(o) for o in objects], [])
    (hint, typical, reference) = normal
    (h, w) = image.shape[:2]
    old = [_scene.tiou__to_poly(o['points']) for o in objects]
    current = list(old)
    actions = []
    pool = []
    for c in proposals:
        f = c.get('features', {})
        if c['quality'] < 0.95 or f.get('foreground_fraction', 0) < 0.98 or f.get('solidity', 0) < 0.95 or (f.get('rectangularity', 0) < 0.8):
            continue
        q = _scene.tiou__to_poly(c['points'])
        dim = _frozen_localization_camera_recovery.scene_dimensions(q, hint) / reference
        if dim.min() < 0.1 or dim.min() > 0.85 or dim.max() < 0.75 or (dim.max() > 1.25):
            continue
        if min(q.bounds[0], q.bounds[1], w - q.bounds[2], h - q.bounds[3]) > 6.51:
            continue
        if not _scene.camera_cut__axes_supported(q, hint, dim, w, h, 6.51) or _scene.side_repair__side_error(q, hint, w, h) > 12:
            continue
        pool.append((c, q))
    for (i, p) in enumerate(old):
        d = _frozen_localization_camera_recovery.scene_dimensions(p, hint) / reference
        if d.min() < 0.15 or d.min() > 0.85 or d.max() > 1.3 or (d.max() < 0.75):
            continue
        if state['objects'][i]['foreground_fraction'] < 0.95 or min(p.bounds[0], p.bounds[1], w - p.bounds[2], h - p.bounds[3]) > 6.51:
            continue
        others = [q for (j, q) in enumerate(current) if j != i]
        before = sum((p.intersection(q).area for q in others))
        if before < 0.05 * p.area:
            continue
        options = []
        for (c, q) in pool:
            overlap = p.intersection(q).area / p.union(q).area
            if overlap < 0.65 or not 0.65 <= q.area / p.area <= 1.15:
                continue
            agreement = [cc for (cc, qq) in pool if cc['index'] != c['index'] and q.intersection(qq).area / q.union(qq).area >= 0.85]
            if not agreement:
                continue
            after = sum((q.intersection(r).area for r in others))
            if after > 0.35 * before or any((q.intersection(r).area > 0.04 * min(q.area, r.area) for r in others)):
                continue
            if _scene.glare_guard__protect_glare(image, objects[i]['points'], c['points'])[1]['rejected']:
                continue
            (loss, radius) = _scene.visible_loss__visible_loss(image, p, q, others)
            if loss > max(12, 0.005 * p.area) or radius > 1.5:
                continue
            options.append((-after, c['quality'], overlap, c, q, loss, radius, len(agreement)))
        if not options:
            continue
        (_, _, overlap, c, q, loss, radius, agreement) = max(options, key=lambda x: x[:3])
        current[i] = q
        actions.append(dict(action='repair_overlapping_perspective_photo_cut_from_consistent_sam2', index=i, candidate=c['index'], quality=c['quality'], agreeing_candidates=agreement, input_iou=overlap, before_overlap=before, after_overlap=sum((q.intersection(r).area for r in others)), unexplained_visible_pixels=loss, unexplained_max_radius=radius))
    result = []
    for (i, o) in enumerate(objects):
        if current[i].equals(old[i]):
            result.append(dict(o))
            continue
        points = np.round(np.asarray(current[i].exterior.coords)[:-1], 3).tolist()
        q = _scene.tiou__to_poly(points)
        result.append(dict(o, points=points, bbox=list(q.bounds), box=list(q.bounds), geometry_source='consistent_sam2_perspective_photo_cut', needs_recrop=True))
    return (result, actions)


# ============================================================================
# semantic_repair
# ============================================================================
"""Pure geometry correction from pixels and independent SAM3 evidence.

Experimental: evaluation and publication are separate. No class or reason is
used to select geometry. Colors request and corroborate a mask, never label it.
"""

def semantic_repair__pixels(image, poly):
    (h, w) = image.shape[:2]
    (a, b, c, d) = poly.bounds
    (a, b, c, d) = (max(0, int(a)), max(0, int(b)), min(w, int(c) + 1), min(h, int(d) + 1))
    if c <= a or d <= b:
        return (np.empty((0, 3)), 0.0)
    mask = np.zeros((d - b, c - a), np.uint8)
    parts = list(poly.geoms) if hasattr(poly, 'geoms') else [poly]
    for part in parts:
        if part.geom_type != 'Polygon':
            continue
        cv2.fillPoly(mask, [np.rint(np.asarray(part.exterior.coords) - [a, b]).astype('int32')], 1)
        for interior in part.interiors:
            cv2.fillPoly(mask, [np.rint(np.asarray(interior.coords) - [a, b]).astype('int32')], 0)
    crop = image[b:d, a:c]
    visible = (mask > 0) & (crop.max(2) > 8)
    return (crop[visible].astype(float), float(visible.sum() / max((mask > 0).sum(), 1)))

def semantic_repair__color_fraction(values):
    if not len(values):
        return 0.0
    (bb, gg, rr) = values.T
    return float(((rr > bb * 1.12) & (rr - bb > 12) | (gg > bb * 1.12) & (gg - bb > 12)).mean())

def semantic_repair__refine(image, objects, semantic=None):
    old = [_scene.tiou__to_poly(o['points']) for o in objects]
    median = float(np.median([p.area for p in old])) if old else 0.0
    current = list(old)
    result = [dict(o) for o in objects]
    removed = set()
    actions = []
    for (i, p) in enumerate(old):
        (_, fraction) = semantic_repair__pixels(image, p)
        if fraction < 0.03 and p.area >= 64:
            removed.add(i)
            actions.append(dict(action='remove_empty_image_region', index=i, foreground_fraction=fraction))
    if semantic:
        evidence = {}
        for row in semantic['records']:
            evidence.setdefault(row['index'], {})[row['prompt']] = row
        candidates = []
        for (j, row) in enumerate(semantic['candidates']):
            if row['prompt'] != 'solar panel' or row['quality'] < 0.8 or (not row['points']):
                continue
            q = _scene.tiou__to_poly(row['points'])
            if not q or not q.is_valid or q.area < 32:
                continue
            (values, fraction) = semantic_repair__pixels(image, q)
            if fraction < 0.95 or semantic_repair__color_fraction(values) > 0.03:
                continue
            candidates.append((j, row, q))
        choices = []
        for route in semantic['identity']['routes']:
            i = route['index']
            if i in removed or route['nonpanel_color_fraction'] < 0.08:
                continue
            p = old[i]
            for (j, row, q) in candidates:
                overlap = p.intersection(q).area / p.union(q).area
                if overlap < 0.55 or not 0.5 <= q.area / p.area <= 0.95 or p.intersection(q).area / q.area < 0.9:
                    continue
                difference = p.difference(q.buffer(1.0))
                if difference.is_empty or difference.area < 0.06 * p.area:
                    continue
                (discarded, _) = semantic_repair__pixels(image, difference)
                fraction = semantic_repair__color_fraction(discarded)
                if fraction < 0.4:
                    continue
                choices.append((overlap, row['quality'], i, j, row, q, fraction))
        used = set()
        for (overlap, quality, i, j, row, q, fraction) in sorted(choices, key=lambda r: r[:2], reverse=True):
            if i in used:
                continue
            p = current[i]
            if any((q.intersection(r).area - p.intersection(r).area > 0.01 * min(q.area, r.area) for (k, r) in enumerate(current) if k != i and k not in removed)):
                continue
            result[i] = dict(objects[i], points=row['points'], bbox=list(q.bounds), box=list(q.bounds), geometry_source='independent_sam3_background_trim', needs_recrop=True)
            current[i] = q
            used.add(i)
            actions.append(dict(action='trim_semantically_unsupported_color_strip', index=i, candidate=j, quality=quality, iou_to_input=overlap, discarded_color_fraction=fraction))
    return ([o for (i, o) in enumerate(result) if i not in removed], actions)


# ============================================================================
# peer_appearance
# ============================================================================
"""ImageNet features compare an isolated object with its own photo's panels.

The encoder is frozen. No competition labels, GT, image names or retraining are
used. Similarity is corroborating evidence, never a stand-alone deletion rule.
"""
peer_appearance__WEIGHTS = _common.ROOT / _common.configuration()['models']['peer_resnet18']['path']



# ============================================================================
# peer_consensus_seam
# ============================================================================
"""Resolve overlapping owners using at least three consistent physical peers.

Weak IR seams can disappear thermally. This fallback requires deterministic
RANSAC/Huber agreement of complete peer boards, unchanged visible union, and
plausible retained units. It partitions existing overlap and never adds a box.
"""

def peer_consensus_seam__refine(image, objects, proposals=(), features=None):
    state = features or _scene.audit_refine__inspect(image, objects)
    normal = _frozen_localization_instance_resegment.normal_reference(image, objects, state)
    if normal is None:
        return ([dict(o) for o in objects], [])
    (hint, typical, reference) = normal
    if hint['confidence'] < 0.97:
        return ([dict(o) for o in objects], [])
    (h, w) = image.shape[:2]
    angle = np.deg2rad(hint['angle'])
    axes = [np.array([np.cos(angle), np.sin(angle)]), np.array([-np.sin(angle), np.cos(angle)])]
    old = [_scene.tiou__to_poly(o['points']) for o in objects]
    current = list(old)
    actions = []
    edge_pool = []
    for (i, p) in enumerate(old):
        d = _frozen_localization_camera_recovery.scene_dimensions(p, hint) / reference
        if state['objects'][i]['foreground_fraction'] < 0.98 or np.any(d < 0.8) or np.any(d > 1.2):
            continue
        pts = np.asarray(p.exterior.coords)[:-1]
        for (a, b) in zip(pts, np.roll(pts, -1, axis=0)):
            v = b - a
            length = np.linalg.norm(v)
            for (axis, n) in enumerate(axes):
                if length >= 0.65 * reference[1 - axis] and abs(v @ n) / length < np.sin(np.deg2rad(3)):
                    edge_pool.append((i, axis, a, b, (a + b) / 2))
    for (i, p0) in enumerate(old):
        if state['objects'][i]['foreground_fraction'] < 0.95:
            continue
        for j in range(i):
            if state['objects'][j]['foreground_fraction'] < 0.95:
                continue
            (p, q) = (current[i], current[j])
            if not p.intersects(q):
                continue
            overlap = p.intersection(q).area / min(p.area, q.area)
            if not 0.02 <= overlap <= 0.7:
                continue
            delta = np.asarray(q.centroid.coords[0]) - np.asarray(p.centroid.coords[0])
            axis = int(np.argmax([abs(delta @ v) / reference[k] for (k, v) in enumerate(axes)]))
            n = axes[axis] * (1 if delta @ axes[axis] >= 0 else -1)
            t = axes[1 - axis]
            if abs(delta @ n) < 0.35 * reference[axis] or abs(delta @ t) > 0.2 * reference[1 - axis]:
                continue
            dims = [_frozen_localization_camera_recovery.scene_dimensions(r, hint) / reference for r in [p, q]]
            if any((d[1 - axis] < 0.8 or d[1 - axis] > 1.25 or d[axis] > 1.3 or (d[axis] < 0.15) for d in dims)):
                continue
            photo = [min(r.bounds[0], r.bounds[1], w - r.bounds[2], h - r.bounds[3]) <= 6.51 for r in [p, q]]
            if any((d[axis] < 0.8 and (not at) for (d, at) in zip(dims, photo))):
                continue
            pp = np.asarray(p.exterior.coords)[:-1]
            qq = np.asarray(q.exterior.coords)[:-1]
            pos0 = float(((pp @ n).max() + (qq @ n).min()) / 2)
            target_t = float(np.asarray(p.union(q).centroid.coords[0]) @ t)
            peers = [(k, a, b, mid) for (k, ax, a, b, mid) in edge_pool if k not in [i, j] and ax == axis and (abs(mid @ n - pos0) < 0.18 * reference[axis]) and (abs(mid @ t - target_t) < 4.2 * reference[1 - axis])]
            if len({k for (k, *_) in peers}) < 3:
                continue
            xy = np.array([[mid @ t, mid @ n] for (_, _, _, mid) in peers])
            options = []
            for ai in range(len(peers)):
                for bi in range(ai + 1, len(peers)):
                    dx = xy[bi, 0] - xy[ai, 0]
                    if abs(dx) < 0.75 * reference[1 - axis]:
                        continue
                    slope = (xy[bi, 1] - xy[ai, 1]) / dx
                    if abs(slope) > 0.12:
                        continue
                    intercept = xy[ai, 1] - slope * xy[ai, 0]
                    good = np.abs(xy[:, 1] - slope * xy[:, 0] - intercept) <= max(1.2, 0.02 * reference[axis])
                    ids = {peers[k][0] for k in np.flatnonzero(good)}
                    if len(ids) < 3 or np.ptp(xy[good, 0]) < 1.8 * reference[1 - axis]:
                        continue
                    if not xy[good, 0].min() - 0.8 * reference[1 - axis] <= target_t <= xy[good, 0].max() + 0.8 * reference[1 - axis]:
                        continue
                    endpoints = np.array([point for k in np.flatnonzero(good) for point in peers[k][1:3]], dtype='float32')
                    line = cv2.fitLine(endpoints, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
                    v = line[:2]
                    origin = line[2:]
                    if abs(v @ t) < 0.99:
                        continue
                    slope = float(v @ n / (v @ t))
                    intercept = float(origin @ n - slope * (origin @ t))
                    fn = n - slope * t
                    norm = np.linalg.norm(fn)
                    fn /= norm
                    position = intercept / norm
                    residual = np.abs(endpoints @ fn - position)
                    if np.quantile(residual, 0.9) > max(1.5, 0.025 * reference[axis]):
                        continue
                    a = _scene.shared_seam__half_plane(p, fn, position, True, 4 * max(w, h))
                    b = _scene.shared_seam__half_plane(q, fn, position, False, 4 * max(w, h))
                    if any((r.geom_type != 'Polygon' or not r.is_valid or r.area < 16 for r in [a, b])):
                        continue
                    if any((r.area < (0.25 if at else 0.75) * before.area for (r, before, at) in zip([a, b], [p, q], photo))):
                        continue
                    nd = [_frozen_localization_camera_recovery.scene_dimensions(r, hint) / reference for r in [a, b]]
                    if any((d[axis] < (0.1 if at else 0.85) or d[axis] > 1.2 for (d, at) in zip(nd, photo))):
                        continue
                    before = p.union(q)
                    after = a.union(b)
                    (loss, radius) = _scene.visible_loss__visible_loss(image, before, after, [r for (k, r) in enumerate(current) if k not in [i, j]])
                    if loss > max(12, 0.002 * before.area) or radius > 1.5:
                        continue
                    if after.intersection(before).area < 0.99 * before.area:
                        continue
                    options.append((len(ids), -float(np.quantile(residual, 0.9)), a, b, loss, radius))
            if not options:
                continue
            (count, residual, a, b, loss, radius) = max(options, key=lambda x: x[:2])
            (current[i], current[j]) = (a, b)
            actions.append(dict(action='partition_overlap_at_robust_physical_peer_line', indexes=[i, j], peer_panels=count, peer_residual_q90=-residual, input_overlap_fraction=overlap, retained_fractions=[a.area / p.area, b.area / q.area], unexplained_visible_pixels=loss, unexplained_max_radius=radius))
    result = []
    for (i, o) in enumerate(objects):
        if current[i].equals(old[i]):
            result.append(dict(o))
            continue
        points = np.round(np.asarray(current[i].exterior.coords)[:-1], 3).tolist()
        p = _scene.tiou__to_poly(points)
        result.append(dict(o, points=points, bbox=list(p.bounds), box=list(p.bounds), geometry_source='robust_physical_peer_overlap_partition', needs_recrop=True))
    return (result, actions)


# ============================================================================
# peer_frame_completion
# ============================================================================
"""Complete substantially inset sides from robust peer lines and visible frames.

Only outward completion is permitted. Three physical peers, image band support,
foreground in the recovered strip, and no new overlap are all required. True
black gaps are preserved. No image keys or annotation coordinates are used.
"""

def peer_frame_completion__refine(image, objects, proposals=(), features=None):
    state = features or _scene.audit_refine__inspect(image, objects)
    normal = _frozen_localization_instance_resegment.normal_reference(image, objects, state)
    if normal is None:
        return ([dict(o) for o in objects], [])
    (hint, typical, reference) = normal
    (h, w) = image.shape[:2]
    old = [_scene.tiou__to_poly(o['points']) for o in objects]
    current = list(old)
    angle = np.deg2rad(hint['angle'])
    axes = [np.array([np.cos(angle), np.sin(angle)]), np.array([-np.sin(angle), np.cos(angle)])]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype('float32')
    edge_pool = []
    for (i, p) in enumerate(old):
        ratios = _frozen_localization_camera_recovery.scene_dimensions(p, hint) / reference
        if state['objects'][i]['foreground_fraction'] < 0.98 or np.any(ratios > 1.25) or ratios.max() < 0.8:
            continue
        pp = np.asarray(p.exterior.coords)[:-1]
        for (a, b) in zip(pp, np.roll(pp, -1, axis=0)):
            v = b - a
            length = np.linalg.norm(v)
            for (axis, n) in enumerate(axes):
                if length >= 0.6 * reference[1 - axis] and abs(v @ n) / length < np.sin(np.deg2rad(5)):
                    edge_pool.append((i, axis, a, b, (a + b) / 2))
    actions = []
    for (i, p) in enumerate(old):
        if state['objects'][i]['foreground_fraction'] < 0.98:
            continue
        pp = np.asarray(current[i].exterior.coords)[:-1]
        for side in range(len(pp)):
            (a, b) = (pp[side], pp[(side + 1) % len(pp)])
            v = b - a
            length = np.linalg.norm(v)
            if length < 0.6 * min(reference):
                continue
            axis = int(np.argmin([abs(v @ n) / length for n in axes]))
            n = axes[axis].copy()
            t = axes[1 - axis]
            if abs(v @ n) / length > np.sin(np.deg2rad(15)) or length < 0.6 * reference[1 - axis]:
                continue
            center = np.asarray(current[i].centroid.coords[0])
            mid = (a + b) / 2
            if n @ (mid - center) < 0:
                n = -n
            width = reference[axis]
            height = reference[1 - axis]
            if _frozen_localization_camera_recovery.scene_dimensions(current[i], hint)[axis] >= 0.95 * width:
                continue
            peers = [(j, aa, bb, mm) for (j, ax, aa, bb, mm) in edge_pool if j != i and ax == axis and (abs((mm - mid) @ n) < 0.28 * width) and (abs((mm - mid) @ t) < 4.2 * height)]
            if len({x[0] for x in peers}) < 3:
                continue
            xy = np.array([[mm @ t, mm @ n] for (_, _, _, mm) in peers])
            options = []
            for ai in range(len(peers)):
                for bi in range(ai + 1, len(peers)):
                    dx = xy[bi, 0] - xy[ai, 0]
                    if abs(dx) < 0.6 * height:
                        continue
                    slope = (xy[bi, 1] - xy[ai, 1]) / dx
                    if abs(slope) > 0.12:
                        continue
                    intercept = xy[ai, 1] - slope * xy[ai, 0]
                    inliers = np.abs(xy[:, 1] - slope * xy[:, 0] - intercept) <= max(2.0, 0.025 * width)
                    ids = {peers[k][0] for k in np.where(inliers)[0]}
                    if len(ids) < 3 or np.ptp(xy[inliers, 0]) < 0.9 * height:
                        continue
                    endpoints = np.array([x for k in np.where(inliers)[0] for x in peers[k][1:3]])
                    line = cv2.fitLine(endpoints.astype('float32'), cv2.DIST_HUBER, 0, 0.01, 0.01).reshape(-1)
                    direction = line[:2]
                    point = line[2:]
                    if abs(direction @ t) < 0.98:
                        continue
                    slope = float(direction @ n / (direction @ t))
                    intercept = float(point @ n - slope * (point @ t))
                    movement = np.array([intercept + slope * (x @ t) - x @ n for x in [a, b]])
                    if movement.min() < -0.5 or movement.mean() < max(4.0, 0.04 * width) or movement.max() > 0.25 * width:
                        continue
                    if np.ptp(movement) > max(3.0, 0.03 * width):
                        continue
                    line_normal = n - slope * t
                    line_normal /= np.linalg.norm(line_normal)
                    position = intercept / np.linalg.norm(n - slope * t)
                    (scores, support) = _scene.camera_image_split__band_profile(gray, current[i], line_normal, np.array([position]), 6)
                    if scores[0] < 0.035 or support[0] < 0.6:
                        continue
                    points = pp.copy()
                    points[side] = a + movement[0] * n
                    points[(side + 1) % len(pp)] = b + movement[1] * n
                    q = Polygon(points).intersection(box(0, 0, w, h))
                    if q.geom_type != 'Polygon' or not q.is_valid or q.intersection(current[i]).area < 0.999 * current[i].area:
                        continue
                    if not 0.94 <= _frozen_localization_camera_recovery.scene_dimensions(q, hint)[axis] / width <= 1.06:
                        continue
                    if any((q.intersection(r).area - current[i].intersection(r).area > 0.025 * min(q.area, r.area) for (j, r) in enumerate(current) if j != i)):
                        continue
                    strip = q.difference(current[i])
                    (aa, bb, cc, dd) = strip.bounds
                    (aa, bb) = (max(0, int(aa) - 1), max(0, int(bb) - 1))
                    (cc, dd) = (min(w, int(cc) + 2), min(h, int(dd) + 2))
                    mask = np.zeros((dd - bb, cc - aa), np.uint8)
                    parts = [strip] if strip.geom_type == 'Polygon' else list(strip.geoms)
                    for part in parts:
                        if part.geom_type == 'Polygon':
                            cv2.fillPoly(mask, [np.rint(np.asarray(part.exterior.coords) - [aa, bb]).astype('int32')], 1)
                    coverage = float(((mask > 0) & (image[bb:dd, aa:cc].max(2) > 8)).sum() / max((mask > 0).sum(), 1))
                    if coverage < 0.97:
                        continue
                    options.append((len(ids), float(scores[0]), -float(movement.mean()), q, dict(movement=movement.tolist(), peers=len(ids), band_contrast=float(scores[0]), ray_support=float(support[0]), strip_foreground=coverage)))
            if not options:
                continue
            (_, _, _, q, evidence) = max(options, key=lambda x: x[:3])
            current[i] = q
            pp = np.asarray(q.exterior.coords)[:-1]
            actions.append(dict(action='complete_inset_side_at_peer_supported_visible_frame', index=i, side=side, **evidence))
            break
    result = []
    for (i, o) in enumerate(objects):
        if current[i].equals(old[i]):
            result.append(dict(o))
            continue
        points = np.round(np.asarray(current[i].exterior.coords)[:-1], 3).tolist()
        q = _scene.tiou__to_poly(points)
        result.append(dict(o, points=points, bbox=list(q.bounds), box=list(q.bounds), geometry_source='robust_peer_visible_frame_completion', needs_recrop=True))
    return (result, actions)


# ============================================================================
# final_frame_completion
# ============================================================================
"""Complete substantially inset sides from robust peer lines and visible frames.

Only outward completion is permitted. Three physical peers, image band support,
foreground in the recovered strip, and no new overlap are all required. True
black gaps are preserved. No image keys or annotation coordinates are used.
"""

def final_frame_completion__refine(image, objects, proposals=(), features=None):
    state = features or _scene.audit_refine__inspect(image, objects)
    normal = _frozen_localization_instance_resegment.normal_reference(image, objects, state)
    if normal is None:
        return ([dict(o) for o in objects], [])
    (hint, typical, reference) = normal
    (h, w) = image.shape[:2]
    old = [_scene.tiou__to_poly(o['points']) for o in objects]
    current = list(old)
    angle = np.deg2rad(hint['angle'])
    axes = [np.array([np.cos(angle), np.sin(angle)]), np.array([-np.sin(angle), np.cos(angle)])]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype('float32')
    edge_pool = []
    for (i, p) in enumerate(old):
        ratios = _frozen_localization_camera_recovery.scene_dimensions(p, hint) / reference
        photo = min(p.bounds[0], p.bounds[1], w - p.bounds[2], h - p.bounds[3]) <= 6.51
        if state['objects'][i]['foreground_fraction'] < 0.98 or np.any(ratios > 1.25) or ratios.max() < (0.6 if photo else 0.8):
            continue
        pp = np.asarray(p.exterior.coords)[:-1]
        for (a, b) in zip(pp, np.roll(pp, -1, axis=0)):
            v = b - a
            length = np.linalg.norm(v)
            for (axis, n) in enumerate(axes):
                if length >= 0.6 * reference[1 - axis] and abs(v @ n) / length < np.sin(np.deg2rad(5)):
                    edge_pool.append((i, axis, a, b, (a + b) / 2))
    actions = []
    for (i, p) in enumerate(old):
        if state['objects'][i]['foreground_fraction'] < 0.98:
            continue
        pp = np.asarray(current[i].exterior.coords)[:-1]
        for side in range(len(pp)):
            (a, b) = (pp[side], pp[(side + 1) % len(pp)])
            v = b - a
            length = np.linalg.norm(v)
            if length < 0.6 * min(reference):
                continue
            axis = int(np.argmin([abs(v @ n) / length for n in axes]))
            n = axes[axis].copy()
            t = axes[1 - axis]
            if abs(v @ n) / length > np.sin(np.deg2rad(15)) or length < 0.6 * reference[1 - axis]:
                continue
            center = np.asarray(current[i].centroid.coords[0])
            mid = (a + b) / 2
            if n @ (mid - center) < 0:
                n = -n
            width = reference[axis]
            height = reference[1 - axis]
            if _frozen_localization_camera_recovery.scene_dimensions(current[i], hint)[axis] >= 0.95 * width:
                continue
            peers = [(j, aa, bb, mm) for (j, ax, aa, bb, mm) in edge_pool if j != i and ax == axis and (abs((mm - mid) @ n) < 0.28 * width) and (abs((mm - mid) @ t) < 4.2 * height)]
            if len({x[0] for x in peers}) < 3:
                continue
            xy = np.array([[mm @ t, mm @ n] for (_, _, _, mm) in peers])
            options = []
            for ai in range(len(peers)):
                for bi in range(ai + 1, len(peers)):
                    dx = xy[bi, 0] - xy[ai, 0]
                    if abs(dx) < 0.6 * height:
                        continue
                    slope = (xy[bi, 1] - xy[ai, 1]) / dx
                    if abs(slope) > 0.12:
                        continue
                    intercept = xy[ai, 1] - slope * xy[ai, 0]
                    inliers = np.abs(xy[:, 1] - slope * xy[:, 0] - intercept) <= max(2.0, 0.025 * width)
                    ids = {peers[k][0] for k in np.where(inliers)[0]}
                    if len(ids) < 3 or np.ptp(xy[inliers, 0]) < 0.9 * height:
                        continue
                    endpoints = np.array([x for k in np.where(inliers)[0] for x in peers[k][1:3]])
                    line = cv2.fitLine(endpoints.astype('float32'), cv2.DIST_HUBER, 0, 0.01, 0.01).reshape(-1)
                    direction = line[:2]
                    point = line[2:]
                    if abs(direction @ t) < 0.98:
                        continue
                    slope = float(direction @ n / (direction @ t))
                    intercept = float(point @ n - slope * (point @ t))
                    movement = np.array([intercept + slope * (x @ t) - x @ n for x in [a, b]])
                    if movement.min() < -0.5 or movement.mean() < max(4.0, 0.04 * width) or movement.max() > 0.25 * width:
                        continue
                    if np.ptp(movement) > max(6.0, 0.1 * width):
                        continue
                    line_normal = n - slope * t
                    line_normal /= np.linalg.norm(line_normal)
                    position = intercept / np.linalg.norm(n - slope * t)
                    (scores, support) = _scene.camera_image_split__band_profile(gray, current[i], line_normal, np.array([position]), 6)
                    if scores[0] < 0.035 or support[0] < 0.6:
                        continue
                    points = pp.copy()
                    points[side] = a + movement[0] * n
                    points[(side + 1) % len(pp)] = b + movement[1] * n
                    q = Polygon(points).intersection(box(0, 0, w, h))
                    if q.geom_type != 'Polygon' or not q.is_valid or q.intersection(current[i]).area < 0.999 * current[i].area:
                        continue
                    if not 0.94 <= _frozen_localization_camera_recovery.scene_dimensions(q, hint)[axis] / width <= 1.06:
                        continue
                    if any((q.intersection(r).area - current[i].intersection(r).area > 0.025 * min(q.area, r.area) for (j, r) in enumerate(current) if j != i)):
                        continue
                    strip = q.difference(current[i])
                    if strip.is_empty or strip.area < 1:
                        continue
                    (aa, bb, cc, dd) = strip.bounds
                    (aa, bb) = (max(0, int(aa) - 1), max(0, int(bb) - 1))
                    (cc, dd) = (min(w, int(cc) + 2), min(h, int(dd) + 2))
                    mask = np.zeros((dd - bb, cc - aa), np.uint8)
                    parts = [strip] if strip.geom_type == 'Polygon' else list(strip.geoms)
                    for part in parts:
                        if part.geom_type == 'Polygon':
                            cv2.fillPoly(mask, [np.rint(np.asarray(part.exterior.coords) - [aa, bb]).astype('int32')], 1)
                    coverage = float(((mask > 0) & (image[bb:dd, aa:cc].max(2) > 8)).sum() / max((mask > 0).sum(), 1))
                    if coverage < 0.97:
                        continue
                    options.append((len(ids), float(scores[0]), -float(movement.mean()), q, dict(movement=movement.tolist(), peers=len(ids), band_contrast=float(scores[0]), ray_support=float(support[0]), strip_foreground=coverage)))
            if not options:
                continue
            (_, _, _, q, evidence) = max(options, key=lambda x: x[:3])
            current[i] = q
            pp = np.asarray(q.exterior.coords)[:-1]
            actions.append(dict(action='complete_inset_side_at_peer_supported_visible_frame', index=i, side=side, **evidence))
            break
    result = []
    for (i, o) in enumerate(objects):
        if current[i].equals(old[i]):
            result.append(dict(o))
            continue
        points = np.round(np.asarray(current[i].exterior.coords)[:-1], 3).tolist()
        q = _scene.tiou__to_poly(points)
        result.append(dict(o, points=points, bbox=list(q.bounds), box=list(q.bounds), geometry_source='robust_peer_visible_frame_completion', needs_recrop=True))
    return (result, actions)


# ============================================================================
# photo_partition
# ============================================================================
"""Partition crossing photo-edge inventories at visible complete module frames.

Every new interior piece must match neighboring full-unit dimensions. Short
pieces need the actual photo border, so cell wires cannot divide a whole panel.
"""

def photo_partition__refine(image, objects, proposals=(), features=None):
    state = features or _scene.audit_refine__inspect(image, objects)
    normal = _frozen_localization_instance_resegment.normal_reference(image, objects, state)
    if normal is None:
        return ([dict(o) for o in objects], [])
    (hint, typical, reference) = normal
    (h, w) = image.shape[:2]
    ps = [_scene.tiou__to_poly(o['points']) for o in objects]
    dims = [_frozen_localization_camera_recovery.scene_dimensions(p, hint) / reference for p in ps]
    reliable = [i for (i, p) in enumerate(ps) if state['objects'][i]['foreground_fraction'] >= 0.98 and min(p.bounds[0], p.bounds[1], w - p.bounds[2], h - p.bounds[3]) > 6.51 and np.all((dims[i] >= 0.8) & (dims[i] <= 1.18))]
    if len(reliable) < 4:
        return ([dict(o) for o in objects], [])
    links = {i: set() for i in range(len(ps))}
    for (i, p) in enumerate(ps):
        for j in range(i + 1, len(ps)):
            if p.intersection(ps[j]).area > 0.03 * min(p.area, ps[j].area):
                links[i].add(j)
                links[j].add(i)
    clusters = []
    seen = set()
    for i in links:
        if i in seen:
            continue
        todo = [i]
        ids = set()
        while todo:
            k = todo.pop()
            if k in ids:
                continue
            ids.add(k)
            todo.extend(links[k] - ids)
        seen.update(ids)
        if not 2 <= len(ids) <= 6:
            continue
        if not any((min(ps[k].bounds[0], ps[k].bounds[1], w - ps[k].bounds[2], h - ps[k].bounds[3]) <= 6.51 and (dims[k].max() > 1.2 or (len(ids) > 1 and dims[k].min() < 0.8)) for k in ids)):
            continue
        clusters.append(sorted(ids))
    angle = np.deg2rad(hint['angle'])
    axes = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype('float32')
    removed = set()
    replacements = {}
    actions = []
    for ids in clusters:
        if any((state['objects'][i]['foreground_fraction'] < 0.98 for i in ids)):
            continue
        before = unary_union([ps[i] for i in ids])
        hull = before.convex_hull
        if before.area < 0.94 * hull.area:
            continue
        coordinates = np.asarray(hull.exterior.coords) @ axes.T
        (lo, hi) = (coordinates.min(0), coordinates.max(0))
        rectangle = Polygon(np.array([[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]]) @ axes).intersection(box(0, 0, w, h))
        if rectangle.geom_type == 'Polygon' and rectangle.area <= 1.025 * hull.area:
            (aa, bb, cc, dd) = rectangle.bounds
            (aa, bb) = (max(0, int(aa) - 1), max(0, int(bb) - 1))
            (cc, dd) = (min(w, int(cc) + 2), min(h, int(dd) + 2))
            mm = np.zeros((dd - bb, cc - aa), np.uint8)
            cv2.fillPoly(mm, [np.rint(np.asarray(rectangle.exterior.coords) - [aa, bb]).astype('int32')], 1)
            if ((image[bb:dd, aa:cc].max(2) > 8) & (mm > 0)).sum() >= 0.995 * mm.sum() and (not any((rectangle.intersection(p).area - hull.intersection(p).area > 0.01 * min(rectangle.area, p.area) for (j, p) in enumerate(ps) if j not in ids))):
                hull = rectangle
        ratio = _frozen_localization_camera_recovery.scene_dimensions(hull, hint) / reference
        if ratio.max() < 1.2 or ratio.max() > 3.25:
            continue
        (a, b, c, d) = hull.bounds
        (a, b) = (max(0, int(a) - 1), max(0, int(b) - 1))
        (c, d) = (min(w, int(c) + 2), min(h, int(d) + 2))
        mask = np.zeros((d - b, c - a), np.uint8)
        cv2.fillPoly(mask, [np.rint(np.asarray(hull.exterior.coords) - [a, b]).astype('int32')], 1)
        if ((image[b:d, a:c].max(2) > 8) & (mask > 0)).sum() < 0.995 * mask.sum():
            continue
        options = []
        for (ax, n) in enumerate(axes):
            extent = np.asarray(hull.exterior.coords) @ n
            if ratio[ax] <= 1.18:
                options.append([[]])
                continue
            pos = np.arange(np.ceil(extent.min() + 0.12 * reference[ax]), np.floor(extent.max() - 0.12 * reference[ax]) + 1)
            (scores, support) = _scene.camera_image_split__band_profile(gray, hull, n, pos)
            peaks = []
            for k in np.argsort(scores)[::-1]:
                if scores[k] < 0.12:
                    break
                if support[k] < 0.85 or any((abs(pos[k] - p['position']) < 0.12 * reference[ax] for p in peaks)):
                    continue
                tangent = np.array([-n[1], n[0]])
                ee = np.asarray(hull.exterior.coords) @ tangent
                tt = np.linspace(ee.min() + 0.12 * np.ptp(ee), ee.max() - 0.12 * np.ptp(ee), 40)
                xy = pos[k] * n + tt[:, None] * tangent
                visible = True
                for shift in [-7, 7]:
                    zz = xy + shift * n
                    values = cv2.remap(gray, zz[:, 0].astype('float32'), zz[:, 1].astype('float32'), cv2.INTER_LINEAR)
                    if (values > 8).mean() < 0.95:
                        visible = False
                if not visible:
                    continue
                peaks.append(dict(position=float(pos[k]), band_contrast=float(scores[k]), ray_support=float(support[k])))
                if len(peaks) >= 8:
                    break
            choices = []
            for peak in peaks:
                cut = peak['position']
                lengths = np.array([cut - extent.min(), extent.max() - cut]) / reference[ax]
                if lengths.max() <= 1.18:
                    choices.append([peak])
            if ratio[ax] > 2.18:
                from itertools import combinations
                for pair in combinations(sorted(peaks, key=lambda z: z['position']), 2):
                    lengths = np.diff([extent.min(), pair[0]['position'], pair[1]['position'], extent.max()]) / reference[ax]
                    if lengths.max() <= 1.18 and lengths[1] >= 0.8:
                        choices.append(list(pair))
            options.append(choices)
        if any((not z for z in options)):
            continue
        possibilities = []
        for cuts in product(*options):
            parts = [hull]
            for (ax, rows) in enumerate(cuts):
                for row in rows:
                    nxt = []
                    for p in parts:
                        values = np.asarray(p.exterior.coords) @ axes[ax]
                        if values.min() < row['position'] < values.max():
                            nxt.extend((_scene.shared_seam__half_plane(p, axes[ax], row['position'], less, 4 * max(w, h)) for less in [True, False]))
                        else:
                            nxt.append(p)
                    parts = nxt
            if not 2 <= len(parts) <= 6:
                continue
            if any((p.geom_type != 'Polygon' or p.area < 16 for p in parts)):
                continue
            if any((np.any(_frozen_localization_camera_recovery.scene_dimensions(p, hint) / reference > 1.18) or not _scene.camera_cut__axes_supported(p, hint, _frozen_localization_camera_recovery.scene_dimensions(p, hint) / reference, w, h, 6.51) for p in parts)):
                continue
            if any((not all((v >= 0.8 or min(p.bounds[0], p.bounds[1], w - p.bounds[2], h - p.bounds[3]) <= 6.51 for v in _frozen_localization_camera_recovery.scene_dimensions(p, hint) / reference)) for p in parts)):
                continue
            others = [p for (i, p) in enumerate(ps) if i not in ids]
            if any((q.intersection(p).area - before.intersection(p).area > 0.01 * min(q.area, p.area) for q in parts for p in others)):
                continue
            if any((dims[i].min() < 0.15 and _scene.camera_cut__axes_supported(ps[i], hint, dims[i], w, h, 6.51) and (not any((q.intersection(ps[i]).area / q.union(ps[i]).area >= 0.6 for q in parts))) for i in ids)):
                continue
            strengths = [row['band_contrast'] for rows in cuts for row in rows]
            possibilities.append((min(strengths), sum(strengths), parts, cuts))
        if not possibilities:
            continue
        (_, _, parts, cuts) = max(possibilities, key=lambda z: z[:2])
        removed.update(ids)
        replacements[ids[0]] = [dict(points=np.round(np.asarray(q.exterior.coords)[:-1], 3).tolist(), bbox=list(q.bounds), box=list(q.bounds), geometry_source='photo_clipped_complete_frame_partition', needs_recrop=True, needs_classification=True, classification_status='unclassified', new_instance=True) for q in parts]
        actions.append(dict(action='partition_photo_cluster_at_complete_physical_frames', indexes=ids, before=len(ids), after=len(parts), cuts=cuts, dimensions=[(_frozen_localization_camera_recovery.scene_dimensions(q, hint) / reference).tolist() for q in parts], foreground_union_preserved=True))
    result = []
    for (i, o) in enumerate(objects):
        if i in replacements:
            result.extend(replacements[i])
        elif i not in removed:
            result.append(dict(o))
    return (result, actions)


# ============================================================================
# physical_corner
# ============================================================================
"""Restore small beveled corners using four existing long physical sides.

This uses no labels or image names. A photo cut remains the image half-plane;
only near-rectangular contours with all four long sides qualify. New pixels
must be visible foreground and cannot belong to an existing neighbor.
"""

def physical_corner__refine(image, objects, proposals=(), features=None):
    state = features or _scene.audit_refine__inspect(image, objects)
    normal = _frozen_localization_instance_resegment.normal_reference(image, objects, state)
    if normal is None:
        return ([dict(o) for o in objects], [])
    (hint, typical, reference) = normal
    (h, w) = image.shape[:2]
    angle = np.deg2rad(hint['angle'])
    axes = [np.array([np.cos(angle), np.sin(angle)]), np.array([-np.sin(angle), np.cos(angle)])]
    old = [_scene.tiou__to_poly(o['points']) for o in objects]
    current = list(old)
    actions = []
    for (i, p) in enumerate(old):
        if state['objects'][i]['foreground_fraction'] < 0.98 or p.area < 64 or p.area < 0.97 * p.convex_hull.area:
            continue
        pts = np.asarray(p.exterior.coords)[:-1]
        center = np.asarray(p.centroid.coords[0])
        if len(pts) <= 4:
            continue
        dims = np.array([np.ptp(pts @ v) for v in axes])
        segments = {}
        for (a, b) in zip(pts, np.roll(pts, -1, axis=0)):
            v = b - a
            length = np.linalg.norm(v)
            if length < 1:
                continue
            axis = int(np.argmin([abs(v @ n) / length for n in axes]))
            if length < 0.15 * dims[1 - axis] or abs(v @ axes[axis]) / length > np.sin(np.deg2rad(10)):
                continue
            n = np.array([-v[1], v[0]]) / length
            if n @ ((a + b) / 2 - center) < 0:
                n = -n
            key = (axis, int(n @ axes[axis] > 0))
            segments.setdefault(key, []).append((length, a, b, n))
        if len(segments) != 4:
            continue
        sides = {}
        for (key, edges) in segments.items():
            (axis, sign) = key
            if sum((edge[0] for edge in edges)) < 0.5 * dims[1 - axis]:
                continue
            endpoints = np.array([point for edge in edges for point in edge[1:3]], dtype='float32')
            line = cv2.fitLine(endpoints, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
            n = np.array([-line[1], line[0]], dtype=float)
            origin = line[2:]
            if n @ axes[axis] * (1 if sign else -1) < 0:
                n = -n
            position = float(origin @ n)
            if np.quantile(np.abs(endpoints @ n - position), 0.9) > max(1.5, 0.02 * min(dims)):
                continue
            sides[key] = (sum((edge[0] for edge in edges)), n, position)
        if len(sides) != 4:
            continue
        q = box(0, 0, w, h)
        for (_, n, pos) in sides.values():
            q = _scene.shared_seam__half_plane(q, n, pos, True, 4 * max(w, h))
        if q.geom_type != 'Polygon' or not q.is_valid or (not 1.0005 <= q.area / p.area <= 1.06):
            continue
        if q.intersection(p).area < 0.98 * p.area:
            continue
        if any((q.intersection(r).area - p.intersection(r).area > max(4, 0.003 * min(q.area, r.area)) for (j, r) in enumerate(current) if j != i)):
            continue
        gained = q.difference(p)
        (aa, bb, cc, dd) = gained.bounds
        (aa, bb) = (max(0, int(aa) - 1), max(0, int(bb) - 1))
        (cc, dd) = (min(w, int(cc) + 2), min(h, int(dd) + 2))
        if cc <= aa or dd <= bb:
            continue
        mask = np.zeros((dd - bb, cc - aa), np.uint8)
        parts = [gained] if gained.geom_type == 'Polygon' else list(gained.geoms)
        for part in parts:
            if part.geom_type == 'Polygon' and (not part.is_empty):
                cv2.fillPoly(mask, [np.rint(np.asarray(part.exterior.coords) - [aa, bb]).astype('int32')], 1)
        count = int(mask.sum())
        if count < 4:
            continue
        foreground = float(((mask > 0) & (image[bb:dd, aa:cc].max(2) > 8)).sum() / count)
        black = ((mask > 0) & (image[bb:dd, aa:cc].max(2) <= 8)).astype('uint8')
        black_radius = float(cv2.distanceTransform(black, cv2.DIST_L2, 5).max())
        if foreground < 0.97 or black_radius > 1.5:
            continue
        radius = float(cv2.distanceTransform(mask, cv2.DIST_L2, 5).max())
        if radius > max(12, 0.08 * min(dims)):
            continue
        (loss, loss_radius) = _scene.visible_loss__visible_loss(image, p, q, [r for (j, r) in enumerate(current) if j != i])
        if loss > max(8, 0.02 * p.area) or loss_radius > 1.5:
            continue
        current[i] = q
        actions.append(dict(action='restore_corner_from_four_long_physical_sides', index=i, area_ratio=q.area / p.area, gained_foreground=foreground, gained_pixels=count, gained_max_radius=radius, gained_black_max_radius=black_radius, unexplained_visible_pixels=loss, unexplained_max_radius=loss_radius))
    result = []
    for (i, o) in enumerate(objects):
        if current[i].equals(old[i]):
            result.append(dict(o))
            continue
        points = np.round(np.asarray(current[i].exterior.coords)[:-1], 3).tolist()
        q = _scene.tiou__to_poly(points)
        result.append(dict(o, points=points, bbox=list(q.bounds), box=list(q.bounds), geometry_source='four_long_sides_physical_corner', needs_recrop=True))
    return (result, actions)


# ============================================================================
# supported_split
# ============================================================================
"""Split a coarse module column only at peer-supported visible physical seams.

Local line agreement, normal module dimensions and an actual image transition
are all required. This is not a whole-array reconstruction or a size-only split.
"""

def supported_split__transition(image, p, normal, position):
    tangent = np.array([-normal[1], normal[0]])
    points = np.asarray(p.exterior.coords)
    (lo, hi) = (np.min(points @ tangent), np.max(points @ tangent))
    xy = position * normal + np.linspace(lo + 0.15 * (hi - lo), hi - 0.15 * (hi - lo), 32)[:, None] * tangent
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype('float32')

    def sample(offset):
        pp = xy + offset * normal
        return cv2.remap(gray, pp[:, 0].astype('float32')[None], pp[:, 1].astype('float32')[None], cv2.INTER_LINEAR)[0]
    (left, right, center) = (sample(-2), sample(2), sample(0))
    step = float(np.mean(abs(left - right)) / 255.0)
    dark = float(np.mean(np.maximum((left + right) / 2 - center, 0)) / 255.0)
    return max(step, dark)

def supported_split__refine(image, objects, proposals, features):
    (h, w) = image.shape[:2]
    hint = features['scene_grid']
    if not hint or hint['confidence'] < 0.8:
        return (objects, [])
    old = [_scene.tiou__to_poly(o['points']) for o in objects]
    angle = np.deg2rad(hint['angle'])
    axes = [np.array([np.cos(angle), np.sin(angle)]), np.array([-np.sin(angle), np.cos(angle)])]
    dims = [_frozen_localization_camera_recovery.scene_dimensions(p, hint) for p in old]
    complete = [i for (i, p) in enumerate(old) if features['objects'][i]['foreground_fraction'] >= 0.98 and min(p.bounds[0], p.bounds[1], w - p.bounds[2], h - p.bounds[3]) > 2]
    if len(complete) < 4:
        return (objects, [])
    reference = np.median([dims[i] for i in complete], axis=0)
    anchors = [i for (i, p) in enumerate(old) if features['objects'][i]['foreground_fraction'] >= 0.98 and np.all(dims[i] / reference <= 1.3) and _scene.camera_cut__axes_supported(p, hint, dims[i] / reference, w, h)]
    if sum((np.all(dims[i] / reference >= 0.75) for i in anchors)) < 4:
        return (objects, [])
    replacements = {}
    actions = []
    for (i, p) in enumerate(old):
        ratios = dims[i] / reference
        if features['objects'][i]['foreground_fraction'] < 0.95:
            continue
        for axis in [0, 1]:
            other = 1 - axis
            if not 1.65 <= ratios[axis] <= 3.2 or not 0.15 <= ratios[other] <= 1.3:
                continue
            (normal, tangent) = (axes[axis], axes[other])
            center = np.asarray(p.centroid.coords[0])
            edges = []
            for j in anchors:
                if j == i or abs((np.asarray(old[j].centroid.coords[0]) - center) @ tangent) > 2.5 * reference[other]:
                    continue
                points = np.asarray(old[j].exterior.coords)[:-1]
                for (a, b) in zip(points, np.roll(points, -1, axis=0)):
                    v = b - a
                    length = np.linalg.norm(v)
                    if length < 0.6 * reference[other] or abs(v @ normal) / length > np.sin(np.deg2rad(4)):
                        continue
                    midpoint = (a + b) / 2
                    relative = (midpoint - center) @ normal
                    if abs(relative) > 0.45 * dims[i][axis]:
                        continue
                    edges.append(dict(index=j, position=float(midpoint @ normal), tangent=float(midpoint @ tangent), points=[a, b]))
            groups = []
            for row in sorted(edges, key=lambda r: r['position']):
                if groups and abs(row['position'] - np.mean([r['position'] for r in groups[-1]])) <= 0.1 * reference[axis]:
                    groups[-1].append(row)
                else:
                    groups.append([row])
            cuts = []
            for group in groups:
                if len({r['index'] for r in group}) < 2 or np.ptp([r['tangent'] for r in group]) < 0.6 * reference[other]:
                    continue
                points = np.vstack([r['points'] for r in group])
                x = points @ tangent
                y = points @ normal
                (slope, intercept) = np.polyfit(x, y, 1)
                if abs(slope) > np.tan(np.deg2rad(5)) or np.max(abs(y - (slope * x + intercept))) > max(3.0, 0.035 * reference[axis]):
                    continue
                n = normal - slope * tangent
                scale = np.linalg.norm(n)
                n /= scale
                position = intercept / scale
                if not min(np.asarray(p.exterior.coords) @ n) < position < max(np.asarray(p.exterior.coords) @ n):
                    continue
                evidence = supported_split__transition(image, p, n, position)
                if evidence < 0.02:
                    continue
                cuts.append((n, float(position), float(evidence), sorted({r['index'] for r in group})))
            if not 1 <= len(cuts) <= 2:
                continue
            pieces = [p]
            for (n, position, _, _) in cuts:
                parts = []
                for part in pieces:
                    a = _scene.shared_seam__half_plane(part, n, position, True, 4 * max(h, w))
                    b = _scene.shared_seam__half_plane(part, n, position, False, 4 * max(h, w))
                    parts.extend([q for q in [a, b] if q.geom_type == 'Polygon' and q.area > 4])
                pieces = parts
            if len(pieces) != len(cuts) + 1:
                continue
            if any((not q.is_valid or np.any(_frozen_localization_camera_recovery.scene_dimensions(q, hint) / reference > 1.3) or (not _scene.camera_cut__axes_supported(q, hint, _frozen_localization_camera_recovery.scene_dimensions(q, hint) / reference, w, h)) or (min(q.bounds[0], q.bounds[1], w - q.bounds[2], h - q.bounds[3]) > 2 and np.any(_frozen_localization_camera_recovery.scene_dimensions(q, hint) / reference < 0.65)) for q in pieces)):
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
            actions.append(dict(action='split_at_peer_supported_visible_seam' if retained else 'remove_peer_represented_coarse_instance', index=i, pieces=len(pieces), retained_pieces=len(retained), represented_piece_coverage=covered, dimension_ratios=ratios.tolist(), reference_dimensions=reference.tolist(), cuts=[dict(normal=n.tolist(), position=pos, image_transition=evidence, supporting_instances=support) for (n, pos, evidence, support) in cuts]))
            break
    result = []
    for (i, o) in enumerate(objects):
        if i not in replacements:
            result.append(dict(o))
            continue
        for q in replacements[i]:
            result.append(dict(points=np.round(np.asarray(q.exterior.coords)[:-1], 3).tolist(), bbox=list(q.bounds), box=list(q.bounds), geometry_source='peer_supported_visible_seam_split', needs_recrop=True, needs_classification=True, classification_status='unclassified', new_instance=True))
    return (result, actions)


# ============================================================================
# seam_workflow
# ============================================================================
"""Generate image-only seam repair candidates; score annotations separately."""
seam_workflow__OUT = _common.ROOT / 'outputs/localization_seam_20261202'
seam_workflow__GAINS = (0.1, 0.15, 0.2, 0.25, 0.3)





# ============================================================================
# supported_overlap_seam
# ============================================================================
"""Resolve residual shared-side overlaps using visible bands and peer frames."""

def supported_overlap_seam__refine(image, objects, proposals, features):
    normal_state = _frozen_localization_instance_resegment.normal_reference(image, objects, features)
    if normal_state is None:
        return (objects, [])
    (hint, median, reference) = normal_state
    (h, w) = image.shape[:2]
    old = [_scene.tiou__to_poly(o['points']) for o in objects]
    current = list(old)
    actions = []
    angle = np.deg2rad(hint['angle'])
    axes = [np.array([np.cos(angle), np.sin(angle)]), np.array([-np.sin(angle), np.cos(angle)])]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype('float32')
    eligible = [i for (i, p) in enumerate(old) if 0.35 * median <= p.area <= 1.65 * median and features['objects'][i]['foreground_fraction'] >= 0.95]
    for (ii, i) in enumerate(eligible):
        for j in eligible[ii + 1:]:
            (p, q) = (current[i], current[j])
            if not p.intersects(q):
                continue
            overlap = p.intersection(q).area / min(p.area, q.area)
            if not 0.015 <= overlap <= 0.35:
                continue
            pair = _scene.shared_seam__edge_pair(p, q)
            if pair is None:
                continue
            (normal, position, thickness) = pair
            tangent = np.array([-normal[1], normal[0]])
            refn = sum((abs(normal @ axis) * reference[k] for (k, axis) in enumerate(axes)))
            reft = sum((abs(tangent @ axis) * reference[k] for (k, axis) in enumerate(axes)))
            if not 0.5 <= thickness <= 0.35 * refn:
                continue
            center = np.asarray(p.union(q).centroid.coords[0])
            positions = np.arange(position - thickness / 2 - 2, position + thickness / 2 + 2.1, 0.5)
            (scores, support) = _scene.camera_image_split__band_profile(gray, p.intersection(q).convex_hull, normal, positions, 6)
            options = []
            for (k, pos) in enumerate(positions):
                if scores[k] < 0.025 or support[k] < 0.3:
                    continue
                votes = []
                for (n, r) in enumerate(current):
                    if n in [i, j] or not 0.6 * median <= r.area <= 1.4 * median or abs((np.asarray(r.centroid.coords[0]) - center) @ tangent) > 4 * reft:
                        continue
                    pp = np.asarray(r.exterior.coords)[:-1]
                    for (a, b) in zip(pp, np.roll(pp, -1, axis=0)):
                        v = b - a
                        length = np.linalg.norm(v)
                        mid = (a + b) / 2
                        if length >= 0.6 * reft and abs(v @ normal) / length <= np.sin(np.deg2rad(3)) and (abs(mid @ normal - pos) <= max(2.0, 0.035 * refn)):
                            votes.append((n, float(mid @ tangent)))
                distinct = len({v[0] for v in votes})
                minimum = 2 if scores[k] >= 0.04 and support[k] >= 0.65 else 3
                if distinct < minimum or np.ptp([v[1] for v in votes]) < 0.5 * reft:
                    continue
                a = _scene.shared_seam__half_plane(p, normal, pos, True, 4 * max(w, h))
                b = _scene.shared_seam__half_plane(q, normal, pos, False, 4 * max(w, h))
                if any((r.geom_type != 'Polygon' or not r.is_valid or r.area < 0.65 * before.area for (r, before) in zip([a, b], [p, q]))):
                    continue
                if any((np.any(_frozen_localization_camera_recovery.scene_dimensions(r, hint) / reference > 1.3) or not _scene.camera_cut__axes_supported(r, hint, _frozen_localization_camera_recovery.scene_dimensions(r, hint) / reference, w, h, tolerance=6.51) for r in [a, b])):
                    continue
                union = p.union(q)
                after = a.union(b)
                if union.intersection(after).area < 0.995 * union.area or a.intersection(b).area > 1e-05:
                    continue
                options.append((float(scores[k]) + 0.005 * min(distinct, 4), k, a, b, distinct))
            if not options:
                continue
            (_, k, a, b, count) = max(options, key=lambda row: row[0])
            (current[i], current[j]) = (a, b)
            actions.append(dict(action='clip_overlap_at_peer_supported_visible_frame', indexes=[i, j], input_overlap_fraction=overlap, overlap_thickness=thickness, band_contrast=float(scores[k]), ray_support=float(support[k]), peer_panels=count, retained_fractions=[a.area / p.area, b.area / q.area]))
    result = [dict(o) for o in objects]
    for (i, p) in enumerate(current):
        if p.equals(old[i]):
            continue
        points = np.round(np.asarray(p.exterior.coords)[:-1], 3).tolist()
        q = _scene.tiou__to_poly(points)
        result[i] = dict(objects[i], points=points, bbox=list(q.bounds), box=list(q.bounds), geometry_source='peer_supported_image_overlap_seam', needs_recrop=True)
    return (result, actions)


# ============================================================================
# supported_sam_expansion
# ============================================================================
"""Complete inset units while jointly correcting blocking neighboring owners.

Independent SAM2 masks are checked against physical unit scale and visible
pixels. Conflicts are reconciled at robust peer lines before adoption. No GT,
image keys, category or reason influences an update.
"""

def supported_sam_expansion__refine(image, objects, proposals, features=None):
    state = features or _scene.audit_refine__inspect(image, objects)
    normal = _frozen_localization_instance_resegment.normal_reference(image, objects, state)
    if normal is None:
        return ([dict(o) for o in objects], [])
    (hint, typical, reference) = normal
    (h, w) = image.shape[:2]
    result = [dict(o) for o in objects]
    actions = []
    pool = []
    for c in proposals:
        f = c.get('features', {})
        if c['quality'] < 0.94 or f.get('foreground_fraction', 0) < 0.98 or f.get('solidity', 0) < 0.95 or (f.get('rectangularity', 0) < 0.85):
            continue
        q = _scene.tiou__to_poly(c['points'])
        d = _frozen_localization_camera_recovery.scene_dimensions(q, hint) / reference
        if np.any(d > 1.25) or d.max() < 0.8 or (not _scene.camera_cut__axes_supported(q, hint, d, w, h, 6.51)) or (_scene.side_repair__side_error(q, hint, w, h) > 6):
            continue
        pool.append((c, q, d))
    for (i, original) in enumerate(objects):
        p = _scene.tiou__to_poly(result[i]['points'])
        pd = _frozen_localization_camera_recovery.scene_dimensions(p, hint) / reference
        if state['objects'][i]['foreground_fraction'] < 0.98 or pd.max() < 0.8 or np.any(pd > 1.25) or (not np.any((pd >= 0.6) & (pd < 0.95))):
            continue
        choices = []
        for (c, q, d) in pool:
            overlap = q.intersection(p).area / q.union(p).area
            if overlap < 0.65 or not 1.04 <= q.area / p.area <= 1.25 or q.intersection(p).area < 0.99 * p.area:
                continue
            photo = min(p.bounds[0], p.bounds[1], w - p.bounds[2], h - p.bounds[3]) <= 6.51
            if not photo and np.any(d < 0.94):
                continue
            if _geometry.paired_frame_gap__foreground_fraction(image, q.difference(p.buffer(1))) < 0.98:
                continue
            if _scene.glare_guard__protect_glare(image, result[i]['points'], c['points'])[1]['rejected']:
                continue
            ps = [_scene.tiou__to_poly(o['points']) for o in result]
            others = [r for (j, r) in enumerate(ps) if j != i]
            if any((q.intersection(r).area > 0.15 * min(q.area, r.area) for r in others)):
                continue
            temporary = [dict(o) for o in result]
            temporary[i] = dict(result[i], points=c['points'], bbox=list(q.bounds), box=list(q.bounds), geometry_source='independent_sam2_inset_with_joint_peer_ownership', needs_recrop=True)
            (temporary, parts) = peer_consensus_seam__refine(image, temporary)
            after = [_scene.tiou__to_poly(o['points']) for o in temporary]
            target = after[i]
            if target.intersection(p).area < 0.99 * p.area or target.area < 1.03 * p.area or any((target.intersection(r).area > 0.03 * min(target.area, r.area) for (j, r) in enumerate(after) if j != i)):
                continue
            (loss, radius) = _scene.visible_loss__visible_loss(image, p, target, [r for (j, r) in enumerate(after) if j != i])
            if loss > max(16, 0.02 * p.area) or radius > 2.5:
                continue
            choices.append((c['quality'], overlap, temporary, dict(action='complete_sam2_inset_after_joint_peer_partition', index=i, candidate=c['index'], quality=c['quality'], area_ratio=target.area / p.area, neighbor_partitions=parts, unexplained_visible_pixels=loss, unexplained_max_radius=radius)))
        if choices:
            (_, _, result, action) = max(choices, key=lambda x: x[:2])
            actions.append(action)
    return (result, actions)


# ============================================================================
# thermal_partial_split
# ============================================================================
"""Recover a dark clipped thermal row using visible seams on both flanks."""

def thermal_partial_split__refine(image, objects, proposals=(), features=None):
    if np.mean(image.max(2).astype(float) - image.min(2)) > 2:
        return ([dict(o) for o in objects], [])
    state = features or _scene.audit_refine__inspect(image, objects)
    normal = _frozen_localization_instance_resegment.normal_reference(image, objects, state)
    if normal is None:
        return ([dict(o) for o in objects], [])
    (hint, typical, reference) = normal
    (h, w) = image.shape[:2]
    angle = np.deg2rad(hint['angle'])
    axes = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype('float32')
    ps = [_scene.tiou__to_poly(o['points']) for o in objects]
    dims = [_frozen_localization_camera_recovery.scene_dimensions(p, hint) / reference for p in ps]
    replacements = {}
    actions = []
    for (i, p) in enumerate(ps):
        if state['objects'][i]['foreground_fraction'] < 0.98 or min(p.bounds[0], p.bounds[1], w - p.bounds[2], h - p.bounds[3]) > 6.51:
            continue
        for axis in [0, 1]:
            if not 1.2 < dims[i][axis] < 1.48 or not 0.8 < dims[i][1 - axis] < 1.18:
                continue
            (n, t) = (axes[axis], axes[1 - axis])
            center = np.asarray(p.centroid.coords[0])
            ep = np.asarray(p.exterior.coords) @ n
            votes = []
            for (j, r) in enumerate(ps):
                if j == i or state['objects'][j]['foreground_fraction'] < 0.95 or (not np.all((dims[j] > 0.8) & (dims[j] < 1.18))):
                    continue
                pp = np.asarray(r.exterior.coords)[:-1]
                for (a, b) in zip(pp, np.roll(pp, -1, axis=0)):
                    v = b - a
                    length = np.linalg.norm(v)
                    mid = (a + b) / 2
                    if length < 0.6 * reference[1 - axis] or abs(v @ n) / length > np.sin(np.deg2rad(6)):
                        continue
                    lateral = (mid - center) @ t
                    pos = mid @ n
                    if not 0.5 * reference[1 - axis] < abs(lateral) < 3 * reference[1 - axis]:
                        continue
                    lengths = np.array([pos - ep.min(), ep.max() - pos]) / reference[axis]
                    if lengths.min() < 0.1 or lengths.max() < 0.85 or lengths.max() > 1.12:
                        continue
                    votes.append((j, a, b, mid, lateral))
            left = [v for v in votes if v[4] < 0]
            right = [v for v in votes if v[4] > 0]
            choices = []
            for a in left:
                for b in right:
                    slope = (b[3] - a[3]) @ n / ((b[3] - a[3]) @ t)
                    if abs(slope) > 0.1:
                        continue
                    intercept = a[3] @ n - slope * (a[3] @ t)
                    keep = [v for v in votes if abs(v[3] @ n - slope * (v[3] @ t) - intercept) <= max(2, 0.02 * reference[axis])]
                    if len({v[0] for v in keep}) < 2:
                        continue
                    ends = np.array([x for v in keep for x in v[1:3]])
                    line = cv2.fitLine(ends.astype('float32'), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
                    (direction, point) = (line[:2], line[2:])
                    if abs(direction @ t) < 0.99:
                        continue
                    slope = float(direction @ n / (direction @ t))
                    intercept = float(point @ n - slope * (point @ t))
                    nn = n - slope * t
                    norm = np.linalg.norm(nn)
                    nn /= norm
                    base = intercept / norm
                    tt = np.array([-nn[1], nn[0]])
                    extent = np.asarray(p.exterior.coords) @ tt
                    ts = np.linspace(extent.min() + 0.15 * np.ptp(extent), extent.max() - 0.15 * np.ptp(extent), 40)
                    for offset in [-2, -1, 0, 1, 2]:
                        pos = base + offset
                        xy = pos * nn + ts[:, None] * tt

                        def sample(delta):
                            z = xy + delta * nn
                            return cv2.remap(gray, z[:, 0].astype('float32'), z[:, 1].astype('float32'), cv2.INTER_LINEAR).ravel()
                        contrast = (sample(-15) + sample(15)) / 2 - sum((sample(k) for k in [-2, -1, 0, 1, 2])) / 5
                        score = float(contrast.mean() / 255)
                        support = float((contrast > 3).mean())
                        if score < 0.018 or support < 0.25:
                            continue
                        parts = [_scene.shared_seam__half_plane(p, nn, pos, less, 4 * max(w, h)) for less in [True, False]]
                        if any((q.geom_type != 'Polygon' or q.area < 0.08 * typical for q in parts)):
                            continue
                        if any((np.any(_frozen_localization_camera_recovery.scene_dimensions(q, hint) / reference > 1.18) or not _scene.camera_cut__axes_supported(q, hint, _frozen_localization_camera_recovery.scene_dimensions(q, hint) / reference, w, h, 6.51) for q in parts)):
                            continue
                        full = [q for q in parts if np.all(_frozen_localization_camera_recovery.scene_dimensions(q, hint) / reference > 0.8)]
                        if len(full) != 1:
                            continue
                        if any((q.intersection(r).area > 0.05 * min(q.area, r.area) for q in parts for (j, r) in enumerate(ps) if j != i)):
                            continue
                        choices.append((score, -abs(offset), parts, dict(peer_indexes=sorted({v[0] for v in keep}), normal=nn.tolist(), position=pos, band_contrast=score, ray_support=support)))
            if not choices:
                continue
            (_, _, parts, evidence) = max(choices, key=lambda z: z[:2])
            replacements[i] = [dict(points=np.round(np.asarray(q.exterior.coords)[:-1], 3).tolist(), bbox=list(q.bounds), box=list(q.bounds), geometry_source='flank_confirmed_thermal_photo_split', needs_recrop=True, needs_classification=True, classification_status='unclassified', new_instance=True) for q in parts]
            actions.append(dict(action='split_dark_photo_cut_thermal_row', index=i, **evidence))
            break
    result = []
    for (i, o) in enumerate(objects):
        result.extend(replacements.get(i, [dict(o)]))
    return (result, actions)


# ============================================================================
# tight_background
# ============================================================================
"""Positive multiscale SAM3 evidence for isolated coloured foreign objects.

No missing solar detection is treated as background evidence. Both independently
encoded context scales must positively explain the object's visible pixels.
"""
tight_background__PROMPTS = ('solar panel', 'ladder', 'metal grating', 'ventilation grille', 'air conditioning unit', 'stairs', 'wooden board')





# ============================================================================
# refine_boxes
# ============================================================================
"""Refine supplied boxes without ground truth, retaining labels and other fields.

Example (project root; torch/CUDA, SAM2 dependencies and downloaded weights):
  python analysis/refine_boxes.py --image panel.jpg --boxes boxes.json --output refined.json

Input: a list of {points: ...}, {objects: [...]}, or Labelme {shapes: [...]}.
SAM fills corners only when the convex union grows by <= 3 percent and newly
added area avoids neighboring polygons. The gain is small, not 99% IoU.
"""



# ============================================================================
# refine_shape_boxes
# ============================================================================
"""Image-frame polygon refinement with variable topology and no GT dependency.

Inputs are polygons already produced by refine_auto.py. `native` is the
conservative isolated-mask control; SAM methods and selected routing remain
experimental until the cross-site result is reviewed.
"""




# ============================================================================
# Image-supported final repairs: local scale, physical separators, SAM2 ownership
# ============================================================================

from scipy.signal import find_peaks
import json

recov = _frozen_localization_camera_recovery

def repair_foreground_area(im, p):
    if p.is_empty:
        return 0.0
    import shapely
    (h, w) = im.shape[:2]
    p = p.intersection(box(0, 0, w, h))
    if p.is_empty:
        return 0.0
    (a, b, c, d) = p.bounds
    (a, b, c, d) = (max(0, int(a) - 1), max(0, int(b) - 1), min(w, int(c) + 2), min(h, int(d) + 2))
    (yy, xx) = np.where(im[b:d, a:c].max(2) > 12)
    if not len(xx):
        return 0.0
    return float(shapely.contains_xy(p.buffer(1e-06), xx + a + 0.5, yy + b + 0.5).sum())

def repair_prune(im, objects):
    ps = [Polygon(o['points']) for o in objects]
    typ = float(np.median([p.area for p in ps]))
    removed = set()
    acts = []
    (h, w) = im.shape[:2]
    for i in np.argsort([p.area for p in ps]):
        p = ps[i]
        frac = final_frame_gap__foreground_fraction(im, p)
        photo = min(p.bounds[0], p.bounds[1], w - p.bounds[2], h - p.bounds[3]) <= 2
        # A dark sliver on the camera boundary can still be a real clipped unit.
        bottom_only = p.bounds[1] > 5 and h - p.bounds[3] <= 2 and min(p.bounds[0], w - p.bounds[2]) > 5
        other_union = unary_union([q for j, q in enumerate(ps) if j != i and j not in removed and q.intersects(p)])
        redundant_dark_edge = frac < .2 and repair_foreground_area(im, p.difference(other_union)) <= 2
        if redundant_dark_edge or (frac < 0.2 and not photo) or (frac < 0.85 and p.area < 0.15 * typ and (not photo or bottom_only)):
            removed.add(int(i))
            acts.append(dict(action='remove_background_fragment', index=int(i), foreground_fraction=frac))
            continue
        others = [q for (j, q) in enumerate(ps) if i != j and j not in removed and q.intersects(p)]
        owners = [q for q in others if q.area > 1.8 * p.area]
        side_sliver = min(p.bounds[0], w - p.bounds[2]) <= 3 and p.bounds[2] - p.bounds[0] <= 3
        if owners and not side_sliver and p.intersection(unary_union(owners)).area / p.area > 0.82:
            removed.add(int(i))
            acts.append(dict(action='remove_contained_duplicate', index=int(i), owned_fraction=p.intersection(unary_union(owners)).area / p.area))
    return ([dict(o) for (i, o) in enumerate(objects) if i not in removed], acts)

def repair_clip_exterior(im, objects, min_fraction=.95):
    result = list(objects)
    acts = []
    (h, w) = im.shape[:2]
    for (i, o) in enumerate(objects):
        p = Polygon(o['points'])
        frac = final_frame_gap__foreground_fraction(im, p)
        if frac >= min_fraction:
            continue
        (a, b, c, d) = p.bounds
        (a, b, c, d) = (max(0, int(a) - 2), max(0, int(b) - 2), min(w, int(c) + 3), min(h, int(d) + 3))
        fg = (im[b:d, a:c].max(2) > 8).astype(np.uint8)
        contours = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        pieces = []
        for cnt in contours:
            if cv2.contourArea(cnt) < 2:
                continue
            pts = cv2.approxPolyDP(cnt, 0.4, True)[:, 0].astype(float) + [a + 0.5, b + 0.5]
            if len(pts) < 3:
                continue
            q = Polygon(pts)
            if q.is_valid:
                pieces.append(q.buffer(0.5, join_style=2))
        if not pieces:
            continue
        q = p.intersection(unary_union(pieces))
        if q.geom_type != 'Polygon' or not q.is_valid or q.area < 0.85 * p.area or p.area - q.area < 2:
            continue
        loss = repair_foreground_area(im, p.difference(q))
        if loss > 0:
            continue
        result[i] = dict(o, points=np.round(np.asarray(q.exterior.coords)[:-1], 3).tolist(), bbox=list(q.bounds), box=list(q.bounds), geometry_source='exterior_foreground_intersection', needs_recrop=True)
        acts.append(dict(action='remove_exterior_black_wedge', index=i, removed_fraction=1 - q.area / p.area, visible_loss=loss))
    return (result, acts)

def repair_local_boundaries(im, objects):
    (current, acts) = repair_prune(im, objects)
    (current, aa) = repair_clip_exterior(im, current)
    acts += aa
    (current, aa) = repair_thermal_grid(im, current)
    acts += aa
    (h, w) = im.shape[:2]
    hint = _scene.rotation_refine__grid_hint(im)
    if hint is None or np.percentile(np.ptp(im.astype(np.int16), axis=2), 99) <= 2:
        return (current, acts)
    ps = [Polygon(o['points']) for o in current]
    typ = float(np.median([p.area for p in ps]))
    covered = np.zeros((h, w), np.uint8)
    for p in ps:
        cv2.fillPoly(covered, [np.rint(np.asarray(p.exterior.coords)).astype(np.int32)], 1)
    covered = cv2.dilate(covered, np.ones((3, 3), np.uint8))
    missing = ((im.max(2) > 12) & (covered == 0)).astype(np.uint8)
    (n, lab, stats, cens) = cv2.connectedComponentsWithStats(missing)
    mb = [(x, y, x + ww, y + hh) for (x, y, ww, hh, area) in stats[1:] if area > max(40, 0.005 * typ)]
    for (i, p) in enumerate(ps):
        others = [q for (j, q) in enumerate(ps) if i != j]
        ou = unary_union(others)
        before = sum((p.intersection(q).area for q in others))
        (a, b, c, d) = p.bounds
        near = any((xx > a - 20 and x < c + 20 and (yy > b - 20) and (y < d + 20) for (x, y, xx, yy) in mb))
        if before < 0.03 * p.area and len(current[i]['points']) <= 4 and (not near) and (final_frame_gap__foreground_fraction(im, p) > 0.97):
            continue
        photo = min(a, b, w - c, h - d) <= 2
        seed = current[i]['points'] if photo or len(current[i]['points']) == 4 else cv2.boxPoints(cv2.minAreaRect(np.float32(current[i]['points']))).tolist()
        (pts, info) = _scene.rotation_refine__fit_mask_frame(im, seed, hint)
        q = Polygon(pts)
        if not info.get('applied') or not q.is_valid or q.area < 0.7 * p.area or (q.area > 1.35 * p.area) or (p.intersection(q).area / p.union(q).area < 0.7):
            continue
        frac = final_frame_gap__foreground_fraction(im, q)
        if frac < 0.97:
            continue
        after = sum((q.intersection(r).area for r in others))
        loss = repair_foreground_area(im, p.difference(q.union(ou)))
        gain = repair_foreground_area(im, q.difference(p.union(ou)))
        changed = any((s.get('changed') for s in info['sides']))
        reason = None
        if loss <= max(3, 0.004 * p.area) and after <= before + max(2, 0.003 * p.area):
            if before > 0.03 * p.area and after < 0.55 * before:
                reason = 'reduce_image_supported_overlap'
            elif gain > max(6, 0.006 * p.area) and changed:
                reason = 'restore_visible_physical_boundary'
            elif len(current[i]['points']) > 4 and q.area > 1.006 * p.area and (gain > 6):
                reason = 'remove_unsupported_inward_notch'
            elif frac - final_frame_gap__foreground_fraction(im, p) > 0.03:
                reason = 'remove_black_intrusion'
        if reason:
            current[i] = dict(current[i], points=pts, bbox=list(q.bounds), box=list(q.bounds), geometry_source='final_local_physical_boundary', needs_recrop=True)
            ps[i] = q
            acts.append(dict(action=reason, index=i, foreground_loss=loss, foreground_gain=gain, overlap_before=before, overlap_after=after, fit=info))
    return (current, acts)

def repair_thermal_grid(im, objects):
    """Correct isolated image-supported grid faces; retain all other EO edges."""
    chroma = np.percentile(np.ptp(im.astype(np.int16), axis=2), 99)
    if chroma > 25:
        return (objects, [])
    (h, w) = im.shape[:2]
    ps = [Polygon(o['points']) for o in objects]
    fg = (im.max(2) > 12).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    (num, lab, stats, _) = cv2.connectedComponentsWithStats(fg)
    result = list(objects)
    acts = []
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    for (ci, (x, y, ww, hh, area)) in enumerate(stats[1:], 1):
        if area < 400:
            continue
        ids = [j for (j, p) in enumerate(ps) if 0 <= round(p.centroid.x) < w and 0 <= round(p.centroid.y) < h and (lab[min(h - 1, round(p.centroid.y)), min(w - 1, round(p.centroid.x))] == ci)]
        if len(ids) < 8:
            continue
        overlap = max([ps[i].intersection(ps[j]).area / min(ps[i].area, ps[j].area) for (a, i) in enumerate(ids) for j in ids[a + 1:]] + [0])
        cnt = cv2.findContours((lab[y:y + hh, x:x + ww] == ci).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0][0][:, 0] + [x, y]
        hull = cv2.convexHull(cnt.astype(np.float32))
        quad = cv2.approxPolyDP(hull, 0.01 * cv2.arcLength(hull, True), True)[:, 0]
        if len(quad) != 4:
            rect = cv2.minAreaRect(cnt.astype(np.float32))
            qa = cv2.boxPoints(rect)
            if cv2.contourArea(hull) < 0.94 * max(1, rect[1][0] * rect[1][1]):
                continue
            quad = qa
        quad = np.array(sorted(quad, key=lambda p: p[1]))
        top = sorted(quad[:2], key=lambda p: p[0])
        bot = sorted(quad[2:], key=lambda p: p[0])
        quad = np.float32([top[0], top[1], bot[1], bot[0]])
        rw = int(round((np.linalg.norm(quad[1] - quad[0]) + np.linalg.norm(quad[2] - quad[3])) / 2))
        rh = int(round((np.linalg.norm(quad[3] - quad[0]) + np.linalg.norm(quad[2] - quad[1])) / 2))
        mat = cv2.getPerspectiveTransform(quad, np.float32([[0, 0], [rw, 0], [rw, rh], [0, rh]]))
        inv = np.linalg.inv(mat)
        rect = cv2.warpPerspective(gray, mat, (rw + 1, rh + 1))
        coords = [cv2.perspectiveTransform(np.float32([objects[i]['points']]), mat)[0] for i in ids]
        bounds = np.array([list(q.min(0)) + list(q.max(0)) for q in coords])
        cent = (bounds[:, :2] + bounds[:, 2:]) / 2
        dim = np.percentile(bounds[:, 2:] - bounds[:, :2], 75, axis=0)
        groups = []
        for ax in (0, 1):
            gs = []
            for k in np.argsort(cent[:, ax]):
                if not gs or cent[k, ax] - np.mean(cent[gs[-1], ax]) > 0.5 * dim[ax]:
                    gs.append([int(k)])
                else:
                    gs[-1].append(int(k))
            groups.append(gs)
        (nx, ny) = map(len, groups)
        row_counts = [len(g) for g in groups[1]]
        if len(set(row_counts)) == 1 and row_counts[0] >= 2:
            nx = row_counts[0]
            cg = [[] for _ in range(nx)]
            for row in groups[1]:
                for (col, k) in enumerate(sorted(row, key=lambda k: cent[k, 0])):
                    cg[col].append(k)
            groups[0] = cg
        if nx < 2 or ny < 2 or nx * ny != len(ids):
            continue
        labels = np.zeros((len(ids), 2), int)
        for ax in (0, 1):
            for (g, ks) in enumerate(groups[ax]):
                labels[ks, ax] = g
        if len(set(map(tuple, labels))) != len(ids):
            continue
        lines = []
        for (ax, extent) in [(0, rw), (1, rh)]:
            n = len(groups[ax])
            edges = [0.0]
            for g in range(n - 1):
                vals = list(bounds[groups[ax][g], ax + 2]) + list(bounds[groups[ax][g + 1], ax])
                v = float(np.median(vals))
                r = max(1, int(round(0.08 * dim[ax])))
                candidates = np.arange(max(1, int(v) - r), min(extent - 1, int(v) + r) + 1)
                profile = np.median(rect, axis=ax)
                if len(candidates):
                    select = np.argmin if chroma <= 2 else np.argmax
                    v = float(candidates[select(profile[candidates])])
                edges.append(v)
            edges.append(float(extent))
            lines.append(edges)
        if any(((np.min(np.diff(e)[1:-1]) < 0.65 * dim[ax] if len(e) > 3 else False) or np.max(np.diff(e)) > 1.35 * dim[ax] for (ax, e) in enumerate(lines))):
            continue
        for (n, i) in enumerate(ids):
            (a, b) = labels[n]
            xx = lines[0]
            yy = lines[1]
            pts = cv2.perspectiveTransform(np.float32([[[xx[a], yy[b]], [xx[a + 1], yy[b]], [xx[a + 1], yy[b + 1]], [xx[a], yy[b + 1]]]]), inv)[0]
            q = Polygon(pts)
            if not q.is_valid or q.intersection(ps[i]).area / q.union(ps[i]).area < 0.4:
                break
        else:
            changes = []
            bad = {i for (ai, i) in enumerate(ids) for j in ids[ai + 1:] if ps[i].intersection(ps[j]).area / min(ps[i].area, ps[j].area) > 0.06} | {j for (ai, i) in enumerate(ids) for j in ids[ai + 1:] if ps[i].intersection(ps[j]).area / min(ps[i].area, ps[j].area) > 0.06}
            if chroma > 2:
                for (n, i) in enumerate(ids):
                    (col, row) = labels[n]
                    target = np.array([lines[0][col], lines[1][row], lines[0][col + 1], lines[1][row + 1]])
                    if np.any(np.abs(bounds[n] - target) > np.tile(np.maximum(4, 0.06 * dim), 2)):
                        bad.add(i)
            if not bad:
                continue
            if chroma > 2 and (len(bad) > 0.25 * len(ids) or len(ids) - len(bad) < 8):
                continue
            support_keys = set()
            if chroma > 2:
                for (ni, oi) in enumerate(ids):
                    if oi not in bad:
                        continue
                    (col, row) = labels[ni]
                    for (axis, group, count) in [(0, col, nx), (1, row, ny)]:
                        other_axis = 1 - axis
                        tv = np.linspace(bounds[ni, other_axis] + 0.15 * (bounds[ni, other_axis + 2] - bounds[ni, other_axis]), bounds[ni, other_axis + 2] - 0.15 * (bounds[ni, other_axis + 2] - bounds[ni, other_axis]), 48)
                        for side in (0, 1):
                            if side == 0 and group == 0 or (side == 1 and group == count - 1):
                                continue
                            target = lines[axis][group + side]
                            original = coords[ni]
                            vv = original[:, axis]
                            chosen = vv > vv.max() - 0.25 * np.ptp(vv) if side else vv < vv.min() + 0.25 * np.ptp(vv)
                            if chosen.sum() < 2:
                                continue
                            fit = np.polyfit(original[chosen, other_axis], vv[chosen], 1)

                            def value_at(vs):
                                xy = np.stack([vs, tv] if axis == 0 else [tv, vs], 1).astype(np.float32)
                                return float(cv2.remap(rect, xy[:, 0], xy[:, 1], cv2.INTER_LINEAR).mean())
                            proposed = value_at(np.full(len(tv), target))
                            if proposed > 150 and proposed - value_at(np.polyval(fit, tv)) > 15:
                                support_keys.add((axis, group + side, int(labels[ni, other_axis])))
            for (n, i) in enumerate(ids):
                if i not in bad:
                    continue
                (a, b) = labels[n]
                xx = lines[0]
                yy = lines[1]
                pts = cv2.perspectiveTransform(np.float32([[[xx[a], yy[b]], [xx[a + 1], yy[b]], [xx[a + 1], yy[b + 1]], [xx[a], yy[b + 1]]]]), inv)[0]
                q = Polygon(pts)
                if chroma > 2:
                    changed_points = coords[n].copy()
                    edits = 0
                    for (ax, g, ng) in [(0, a, nx), (1, b, ny)]:
                        extent = lines[ax]
                        other = 1 - ax
                        ts = np.linspace(bounds[n, other] + 0.15 * (bounds[n, other + 2] - bounds[n, other]), bounds[n, other + 2] - 0.15 * (bounds[n, other + 2] - bounds[n, other]), 48)
                        for side in (0, 1):
                            if side == 0 and g == 0 or (side == 1 and g == ng - 1):
                                continue
                            target = extent[g + side]
                            old_v = bounds[n, ax + 2 * side]
                            if abs(old_v - target) <= max(4, 0.06 * dim[ax]):
                                continue
                            pa = changed_points
                            v = pa[:, ax]
                            chosen = v > v.max() - 0.25 * np.ptp(v) if side else v < v.min() + 0.25 * np.ptp(v)
                            if chosen.sum() < 2:
                                continue
                            coefficients = np.polyfit(pa[chosen, other], v[chosen], 1)
                            old_vs = np.polyval(coefficients, ts)

                            def gray_on(vs):
                                xy = np.stack([vs, ts] if ax == 0 else [ts, vs], 1).astype(np.float32)
                                return float(cv2.remap(rect, xy[:, 0], xy[:, 1], cv2.INTER_LINEAR).mean())
                            new_value = gray_on(np.full(len(ts), target))
                            if (ax, g + side, int(labels[n, other])) not in support_keys:
                                continue
                            st = [j for j in range(len(pa)) if chosen[j] and (not chosen[j - 1])]
                            en = [j for j in range(len(pa)) if chosen[j] and (not chosen[(j + 1) % len(pa)])]
                            if len(st) != 1 or len(en) != 1:
                                continue
                            corners = {}
                            for (j, neighbor) in [(st[0], (st[0] - 1) % len(pa)), (en[0], (en[0] + 1) % len(pa))]:
                                direction = pa[j] - pa[neighbor]
                                if abs(direction[ax]) < 1e-06:
                                    break
                                corners[j] = pa[j] + direction * ((target - pa[j, ax]) / direction[ax])
                            if len(corners) != 2:
                                continue
                            changed_points = np.array([corners[j] if j in corners else pa[j] for j in range(len(pa)) if not chosen[j] or j in corners], np.float32)
                            edits += 1
                    if not edits:
                        continue
                    pts = cv2.perspectiveTransform(np.float32([changed_points]), inv)[0]
                    q = Polygon(pts)
                    if not q.is_valid or q.area < 0.7 * ps[i].area or q.area > (1.8 if min(ps[i].bounds[0], ps[i].bounds[1], w - ps[i].bounds[2], h - ps[i].bounds[3]) <= 2 else 1.3) * ps[i].area:
                        continue
                result[i] = dict(objects[i], points=np.round(pts, 3).tolist(), bbox=list(q.bounds), box=list(q.bounds), geometry_source='local_component_robust_shared_grid', needs_recrop=True)
                changes.append(i)
            if not changes:
                continue
            if chroma > 2:
                original_union = unary_union([ps[i] for i in ids])
                proposed_union = unary_union([Polygon(result[i]['points']) for i in ids])
                visible_loss = repair_foreground_area(im, original_union.difference(proposed_union))
                if visible_loss > max(3, 0.001 * original_union.area):
                    for i in ids:
                        result[i] = objects[i]
                    continue
            acts.append(dict(action='repair_component_grid_outliers', component=ci, indexes=changes, cols=nx, rows=ny, prior_max_overlap=overlap, local_axes=lines))
    return (result, acts)

def repair_shared_line(gray, p, q, hint):
    ang = np.deg2rad(hint['angle'])
    axes = np.array([[np.cos(ang), np.sin(ang)], [-np.sin(ang), np.cos(ang)]])
    delta = np.array(q.centroid.coords[0]) - np.array(p.centroid.coords[0])
    pa = np.asarray(p.exterior.coords)[:-1]
    qa = np.asarray(q.exterior.coords)[:-1]
    widths = np.array([min(np.ptp(pa @ n), np.ptp(qa @ n)) for n in axes])
    ax = int(np.argmax(abs(axes @ delta) / np.maximum(widths, 1)))
    n = axes[ax] * (1 if axes[ax] @ delta > 0 else -1)
    t = np.array([-n[1], n[0]])
    aa = pa @ n
    bb = qa @ n
    ta = pa @ t
    tb = qa @ t
    lo = max(ta.min(), tb.min())
    hi = min(ta.max(), tb.max())
    width = min(np.ptp(aa), np.ptp(bb))
    length = hi - lo
    if width < 5 or length < 0.6 * min(np.ptp(ta), np.ptp(tb)) or abs(delta @ t) > 0.4 * min(np.ptp(ta), np.ptp(tb)):
        return None
    local = _scene.shared_seam__edge_pair(p, q)
    if local is not None:
        n = local[0]
        t = np.array([-n[1], n[0]])
        aa = pa @ n
        bb = qa @ n
        ta = pa @ t
        tb = qa @ t
        lo = max(ta.min(), tb.min())
        hi = min(ta.max(), tb.max())
        width = min(np.ptp(aa), np.ptp(bb))
        length = hi - lo
    gap = bb.min() - aa.max()
    if gap > max(20, 0.16 * width) or gap < -0.4 * width:
        return None
    pos = (aa.max() + bb.min()) / 2
    band = min(32, max(6, 0.18 * width))
    ts = np.linspace(lo + 0.12 * length, hi - 0.12 * length, 64)
    offset = np.arange(-band, band + 0.1, 0.5)
    xy = pos * n + ts[None, :, None] * t + offset[:, None, None] * n
    rad = max(4, min(12, 0.08 * width))

    def sample(d):
        a = xy + d * n
        return cv2.remap(gray, a[:, :, 0].astype(np.float32), a[:, :, 1].astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    central = sample(0)
    ridge = np.abs(central - (sample(-rad) + sample(rad)) / 2)
    penalty = 0.015 * 255 * np.abs(offset[:, None]) / band
    best = np.argmax(ridge - penalty, axis=0)
    chosen = offset[best]
    support = ridge[best, np.arange(len(ts))] > 6.0
    values = pos + chosen
    if support.mean() < 0.65:
        return None
    best_mask = None
    best_score = -1
    rg = np.random.default_rng(0)
    for _ in range(80):
        (a, b) = rg.choice(len(ts), 2, replace=False)
        if not support[a] or not support[b] or abs(ts[a] - ts[b]) < 0.3 * length:
            continue
        slope = (values[a] - values[b]) / (ts[a] - ts[b])
        inter = values[a] - slope * ts[a]
        if abs(slope) > 0.12:
            continue
        good = support & (abs(values - (slope * ts + inter)) < 1.7)
        score = good.sum()
        if score > best_score:
            best_mask = good
            best_score = score
    mode = 'ransac'
    if best_mask is None or best_mask.mean() < 0.65:
        slopes = np.linspace(-0.1, 0.1, 25)
        shifts = np.arange(-band, band + 0.1, 1.0)
        (ss, dd) = np.meshgrid(slopes, shifts)
        ss = ss.ravel()
        dd = dd.ravel()
        offs = dd[:, None] + ss[:, None] * (ts - ts.mean())
        row = (offs + band) / 0.5
        cols = np.broadcast_to(np.arange(len(ts), dtype=np.float32), row.shape)
        strength = cv2.remap(ridge, cols, row.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        fraction = (strength > 6).mean(1)
        integral = np.minimum(strength, 64).mean(1) - 3.8 * np.abs(dd) / band
        integral[fraction < 0.8] = -1
        k = int(integral.argmax())
        if integral[k] < 9:
            return None
        slope = float(ss[k])
        inter = float(pos + dd[k] - slope * ts.mean())
        best_mask = strength[k] > 6
        values = slope * ts + inter
        mode = 'sustained_line_integral'
    (slope, inter) = np.polyfit(ts[best_mask], values[best_mask], 1)
    nn = n - slope * t
    norm = np.linalg.norm(nn)
    nn /= norm
    pp = inter / norm
    return (nn, float(pp), dict(ray_support=float(best_mask.mean()), ridge=float(np.median(ridge[best, np.arange(len(ts))][best_mask]) / 255), old_gap=float(gap), slope=float(slope), fit_mode=mode))

def repair_shared_boundaries(im, objects, *, model_candidates=None):
    hint = _scene.rotation_refine__grid_hint(im)
    if hint is None or np.percentile(np.ptp(im.astype(np.int16), axis=2), 99) <= 2:
        return (objects, [])
    (h, w) = im.shape[:2]
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
    ps = [Polygon(o['points']) for o in objects]
    result = list(objects)
    acts = []
    for i in range(len(ps)):
        for j in range(i + 1, len(ps)):
            (p, q) = (ps[i], ps[j])
            if p.distance(q) > max(12, 0.25 * np.sqrt(min(p.area, q.area))) or p.intersection(q).area / min(p.area, q.area) > 0.5:
                continue
            overlap_fraction = p.intersection(q).area / min(p.area, q.area)
            hull_fraction = min(p.area / p.convex_hull.area, q.area / q.convex_hull.area)
            if model_candidates is None and overlap_fraction < .025 and hull_fraction >= .985 and p.distance(q) < 3:
                continue
            if final_frame_gap__foreground_fraction(im, p) < 0.95 or final_frame_gap__foreground_fraction(im, q) < 0.95:
                continue
            r = repair_model_shared_line(i, j, p, q, hint, model_candidates) if model_candidates is not None else repair_shared_line(gray, p, q, hint)
            if r is None:
                continue
            (n, pos, info) = r
            new = []
            for (poly, sign) in [(p, 1), (q, -1)]:
                a = np.asarray(poly.convex_hull.exterior.coords)[:-1].copy()
                v = a @ n
                center = np.array(poly.centroid.coords[0]) @ n
                select = sign * (v - center) > 0.2 * np.ptp(v)
                if select.sum() < 2:
                    break
                shifts = pos - v[select]
                if abs(shifts).max() > max(10, 0.3 * np.ptp(v)):
                    break
                starts = [k for k in range(len(a)) if select[k] and (not select[k - 1])]
                ends = [k for k in range(len(a)) if select[k] and (not select[(k + 1) % len(a)])]
                if len(starts) != 1 or len(ends) != 1:
                    break
                (st, en) = (starts[0], ends[0])
                corners = {}
                for (k, neighbor) in [(st, (st - 1) % len(a)), (en, (en + 1) % len(a))]:
                    direction = a[k] - a[neighbor]
                    den = direction @ n
                    if abs(den) < 1e-06:
                        break
                    corners[k] = a[k] + direction * ((pos - a[k] @ n) / den)
                if len(corners) != 2:
                    break
                a = np.array([corners[k] if k in corners else a[k] for k in range(len(a)) if not select[k] or k in corners])
                qq = Polygon(a).convex_hull.intersection(box(0, 0, w, h))
                if qq.geom_type != 'Polygon' or not qq.is_valid or (not 0.65 < qq.area / poly.area < 1.4):
                    break
                new.append(qq)
            if len(new) != 2 or new[0].intersection(new[1]).area > 1:
                continue
            (a, b) = new
            others = unary_union([r for (k, r) in enumerate(ps) if k not in [i, j]])
            old = p.union(q)
            uu = a.union(b)
            loss = repair_foreground_area(im, old.difference(uu.union(others)))
            gain = repair_foreground_area(im, uu.difference(old.union(others)))
            before = p.intersection(q).area
            after = a.intersection(b).area
            if loss > max(3, 0.006 * min(p.area, q.area)):
                continue
            nonconvex = min(p.area / p.convex_hull.area, q.area / q.convex_hull.area) < 0.985
            threshold = .005 if model_candidates is not None else .06
            gain_threshold = .006 if model_candidates is not None else .02
            old_separator = (max(np.asarray(p.exterior.coords) @ n) + min(np.asarray(q.exterior.coords) @ n)) / 2
            validate_prior_fit = model_candidates is not None and any(objects[k].get('geometry_source') == 'robust_local_shared_physical_line' for k in (i, j)) and abs(pos - old_separator) > max(3, .01 * min(np.ptp(np.asarray(poly.exterior.coords) @ n) for poly in (p, q)))
            if before < threshold * min(p.area, q.area) and gain < max(16, gain_threshold * min(p.area, q.area)) and (not nonconvex) and not validate_prior_fit:
                continue
            if final_frame_gap__foreground_fraction(im, a) < 0.97 or final_frame_gap__foreground_fraction(im, b) < 0.97:
                continue
            if any((z.intersection(others).area - poly.intersection(others).area > max(3, 0.005 * poly.area) for (z, poly) in [(a, p), (b, q)])):
                continue
            for (k, z) in [(i, a), (j, b)]:
                ps[k] = z
                result[k] = dict(objects[k], points=np.round(np.asarray(z.exterior.coords)[:-1], 3).tolist(), bbox=list(z.bounds), box=list(z.bounds), needs_recrop=True, geometry_source='sam3_shared_physical_ownership' if model_candidates is not None else 'robust_local_shared_physical_line')
            acts.append(dict(action='fit_sam3_supported_separator' if model_candidates is not None else 'fit_joint_physical_separator', indexes=[i, j], foreground_loss=loss, foreground_gain=gain, overlap_before=before, **info))
    return (result, acts)

def repair_fragments(im, objects):
    (h, w) = im.shape[:2]
    fg = cv2.morphologyEx((im.max(2) > 12).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    (num, lab, stats, _) = cv2.connectedComponentsWithStats(fg)
    ps = [Polygon(o['points']) for o in objects]
    labels = [int(lab[min(h - 1, max(0, round(p.centroid.y))), min(w - 1, max(0, round(p.centroid.x)))]) for p in ps]
    removed = set()
    added = []
    acts = []
    hint = _scene.rotation_refine__grid_hint(im)
    for (i, p) in enumerate(ps):
        if i in removed or labels[i] == 0:
            continue
        group = [j for (j, q) in enumerate(ps) if labels[j] == labels[i]]
        if len(group) < 8:
            continue
        typical = float(np.median([ps[j].area for j in group]))
        dims = np.median([sorted(cv2.minAreaRect(np.float32(objects[j]['points']))[1]) for j in group], axis=0)
        if not 0.3 * typical < p.area < 0.8 * typical:
            continue
        for j in group:
            if j <= i or j in removed:
                continue
            q = ps[j]
            if not 0.3 * typical < q.area < 0.8 * typical or p.intersection(q).area / min(p.area, q.area) < 0.3:
                continue
            uu = p.union(q)
            unit = uu.convex_hull
            nd = np.array(sorted(cv2.minAreaRect(np.float32(unit.exterior.coords))[1]))
            ratio = nd / dims
            if not 0.8 * typical < unit.area < 1.25 * typical or uu.area / unit.area < 0.94 or np.any(ratio < 0.8) or np.any(ratio > 1.2):
                continue
            pts = np.asarray(unit.exterior.coords)[:-1].tolist()
            if hint:
                (fit, meta) = _scene.rotation_refine__fit_mask_frame(im, pts, hint)
                pp = Polygon(fit)
                if meta.get('applied') and pp.area > 0.95 * unit.area and (pp.area < 1.1 * unit.area) and (final_frame_gap__foreground_fraction(im, pp) > 0.97):
                    pts = fit
                    unit = pp
            if final_frame_gap__foreground_fraction(im, unit) < 0.97:
                continue
            removed.update([i, j])
            added.append(dict(points=pts, bbox=list(unit.bounds), box=list(unit.bounds), new_instance=True, needs_recrop=True, needs_classification=True, classification_status='unclassified', geometry_source='local_full_unit_fragment_ownership'))
            acts.append(dict(action='merge_crossing_fragments_of_one_physical_unit', indexes=[i, j], local_reference_area=typical, dimension_ratios=ratio.tolist()))
            break
    return ([dict(o) for (i, o) in enumerate(objects) if i not in removed] + added, acts)

def repair_load_candidates(im, path, hint, typical):
    data = json.loads(path.read_text())
    (h, w) = im.shape[:2]
    (a0, b0, c0, d0) = data['component_identity']['roi']
    pack = np.load(path.with_suffix('.npz'))
    rows = []
    for r in data['records']:
        f = r['features']
        if r['predicted_iou'] < 0.9 or f['foreground_fraction'] < 0.97 or f['rectangularity'] < 0.82 or (f['solidity'] < 0.9) or (f['area'] < 20):
            continue
        (a, b, c, d) = r['crop_bounds']
        artificial = a <= 1 and a0 > 0 or (b <= 1 and b0 > 0) or (c >= c0 - a0 - 1 and c0 < w) or (d >= d0 - b0 - 1 and d0 < h)
        if artificial:
            continue
        mask = np.unpackbits(pack[f"mask_{r['index']}"])[:np.prod(r['mask_shape'])].reshape(r['mask_shape'])
        pts = recov.mask_polygon(mask, np.array([a + a0, b + b0]), w, h)
        if not pts:
            continue
        raw = Polygon(pts)
        photo = min(raw.bounds[0], raw.bounds[1], w - raw.bounds[2], h - raw.bounds[3]) <= 2
        if raw.area < 20 or raw.area > 1.6 * typical or (not photo and raw.area < 0.45 * typical):
            continue
        if f['aspect'] > 12 or (not photo and (not 1.05 < f['aspect'] < 2.4)):
            continue
        seed = pts if photo else cv2.boxPoints(cv2.minAreaRect(np.float32(pts))).tolist()
        (fit, info) = _scene.rotation_refine__fit_mask_frame(im, seed, hint)
        q = Polygon(fit)
        if not q.is_valid or q.area < 0.8 * raw.area or q.area > 1.4 * raw.area or (final_frame_gap__foreground_fraction(im, q) < 0.96):
            q = raw
            fit = pts
        rows.append(dict(points=fit, p=q, quality=r['predicted_iou'], source=str(path), mask=r['index'], photo=photo))
    return rows

def repair_grid_count(im, roi):
    (a, b, c, d) = roi
    gray = cv2.cvtColor(im[b:d, a:c], cv2.COLOR_BGR2GRAY)
    fg = (im[b:d, a:c].max(2) > 12).astype(np.uint8)
    cnts = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    if not cnts:
        return None
    hull = cv2.convexHull(max(cnts, key=cv2.contourArea))
    q = cv2.approxPolyDP(hull, 0.008 * cv2.arcLength(hull, True), True)[:, 0]
    if len(q) != 4:
        return None
    q = np.array(sorted(q, key=lambda p: p[1]))
    top = sorted(q[:2], key=lambda p: p[0])
    bot = sorted(q[2:], key=lambda p: p[0])
    q = np.float32([top[0], top[1], bot[1], bot[0]])
    ww = int(round((np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])) / 2))
    hh = int(round((np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2))
    mat = cv2.getPerspectiveTransform(q, np.float32([[0, 0], [ww - 1, 0], [ww - 1, hh - 1], [0, hh - 1]]))
    rect = cv2.warpPerspective(gray, mat, (ww, hh))
    counts = []
    for (ax, extent) in [(0, ww), (1, hh)]:
        pr = np.percentile(rect, 20, axis=ax).astype(np.float32)
        pr = cv2.GaussianBlur(pr.reshape(-1, 1), (1, 5), 0.8).ravel()
        (peaks, pv) = find_peaks(pr, prominence=12, distance=6)
        if not len(peaks):
            return None
        peaks = peaks[(pv['prominences'] > max(18, 0.38 * pv['prominences'].max())) & (peaks > 0.08 * extent) & (peaks < 0.92 * extent)]
        if len(peaks) < 3:
            return None
        dif = np.diff(peaks)
        period = float(np.median(dif))
        if dif.max() > 1.2 * period or dif.min() < 0.8 * period:
            return None
        n = round(extent / period)
        if not 2 <= n <= 30 or abs(n * period - extent) > 0.1 * extent:
            return None
        counts.append(n)
    return counts

def repair_adopt(im, old, pool, component_groups):
    import json
    (h, w) = im.shape[:2]
    (current, acts) = repair_local_boundaries(im, old)
    ps = [Polygon(o['points']) for o in current]
    typ = float(np.median([p.area for p in ps]))
    removed = set()
    added = []
    protected = set()
    for (path, cs) in component_groups.items():
        meta = json.loads(Path(path).read_text())
        roi = meta['component_identity']['roi']
        (a, b, c, d) = roi
        if min(a, b, w - c, h - d) == 0:
            continue
        gc = repair_grid_count(im, roi)
        if gc is None:
            continue
        area = sum((q['p'].area for q in cs))
        ids = [i for (i, p) in enumerate(ps) if a < p.centroid.x < c and b < p.centroid.y < d]
        if len(cs) != gc[0] * gc[1] or len(cs) < 8 or (not len(cs) < 0.8 * len(ids)):
            continue
        before = unary_union([ps[i] for i in ids])
        after = unary_union([q['p'] for q in cs])
        cover = before.intersection(after).area / before.area
        if cover < 0.94:
            continue
        removed.update(ids)
        protected.update(ids)
        for cnd in cs:
            q = cnd['p']
            added.append(dict(points=cnd['points'], bbox=list(q.bounds), box=list(q.bounds), geometry_source='component_sam2_physical_period_consensus', needs_recrop=True, needs_classification=True, new_instance=True, classification_status='unclassified'))
        acts.append(dict(action='repartition_component_at_sam2_and_physical_frames', indexes=ids, before=len(ids), after=len(cs), physical_grid=gc, covered_fraction=cover))
    unique = []
    for c in sorted(pool, key=lambda r: r['quality'], reverse=True):
        q = c['p']
        if any((q.intersection(s['p']).area / q.union(s['p']).area > 0.83 for s in unique)):
            continue
        unique.append(c)
    proposals = []
    for cnd in unique:
        q = cnd['p']
        if any((q.intersection(Polygon(o['points'])).area / q.area > 0.5 for o in added)):
            continue
        owners = [i for (i, p) in enumerate(ps) if i not in removed and q.intersection(p).area / p.area > 0.8]
        if not owners:
            uu = unary_union([p for (i, p) in enumerate(ps) if i not in removed] + [Polygon(o['points']) for o in added])
            uncovered = repair_foreground_area(im, q.difference(uu))
            frac = uncovered / max(repair_foreground_area(im, q), 1)
            if cnd['quality'] >= 0.92 and frac > 0.7 and (q.area > 0.03 * typ):
                proposals.append((4 + cnd['quality'], cnd, [], dict(reason='recover_uncovered_sam2_instance', uncovered=uncovered)))
            continue
        union = unary_union([ps[i] for i in owners])
        same = q.intersection(union).area / q.union(union).area
        if len(owners) > 1 and same > 0.65:
            proposals.append((3 + cnd['quality'], cnd, owners, dict(reason='resolve_sam2_unit_ownership', owned_iou=same)))
        elif len(owners) == 1:
            i = owners[0]
            p = ps[i]
            iou = q.intersection(p).area / q.union(p).area
            if iou < 0.55 and (not (cnd['photo'] and q.area > 1.4 * p.area)):
                continue
            proposals.append((cnd['quality'] + iou, cnd, owners, dict(reason='refine_sam2_unit', owned_iou=iou)))
    used = set(removed)
    taken = []
    mapping = {}
    info = {}
    for (_, cnd, owners, ev) in sorted(proposals, key=lambda r: r[0], reverse=True):
        q = cnd['p']
        if any((i in used for i in owners)) or any((q.intersection(v['p']).area / min(q.area, v['p'].area) > 0.07 for (v, _, _) in taken)):
            continue
        used.update(owners)
        taken.append((cnd, owners, ev))
        for i in owners:
            mapping[i] = q
            info[i] = (cnd, owners, ev)
    active = set()
    active_new = []
    for (cnd, owners, ev) in taken:
        q = cnd['p']
        if not owners:
            active_new.append((cnd, owners, ev))
            continue
        before = unary_union([ps[i] for i in owners])
        others = [p for (j, p) in enumerate(ps) if j not in owners and j not in removed]
        over = sum((before.intersection(p).area for p in others))
        gain = repair_foreground_area(im, q.difference(unary_union([p for (j, p) in enumerate(ps) if j not in removed])))
        complexity = any((len(current[i]['points']) > 5 for i in owners))
        if len(owners) > 1 or over > 0.04 * before.area or gain > max(8, 0.02 * before.area) or complexity:
            active.update(owners)
    changed = True
    while changed:
        changed = False
        for i in list(active):
            for (j, p) in enumerate(ps):
                if j in removed or j in active or j not in mapping:
                    continue
                if mapping[i].intersection(p).area > 0.05 * min(mapping[i].area, p.area):
                    active.add(j)
                    changed = True
    kept = []
    selected = []
    for (cnd, owners, ev) in taken:
        if owners and (not any((i in active for i in owners))):
            continue
        selected.append((cnd, owners, ev))
    all_owners = {i for (c, os, e) in selected for i in os}
    accepted = []
    for (cnd, owners, ev) in selected:
        own = unary_union([ps[i] for i in owners])
        rest = unary_union([p for (j, p) in enumerate(ps) if j not in removed and j not in all_owners] + [c['p'] for (c, os, e) in selected if c is not cnd] + [Polygon(o['points']) for o in added])
        entry_loss = repair_foreground_area(im, own.difference(cnd['p'].union(rest)))
        if not owners or entry_loss <= max(3, 0.025 * own.area):
            accepted.append((cnd, owners, ev))
    selected = accepted
    proposal_owners = {i for (c, os, e) in selected for i in os}
    before = unary_union([ps[i] for i in proposal_owners])
    after = unary_union([c['p'] for (c, os, e) in selected])
    others = unary_union([p for (j, p) in enumerate(ps) if j not in removed and j not in proposal_owners] + [Polygon(o['points']) for o in added])
    loss = repair_foreground_area(im, before.difference(after.union(others)))
    if selected:
        acts.append(dict(action='proposal_plan_diagnostic', selected=len(selected), owners=sorted(proposal_owners), loss=loss, reference_area=before.area))
    if selected and loss <= max(4, 0.035 * before.area):
        for (cnd, owners, ev) in selected:
            q = cnd['p']
            removed.update(owners)
            if len(owners) == 1:
                ob = dict(current[owners[0]], points=cnd['points'], bbox=list(q.bounds), box=list(q.bounds), geometry_source='automatic_final_sam2_unit', needs_recrop=True)
            else:
                ob = dict(points=cnd['points'], bbox=list(q.bounds), box=list(q.bounds), geometry_source='automatic_final_sam2_unit', needs_recrop=True, new_instance=True, needs_classification=True, classification_status='unclassified')
            added.append(ob)
            acts.append(dict(action=ev['reason'], indexes=owners, quality=cnd['quality'], source=cnd['source'], mask=cnd['mask'], plan_visible_loss=loss, **{k: v for (k, v) in ev.items() if k != 'reason'}))
    result = [dict(o) for (i, o) in enumerate(current) if i not in removed] + added
    return (result, acts)


def repair_component_candidates(im, path, hint):
    import json, math
    data = json.loads(path.read_text())
    pack = np.load(path.with_suffix('.npz'))
    roi = data['component_identity']['roi']
    (a0, b0, c0, d0) = roi
    (h, w) = im.shape[:2]
    cs = []
    for r in data['records']:
        f = r['features']
        if r['predicted_iou'] < 0.94 or f['foreground_fraction'] < 0.97 or f['rectangularity'] < 0.8 or (f['solidity'] < 0.9) or (f['area'] < 32):
            continue
        (a, b, c, d) = r['crop_bounds']
        mask = np.unpackbits(pack[f"mask_{r['index']}"])[:np.prod(r['mask_shape'])].reshape(r['mask_shape'])
        pts = recov.mask_polygon(mask, np.array([a + a0, b + b0]), w, h)
        if not pts:
            continue
        q = Polygon(pts)
        dims = sorted(cv2.minAreaRect(np.float32(pts))[1])
        aspect = dims[1] / max(dims[0], 0.1)
        if q.area < 24 or aspect > 25:
            continue
        photo = min(q.bounds[0], q.bounds[1], w - q.bounds[2], h - q.bounds[3]) <= 2
        seed = pts if photo else cv2.boxPoints(cv2.minAreaRect(np.float32(pts))).tolist()
        (pp, fit) = _scene.rotation_refine__fit_mask_frame(im, seed, hint)
        qq = Polygon(pp)
        if not qq.is_valid or final_frame_gap__foreground_fraction(im, qq) < 0.96 or qq.area < 0.8 * q.area or (qq.area > 1.4 * q.area):
            qq = q
            pp = pts
        cs.append(dict(points=pp, p=qq, raw_p=q, quality=float(r['predicted_iou']), photo=photo, aspect=aspect, mask=r['index'], component=str(path)))
    unique = []
    for c in sorted(cs, key=lambda c: (c['quality'], c['p'].area), reverse=True):
        if any((0.65 < c['p'].area / o['p'].area < 1.5 and c['p'].intersection(o['p']).area / min(c['p'].area, o['p'].area) > 0.7 for o in unique)):
            continue
        unique.append(c)
    full = [c for c in unique if 1.25 < c['aspect'] < 2.2 and (not c['photo'])]
    if not full:
        full = [c for c in unique if 1.25 < c['aspect'] < 2.2]
    if not full:
        full = [c for c in unique if c['photo'] and c['aspect'] < 10]
    if not full:
        return []
    scores = [sum((abs(math.log(o['p'].area / c['p'].area)) < math.log(1.4) for o in full)) for c in full]
    mode = full[int(np.argmax(scores))]['p'].area
    keep = [c for c in unique if 0.65 * mode < c['p'].area < 1.4 * mode and 1.15 < c['aspect'] < 2.3 or (c['photo'] and 0.012 * mode < c['p'].area < 1.3 * mode)]
    return keep


def repair_model_shared_line(i, j, p, q, hint, candidates):
    """Infer a shared plane from two independent, high-confidence SAM3 masks.

    The old outlines establish adjacency only. They do not set the new edge.
    """
    from shapely.geometry import LineString
    if i not in candidates or j not in candidates or min(p.area, q.area) < 512:
        return None
    left, right = candidates[i], candidates[j]
    if min(left['quality'], right['quality']) < .95:
        return None
    delta = np.asarray(q.centroid.coords[0]) - np.asarray(p.centroid.coords[0])
    angle = np.deg2rad(hint['angle'])
    axes = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
    pa, qa = np.asarray(p.exterior.coords)[:-1], np.asarray(q.exterior.coords)[:-1]
    widths = np.array([min(np.ptp(pa @ n), np.ptp(qa @ n)) for n in axes])
    axis = int(np.argmax(np.abs(axes @ delta) / np.maximum(widths, 1)))
    normal = axes[axis] * (1 if axes[axis] @ delta > 0 else -1)
    tangent = np.array([-normal[1], normal[0]])
    ta, tb = pa @ tangent, qa @ tangent
    lo, hi = max(ta.min(), tb.min()), min(ta.max(), tb.max())
    length = hi - lo
    if length < .6 * min(np.ptp(ta), np.ptp(tb)) or abs(delta @ tangent) > .4 * min(np.ptp(ta), np.ptp(tb)):
        return None
    coordinates = np.linspace(lo + .15 * length, hi - .15 * length, 32)
    positions = []
    for coordinate in coordinates:
        ray = LineString([tangent * coordinate - normal * 4000, tangent * coordinate + normal * 4000])
        a, b = left['polygon'].intersection(ray), right['polygon'].intersection(ray)
        if a.geom_type != 'LineString' or b.geom_type != 'LineString' or a.is_empty or b.is_empty:
            return None
        positions.append((max(np.asarray(a.coords) @ normal) + min(np.asarray(b.coords) @ normal)) / 2)
    slope, intercept = np.polyfit(coordinates, positions, 1)
    residual = float(np.std(np.asarray(positions) - slope * coordinates - intercept))
    if abs(slope) > .15 or residual > 2:
        return None
    plane = normal - slope * tangent
    norm = np.linalg.norm(plane)
    return plane / norm, float(intercept / norm), dict(sam3_quality=[left['quality'], right['quality']], line_residual=residual)


def repair_verified_photo_ownership(image, objects, support):
    """Trim an oversized older owner only where SAM2/SAM3 confirm its neighbor.

    The union of visible instances is preserved. A same-array width reference
    prevents splitting one physical module into arbitrary smaller cells.
    """
    h, w = image.shape[:2]
    fg = cv2.morphologyEx((image.max(2) > 12).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    _, labels = cv2.connectedComponents(fg)
    polygons = [Polygon(o['points']) for o in objects]
    result, actions = list(objects), []
    def component(polygon):
        x, y = polygon.representative_point().coords[0]
        return int(labels[min(h - 1, max(0, round(y))), min(w - 1, max(0, round(x)))])
    for j, evidence in sorted(support.items(), key=lambda item: -item[1]['quality']):
        q = polygons[j]
        if not evidence.get('sam2_photo') or evidence['quality'] < .95:
            continue
        if q.intersection(evidence['polygon']).area / q.union(evidence['polygon']).area < .88:
            continue
        group = component(q)
        if not group:
            continue
        for i, p in enumerate(polygons):
            if i == j or i in support or min(p.area, q.area) < 512:
                continue
            if p.intersection(q).area / min(p.area, q.area) <= .5 or component(p) != group:
                continue
            remainder = p.difference(q)
            if remainder.geom_type != 'Polygon' or not remainder.is_valid or remainder.interiors:
                continue
            if not .5 <= remainder.area / p.area <= .85 or remainder.area / remainder.convex_hull.area < .98:
                continue
            direction = np.asarray(q.centroid.coords[0]) - np.asarray(p.centroid.coords[0])
            length = np.linalg.norm(direction)
            if length < 1:
                continue
            normal = direction / length
            references = []
            for k, peer in enumerate(polygons):
                if k in (i, j) or component(peer) != group:
                    continue
                a, b, c, d = peer.bounds
                if min(a, b, w - c, h - d) <= 2:
                    continue
                references.append(np.ptp(np.asarray(peer.exterior.coords) @ normal))
            if len(references) < 4:
                continue
            typical = float(np.median(references))
            old_width = np.ptp(np.asarray(p.exterior.coords) @ normal)
            new_width = np.ptp(np.asarray(remainder.exterior.coords) @ normal)
            neighbor_width = np.ptp(np.asarray(q.exterior.coords) @ normal)
            if old_width < 1.4 * typical or not .72 * typical <= new_width <= 1.28 * typical or neighbor_width > 1.28 * typical:
                continue
            if final_frame_gap__foreground_fraction(image, remainder) < .97:
                continue
            result[i] = dict(objects[i], points=np.asarray(remainder.exterior.coords)[:-1].tolist(),
                             bbox=list(remainder.bounds), box=list(remainder.bounds), needs_recrop=True,
                             geometry_source='sam3_verified_partial_ownership')
            polygons[i] = remainder
            actions.append(dict(action='resolve_verified_photo_overlap', indexes=[i, j],
                                overlap_removed=p.intersection(q).area, reference_width=typical,
                                width_before=float(old_width), width_after=float(new_width),
                                sam3_quality=evidence['quality'], foreground_loss=0))
    return result, actions
