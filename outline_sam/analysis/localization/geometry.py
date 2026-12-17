"""Consolidated geometry policies; functions retain descriptive source-family prefixes."""
from . import common as _common
from . import legacy as _legacy
from . import scene as _scene
import numpy as np
import cv2 as cv2
from shapely.ops import unary_union as unary_union
import json as json
import csv as csv
from torch.utils.data import Dataset as Dataset
import torch as torch
from torch import nn as nn
from torchvision.models import resnet18 as resnet18
from torchvision.models import ResNet18_Weights as ResNet18_Weights
import random as random
from torch.utils.data import DataLoader as DataLoader
import time as time
from torch.utils.data import WeightedRandomSampler as WeightedRandomSampler
from shapely.geometry import Polygon as Polygon
from shapely.geometry import box as box
from shapely.affinity import translate as translate
from itertools import combinations as combinations
import sys as sys
import collections as collections
import shapely as shapely
_frozen_localization_camera_recovery = _legacy.module('localization_camera_recovery')
_frozen_localization_final_prompt_sam = _legacy.module('localization_final_prompt_sam')
_frozen_localization_instance_resegment = _legacy.module('localization_instance_resegment')
_frozen_localization_inventory_grid2 = _legacy.module('localization_inventory_grid2')
_frozen_localization_late_instance = _legacy.module('localization_late_instance')
_frozen_localization_refine = _legacy.module('localization_refine')
_frozen_localization_round2 = _legacy.module('localization_round2')
_frozen_localization_segmentation_first = _legacy.module('localization_segmentation_first')
_frozen_localization_shape_sam = _legacy.module('localization_shape_sam')
_frozen_sam_auto_fusion = _legacy.module('sam_auto_fusion')

# ============================================================================
# clipped_partial_owner
# ============================================================================
"""Split sub-unit photo fragments that straddle an already represented panel.

The existing large-parent split guard is insufficient when both the source and
the genuine remaining unit are photo clipped. A sustained physical frame and
complete ownership of the discarded side remain mandatory.
"""

def clipped_partial_owner__refine(image, objects, proposals=(), features=None):
    state = features or _scene.audit_refine__inspect(image, objects)
    normal = _frozen_localization_instance_resegment.normal_reference(image, objects, state)
    if normal is None:
        return ([dict(o) for o in objects], [])
    (hint, typical, reference) = normal
    (h, w) = image.shape[:2]
    old = [_scene.tiou__to_poly(o['points']) for o in objects]
    current = list(old)
    actions = []
    angle = np.deg2rad(hint['angle'])
    axes = [np.array([np.cos(angle), np.sin(angle)]), np.array([-np.sin(angle), np.cos(angle)])]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype('float32')
    changed = set()
    for (i, p) in enumerate(old):
        if i in changed or state['objects'][i]['foreground_fraction'] < 0.95 or min(p.bounds[0], p.bounds[1], w - p.bounds[2], h - p.bounds[3]) > 6.51:
            continue
        ratios = _frozen_localization_camera_recovery.scene_dimensions(p, hint) / reference
        for (axis, n) in enumerate(axes):
            if not 0.25 < ratios[axis] <= 1.3 or ratios[1 - axis] > 1.3:
                continue
            extent = np.asarray(p.exterior.coords) @ n
            positions = np.arange(np.ceil(extent.min() + 0.1 * reference[axis]), np.floor(extent.max() - 0.1 * reference[axis]) + 1)
            if not len(positions):
                continue
            (scores, support) = _scene.camera_image_split__band_profile(gray, p, n, positions)
            for k in np.argsort(scores)[::-1]:
                if scores[k] < 0.1:
                    break
                if support[k] < 0.8:
                    continue
                pos = float(positions[k])
                parts = [_scene.shared_seam__half_plane(p, n, pos, less, 4 * max(w, h)) for less in [True, False]]
                if any((q.geom_type != 'Polygon' or q.area < 8 for q in parts)):
                    continue
                peers = [j for (j, r) in enumerate(current) if j != i and r.area >= 0.25 * typical and (state['objects'][j]['foreground_fraction'] >= 0.98) and np.all(_frozen_localization_camera_recovery.scene_dimensions(r, hint) / reference <= 1.3) and _scene.camera_cut__axes_supported(r, hint, _frozen_localization_camera_recovery.scene_dimensions(r, hint) / reference, w, h, tolerance=6.51)]
                if not peers:
                    continue
                represented = unary_union([current[j] for j in peers])
                covered = [q.intersection(represented).area / q.area for q in parts]
                if sum((c >= 0.95 for c in covered)) != 1:
                    continue
                keep = 0 if covered[0] < 0.95 else 1
                q = parts[keep]
                discarded = parts[1 - keep]
                dim = _frozen_localization_camera_recovery.scene_dimensions(q, hint) / reference
                if np.any(dim > 1.3) or not _scene.camera_cut__axes_supported(q, hint, dim, w, h, tolerance=6.51):
                    continue
                if min(q.bounds[0], q.bounds[1], w - q.bounds[2], h - q.bounds[3]) > 6.51:
                    continue
                owners = [j for j in peers if current[j].intersection(discarded).area >= 0.9 * discarded.area]
                if not owners:
                    continue
                (loss, radius) = _scene.visible_loss__visible_loss(image, p, q, [r for (j, r) in enumerate(current) if j != i])
                if loss > max(16, 0.02 * p.area) or radius > 2.5:
                    continue
                if any((q.intersection(r).area > 0.04 * min(q.area, r.area) for (j, r) in enumerate(current) if j != i)):
                    continue
                current[i] = q
                changed.add(i)
                actions.append(dict(action='retain_only_unrepresented_photo_fragment', index=i, owners=owners, represented_piece_coverage=covered, retained_area_fraction=q.area / p.area, cut=dict(normal=n.tolist(), position=pos, band_contrast=float(scores[k]), ray_support=float(support[k])), unexplained_visible_pixels=loss))
                break
            if i in changed:
                break
    result = []
    for (i, o) in enumerate(objects):
        q = current[i]
        if q.equals(old[i]):
            result.append(dict(o))
            continue
        points = np.round(np.asarray(q.exterior.coords)[:-1], 3).tolist()
        q = _scene.tiou__to_poly(points)
        result.append(dict(o, points=points, bbox=list(q.bounds), box=list(q.bounds), geometry_source='photo_clipped_physical_owner_split', needs_recrop=True, needs_classification=True, classification_status='unclassified'))
    return (result, actions)


# ============================================================================
# corner
# ============================================================================
"""Small residual corner refiner; fit G02/G07, tune G10, evaluate remaining sites.

The official detector is frozen and has seen all train sites. This tests whether
a learned refinement transfers across sites, not an independent detector score.
All predictions preserve existing object count and labels. No test data used.
"""
corner__SIZE = 128
corner__FIT = {'G02', 'G07'}
corner__TUNE = {'G10'}
corner__DIR = _frozen_localization_refine.OUT / 'corner'









# ============================================================================
# cross_duplicate
# ============================================================================
"""Remove a shifted duplicate crossing two independently confirmed panels.

The discarded polygon must have no exclusive foreground core and no matching
independent mask. At least two existing physical instances need distinct,
high-confidence independent SAM masks; weak internal edges alone never delete.
"""

def cross_duplicate__refine(image, objects, proposals, features):
    (h, w) = image.shape[:2]
    median = features['median_area']
    hint = features['scene_grid']
    if not median or not hint or hint['confidence'] < 0.8:
        return (objects, [])
    old = [_scene.tiou__to_poly(o['points']) for o in objects]
    candidates = [(c, _scene.tiou__to_poly(c['points'])) for c in proposals if c['quality'] >= 0.94 and c['features']['foreground_fraction'] >= 0.95]
    remove = set()
    actions = []
    for (i, p) in enumerate(old):
        if not max(64, 0.1 * median) <= p.area <= 1.5 * median or features['objects'][i]['foreground_fraction'] < 0.95:
            continue
        before = _frozen_sam_auto_fusion.edge_properties(image, objects[i]['points'], hint)
        if before['edge_evidence'] >= 0.12:
            continue
        overlaps = [j for (j, q) in enumerate(old) if j != i and j not in remove and (p.intersection(q).area >= 0.2 * p.area)]
        if len(overlaps) < 2:
            continue
        others = unary_union([old[j] for j in overlaps])
        covered = p.intersection(others).area / p.area
        if covered < 0.9 or any((p.intersection(q).area / p.union(q).area >= 0.75 for (_, q) in candidates)):
            continue
        supports = []
        for j in overlaps:
            q = old[j]
            matches = [(c, r) for (c, r) in candidates if q.intersection(r).area / q.union(r).area >= 0.8]
            if matches:
                (c, r) = max(matches, key=lambda pair: pair[0]['quality'])
                supports.append((j, c, r))
        if len(supports) < 2 or not any((a[2].intersection(b[2]).area < 0.15 * min(a[2].area, b[2].area) for (n, a) in enumerate(supports) for b in supports[n + 1:])):
            continue
        (a, b, c, d) = p.bounds
        (a, b) = (max(0, int(a) - 2), max(0, int(b) - 2))
        (c, d) = (min(w, int(c) + 3), min(h, int(d) + 3))
        target = np.zeros((d - b, c - a), np.uint8)
        peer = np.zeros_like(target)
        cv2.fillPoly(target, [np.rint(np.asarray(p.exterior.coords) - [a, b]).astype('int32')], 1)
        for j in overlaps:
            cv2.fillPoly(peer, [np.rint(np.asarray(old[j].exterior.coords) - [a, b]).astype('int32')], 1)
        unique = ((target > 0) & (peer == 0) & (image[b:d, a:c].max(2) > 8)).astype('uint8')
        core = cv2.erode(unique, np.ones((5, 5), np.uint8))
        radius = float(cv2.distanceTransform(unique, cv2.DIST_L2, 5).max())
        if radius > max(3.0, 0.041 * np.sqrt(median)):
            continue
        remove.add(i)
        actions.append(dict(action='remove_shifted_cross_instance_duplicate', index=i, covered_fraction=covered, exclusive_foreground_pixels=int(unique.sum()), exclusive_core_pixels=int(core.sum()), exclusive_max_radius=radius, edge=before, confirmed_peers=[dict(index=j, quality=c['quality'], sam_cache=c.get('cache'), sam_index=c.get('index')) for (j, c, _) in supports]))
    return ([dict(o) for (i, o) in enumerate(objects) if i not in remove], actions)


# ============================================================================
# edges
# ============================================================================
"""Learn local edge offsets with three site-disjoint out-of-fold models.

The tiny network sees native-resolution strips around predicted polygon sides,
not a resized whole-panel crop. Fixed 8 epochs; no checkpoint or threshold is
chosen using the fold being predicted. GT is used for training targets only.
"""
edges__DIR = _frozen_localization_round2.OUT / 'edges'
edges__FOLDS = [{'G01', 'G05', 'G10', 'G11', 'G12'}, {'G03', 'G04', 'G06', 'G08', 'G09'}, {'G02', 'G07'}]
edges__HEIGHT = 32
edges__WIDTH = 65
edges__ALPHAS = (0.0, 0.25, 0.5, 1.0)













# ============================================================================
# empty_border
# ============================================================================
"""Remove nearly empty polygons whose few visible pixels are only a rim.

This does not infer a solar-panel class from darkness: a nonempty eroded
interior is required for the test, and actual visible interior pixels veto it.
"""

def empty_border__refine(image, objects, proposals, features):
    (h, w) = image.shape[:2]
    removed = set()
    actions = []
    for (i, o) in enumerate(objects):
        p = _scene.tiou__to_poly(o['points'])
        fraction = features['objects'][i]['foreground_fraction']
        if p.area < 64 or fraction >= 0.15:
            continue
        support = features['objects'][i]
        if support['covered_visible_fraction'] >= 0.95 and support['exclusive_foreground_fraction'] <= 0.005:
            removed.add(i)
            actions.append(dict(action='remove_low_foreground_duplicate_region', index=i, foreground_fraction=fraction, covered_visible_fraction=support['covered_visible_fraction'], exclusive_foreground_fraction=support['exclusive_foreground_fraction']))
            continue
        if fraction >= 0.1:
            continue
        (a, b, c, d) = p.bounds
        (a, b) = (max(0, int(a)), max(0, int(b)))
        (c, d) = (min(w, int(c) + 1), min(h, int(d) + 1))
        mask = np.zeros((d - b + 12, c - a + 12), np.uint8)
        cv2.fillPoly(mask, [np.rint(np.asarray(p.exterior.coords) - [a - 6, b - 6]).astype('int32')], 1)
        interior = cv2.erode(mask, np.ones((11, 11), np.uint8))[6:-6, 6:-6] > 0
        full = mask[6:-6, 6:-6] > 0
        if interior.sum() < max(25, 0.25 * full.sum()):
            continue
        visible = image[b:d, a:c].max(2) > 8
        interior_fraction = float((interior & visible).sum() / interior.sum())
        if interior_fraction <= 0.003:
            removed.add(i)
            actions.append(dict(action='remove_empty_interior_with_visible_rim', index=i, foreground_fraction=fraction, eroded_interior_fraction=interior_fraction, erosion_radius=5))
    return ([dict(o) for (i, o) in enumerate(objects) if i not in removed], actions)


# ============================================================================
# partial_overlap_split
# ============================================================================
"""Separate a coarse box's represented portion from a genuine adjacent unit.

The discarded portion need not be a whole panel: another existing panel owns
it. The retained output must have normal dimensions and visible frame support.
"""

def partial_overlap_split__refine(image, objects, proposals, features):
    normal_state = _frozen_localization_instance_resegment.normal_reference(image, objects, features)
    if normal_state is None:
        return (objects, [])
    (hint, typical, reference) = normal_state
    (h, w) = image.shape[:2]
    old = [_scene.tiou__to_poly(o['points']) for o in objects]
    dims = [_frozen_localization_camera_recovery.scene_dimensions(p, hint) for p in old]
    anchors = [i for (i, p) in enumerate(old) if features['objects'][i]['foreground_fraction'] >= 0.98 and np.all(dims[i] / reference <= 1.3) and _scene.camera_cut__axes_supported(p, hint, dims[i] / reference, w, h, tolerance=6.51)]
    angle = np.deg2rad(hint['angle'])
    axes = [np.array([np.cos(angle), np.sin(angle)]), np.array([-np.sin(angle), np.cos(angle)])]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype('float32')
    current = list(old)
    actions = []
    changed = set()
    for (i, p) in enumerate(old):
        if i in changed or features['objects'][i]['foreground_fraction'] < 0.95:
            continue
        ratios = dims[i] / reference
        for axis in [0, 1]:
            if not 1.3 < ratios[axis] <= 3.2 or ratios[1 - axis] > 1.3:
                continue
            normal = axes[axis]
            extent = np.asarray(p.exterior.coords) @ normal
            positions = np.arange(np.ceil(extent.min() + 0.1 * reference[axis]), np.floor(extent.max() - 0.1 * reference[axis]) + 1)
            if not len(positions):
                continue
            (scores, support) = _scene.camera_image_split__band_profile(gray, p, normal, positions)
            success = False
            for k in np.argsort(scores)[::-1]:
                if scores[k] < 0.1:
                    break
                if support[k] < 0.8:
                    continue
                pos = float(positions[k])
                pieces = [_scene.shared_seam__half_plane(p, normal, pos, keep, 4 * max(w, h)) for keep in [True, False]]
                if any((q.geom_type != 'Polygon' or q.area < 4 for q in pieces)):
                    continue
                represented = unary_union([current[j] for j in anchors if j != i])
                covered = [q.intersection(represented).area / q.area for q in pieces]
                if sum((c >= 0.95 for c in covered)) != 1:
                    continue
                kept = 0 if covered[0] < 0.95 else 1
                q = pieces[kept]
                discarded = pieces[1 - kept]
                dim = _frozen_localization_camera_recovery.scene_dimensions(q, hint) / reference
                if np.any(dim > 1.3) or not _scene.camera_cut__axes_supported(q, hint, dim, w, h, tolerance=6.51):
                    continue
                updates = {}
                valid = True
                for (j, r) in enumerate(current):
                    if j == i or q.intersection(r).area <= 0.01 * min(q.area, r.area):
                        continue
                    if discarded.intersection(r).area < 0.85 * discarded.area:
                        if q.intersection(r).area <= p.intersection(r).area + 0.0001:
                            continue
                        valid = False
                        break
                    if j not in anchors or j in changed:
                        valid = False
                        break
                    adjusted = _scene.shared_seam__half_plane(r, normal, pos, kept != 0, 4 * max(w, h))
                    if adjusted.geom_type != 'Polygon' or not adjusted.is_valid or adjusted.area < 0.65 * r.area:
                        valid = False
                        break
                    adim = _frozen_localization_camera_recovery.scene_dimensions(adjusted, hint) / reference
                    if np.any(adim > 1.3) or not _scene.camera_cut__axes_supported(adjusted, hint, adim, w, h, tolerance=6.51):
                        valid = False
                        break
                    updates[j] = adjusted
                if not valid:
                    continue
                others = [updates.get(j, r) for (j, r) in enumerate(current) if j != i]
                (loss, radius) = _scene.visible_loss__visible_loss(image, p, q, others)
                if loss > max(24, 0.03 * p.area) or radius > 2.5:
                    continue
                current[i] = q
                changed.add(i)
                for (j, r) in updates.items():
                    current[j] = r
                    changed.add(j)
                actions.append(dict(action='remove_represented_portion_of_coarse_parent', index=i, adjusted_peers=sorted(updates), dimension_ratios=ratios.tolist(), represented_piece_coverage=covered, retained_area_fraction=q.area / p.area, unexplained_visible_loss=loss, unexplained_loss_radius=radius, cut=dict(normal=normal.tolist(), position=pos, band_contrast=float(scores[k]), ray_support=float(support[k]))))
                success = True
                break
            if success:
                break
    result = [dict(o) for o in objects]
    for (i, q) in enumerate(current):
        if q.equals(old[i]):
            continue
        points = np.round(np.asarray(q.exterior.coords)[:-1], 3).tolist()
        q = _scene.tiou__to_poly(points)
        result[i] = dict(objects[i], points=points, bbox=list(q.bounds), box=list(q.bounds), geometry_source='visible_frame_partial_overlap_repair', needs_recrop=True, needs_classification=True, classification_status='unclassified')
    return (result, actions)


# ============================================================================
# semantic_consensus
# ============================================================================
"""Confirm foreign foreground with agreeing SAM3 concepts in distinct crops.

Moderate concept scores alone never remove an instance. Agreement, existing
solar ownership, exclusive-pixel preservation and glare protection must hold.
"""

def semantic_consensus__intersection(a, b):
    (ax, ay) = a['origin']
    (bx, by) = b['origin']
    (ah, aw) = a['mask'].shape
    (bh, bw) = b['mask'].shape
    (x0, y0) = (max(ax, bx), max(ay, by))
    (x1, y1) = (min(ax + aw, bx + bw), min(ay + ah, by + bh))
    if x0 >= x1 or y0 >= y1:
        return 0
    return int((a['mask'][y0 - ay:y1 - ay, x0 - ax:x1 - ax] & b['mask'][y0 - by:y1 - by, x0 - bx:x1 - bx]).sum())

def semantic_consensus__paint(target, component, origin=(0, 0)):
    (ox, oy) = origin
    (x, y) = component['origin']
    (hh, ww) = component['mask'].shape
    (h, w) = target.shape
    (a, b, c, d) = (max(x, ox), max(y, oy), min(x + ww, ox + w), min(y + hh, oy + h))
    if a < c and b < d:
        target[b - oy:d - oy, a - ox:c - ox] |= component['mask'][b - y:d - y, a - x:c - x]

def semantic_consensus__refine(image, objects, payload, archive):
    if payload['identity']['modality'] != 'EO' or not payload['records']:
        return ([dict(o) for o in objects], [])
    assert payload['archive_sha256'] == _common.sha(archive)
    normal = _frozen_localization_instance_resegment.normal_reference(image, objects)
    if normal is None:
        return ([dict(o) for o in objects], [])
    (_, typical, _) = normal
    (h, w) = image.shape[:2]
    solar = np.zeros((h, w), bool)
    pool = []
    with np.load(archive, allow_pickle=False) as packed:
        for row in payload['records']:
            if row['quality'] < (0.35 if row['prompt'] == 'solar panel' else 0.45):
                continue
            mask = np.unpackbits(packed[row['mask_name']])[:np.prod(row['mask_shape'])].reshape(row['mask_shape']).astype(bool)
            origin = tuple(row['crop_bounds'][:2])
            if row['prompt'] == 'solar panel':
                semantic_consensus__paint(solar, dict(origin=origin, mask=mask))
                continue
            (count, labels, stats, _) = cv2.connectedComponentsWithStats(mask.astype('uint8'), connectivity=8)
            for (index, (x, y, ww, hh, area)) in enumerate(stats[1:], 1):
                if area < max(16, 0.02 * typical):
                    continue
                component = labels[y:y + hh, x:x + ww] == index
                pool.append(dict(origin=(int(origin[0] + x), int(origin[1] + y)), mask=component, area=int(area), prompt=row['prompt'], quality=row['quality'], crop=tuple(row['crop_bounds'])))
    groups = []
    for component in sorted(pool, key=lambda p: -p['quality']):
        group = None
        for existing in groups:
            if existing[0]['prompt'] != component['prompt']:
                continue
            if any(((common := semantic_consensus__intersection(component, other)) / (component['area'] + other['area'] - common) >= 0.85 for other in existing)):
                group = existing
                break
        if group is None:
            groups.append([component])
        else:
            group.append(component)
    confirmed = []
    for group in groups:
        crops = len({c['crop'] for c in group})
        quality = float(np.mean([c['quality'] for c in group]))
        if crops >= 2 and quality >= 0.5:
            confirmed.append(dict(prompt=group[0]['prompt'], contexts=crops, mean_confidence=quality, components=group))
    if not confirmed:
        return ([dict(o) for o in objects], [])
    polys = [_scene.tiou__to_poly(o['points']) for o in objects]
    remove = set()
    actions = []
    for (i, p) in enumerate(polys):
        if p.area < 64 or min(p.bounds[0], p.bounds[1], w - p.bounds[2], h - p.bounds[3]) <= 6.51:
            continue
        (a, b, c, d) = p.bounds
        (a, b) = (max(0, int(a) - 3), max(0, int(b) - 3))
        (c, d) = (min(w, int(c) + 4), min(h, int(d) + 4))
        target = np.zeros((d - b, c - a), np.uint8)
        claimed = np.zeros_like(target)
        negative = np.zeros_like(target, dtype=bool)
        cv2.fillPoly(target, [np.rint(np.asarray(p.exterior.coords) - [a, b]).astype('int32')], 1)
        for (j, q) in enumerate(polys):
            if i != j and j not in remove and p.intersects(q):
                cv2.fillPoly(claimed, [np.rint(np.asarray(q.exterior.coords) - [a, b]).astype('int32')], 1)
        visible = (target > 0) & (image[b:d, a:c].max(2) > 8)
        count = max(int(visible.sum()), 1)
        positive = solar[b:d, a:c]
        if (visible & positive).sum() / count >= 0.8:
            continue
        used = []
        for group in confirmed:
            candidate = np.zeros_like(negative)
            for component in group['components']:
                semantic_consensus__paint(candidate, component, (a, b))
            if (visible & candidate).sum() >= 0.05 * count:
                negative |= candidate
                used.append({key: group[key] for key in ['prompt', 'contexts', 'mean_confidence']})
        if not used:
            continue
        negative = cv2.dilate(negative.astype('uint8'), np.ones((5, 5), np.uint8)).astype(bool) & ~positive
        fraction = float((visible & negative).sum() / count)
        if fraction < 0.2:
            continue
        claimed = cv2.dilate(claimed, np.ones((3, 3), np.uint8))
        crop = image[b:d, a:c]
        white = (crop.min(2) > 210) & (np.ptp(crop.astype('int16'), axis=2) < 30)
        if (visible & white & (claimed == 0)).sum() > max(16, 0.05 * count):
            continue
        unexplained = (visible & ~negative & (claimed == 0)).astype('uint8')
        radius = float(cv2.distanceTransform(unexplained, cv2.DIST_L2, 5).max())
        if unexplained.sum() > max(8, 0.03 * count) or radius > max(2.5, 0.04 * np.sqrt(typical)):
            continue
        remove.add(i)
        actions.append(dict(action='remove_cross_context_sam3_confirmed_foreign_instance', index=i, solar_visible_coverage=float((visible & positive).sum() / count), negative_visible_coverage=fraction, unrepresented_visible_pixels=int(unexplained.sum()), unrepresented_max_radius=radius, concept_consensus=used))
    return ([dict(o) for (i, o) in enumerate(objects) if i not in remove], actions)


# ============================================================================
# conservative_overlap_seam
# ============================================================================
"""Resolve residual shared-side overlaps using visible bands and peer frames."""

def conservative_overlap_seam__guided_pair(p, q, hint, reference):
    original = _scene.shared_seam__edge_pair(p, q)
    if original is not None:
        return original
    angle = np.deg2rad(hint['angle'])
    axes = [np.array([np.cos(angle), np.sin(angle)]), np.array([-np.sin(angle), np.cos(angle)])]
    delta = np.asarray(q.centroid.coords[0]) - np.asarray(p.centroid.coords[0])
    axis = int(np.argmax([abs(delta @ v) / reference[k] for (k, v) in enumerate(axes)]))
    normal = axes[axis] * (1 if delta @ axes[axis] >= 0 else -1)
    tangent = np.array([-normal[1], normal[0]])
    if abs(delta @ normal) < 0.25 * reference[axis] or abs(delta @ tangent) > 0.35 * reference[1 - axis]:
        return None
    a = np.asarray(p.exterior.coords)
    b = np.asarray(q.exterior.coords)
    pa = a @ normal
    pb = b @ normal
    ta = a @ tangent
    tb = b @ tangent
    if min(ta.max(), tb.max()) - max(ta.min(), tb.min()) < 0.6 * min(np.ptp(ta), np.ptp(tb)):
        return None
    thickness = float(pa.max() - pb.min())
    if not 0.5 <= thickness <= 0.35 * reference[axis]:
        return None
    return (normal, float((pa.max() + pb.min()) / 2), thickness)

def conservative_overlap_seam__refine(image, objects, proposals, features):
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
            pair = conservative_overlap_seam__guided_pair(p, q, hint, reference)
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
            actions.append(dict(action='clip_overlap_at_peer_supported_visible_frame', indexes=[i, j], input_overlap_fraction=overlap, scene_direction_guidance=_scene.shared_seam__edge_pair(p, q) is None, overlap_thickness=thickness, band_contrast=float(scores[k]), ray_support=float(support[k]), peer_panels=count, retained_fractions=[a.area / p.area, b.area / q.area]))
    result = [dict(o) for o in objects]
    for (i, p) in enumerate(current):
        if p.equals(old[i]):
            continue
        points = np.round(np.asarray(p.exterior.coords)[:-1], 3).tolist()
        q = _scene.tiou__to_poly(points)
        result[i] = dict(objects[i], points=points, bbox=list(q.bounds), box=list(q.bounds), geometry_source='peer_supported_image_overlap_seam', needs_recrop=True)
    return (result, actions)


# ============================================================================
# final_cleanup
# ============================================================================
"""Final deterministic ownership checks using pixels and saved SAM3 masks."""
final_cleanup__SOURCES = ['localization_final_cleanup.py', 'localization_final_cleanup_apply.py', 'localization_partial_overlap_split.py', 'localization_supported_overlap_seam_v2.py', 'localization_camera_ownership.py', 'localization_semantic_consensus.py', 'localization_visible_loss.py', 'localization_instance_resegment.py', 'localization_camera_cut.py', 'localization_camera_image_split.py', 'localization_shared_seam.py', 'localization_audit_refine.py']

def final_cleanup__refine(image, objects, semantic_payload, semantic_archive):
    current = [dict(o) for o in objects]
    state = _scene.audit_refine__inspect(image, current)
    actions = []
    for (name, operation) in [('interior_partial_duplicate', partial_overlap_split__refine), ('scene_guided_shared_frame', conservative_overlap_seam__refine), ('deep_camera_unit_ownership', _scene.camera_ownership__refine)]:
        (current, rows) = operation(image, current, [], state)
        actions.extend((dict(row, stage=name) for row in rows))
        if rows:
            state = _scene.audit_refine__inspect(image, current)
    (current, rows) = semantic_consensus__refine(image, current, semantic_payload, semantic_archive)
    actions.extend((dict(row, stage='cross_context_sam3_background_confirmation') for row in rows))
    return (current, actions)


# ============================================================================
# paired_frame_gap
# ============================================================================
"""Close small facing-mask gaps only at a visible continuous physical frame.

Both units expand to the same measured seam; black collage/photo gaps remain
unfilled. This never shrinks an existing unit or divides a cell into instances.
"""

def paired_frame_gap__foreground_fraction(image, poly):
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

def paired_frame_gap__refine(image, objects, proposals=(), features=None):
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
        if state['objects'][i]['foreground_fraction'] < 0.98 or not np.all((dims[i] > 0.8) & (dims[i] < 1.2)):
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
            (width, height) = (reference[axis], reference[1 - axis])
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
            if gap.min() < 0.25 or gap.mean() < 3.0 or gap.max() > min(12, 0.12 * width):
                continue
            slope = (a['slope'] + b['slope']) / 2
            intercept = (a['intercept'] + b['intercept']) / 2
            nn = n - slope * t
            norm = np.linalg.norm(nn)
            nn /= norm
            hull = unary_union([ps[a['i']], ps[b['i']]]).convex_hull
            for offset in [-2.0, -1.0, 0.0, 1.0, 2.0]:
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
                    if movement.min() < 0.05 or movement.mean() < 1.2 or movement.max() > min(8, 0.08 * width):
                        valid = False
                        break
                    q = Polygon(pp)
                    if not q.is_valid or ps[edge['i']].intersection(q).area < 0.999 * ps[edge['i']].area:
                        valid = False
                        break
                    if paired_frame_gap__foreground_fraction(image, q.difference(ps[edge['i']].buffer(0.2))) < 0.99:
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
        if any((i in used for i in ids)):
            continue
        if any((q.intersection(p).area - ps[i].intersection(p).area > 0.01 * min(q.area, p.area) for (q, i) in zip(changed, ids) for (j, p) in enumerate(current) if j not in ids)):
            continue
        for (i, q) in zip(ids, changed):
            current[i] = q
        used.update(ids)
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
# trial_peer_consensus
# ============================================================================
"""Resolve overlapping owners using at least three consistent physical peers.

Weak IR seams can disappear thermally. This fallback requires deterministic
RANSAC/Huber agreement of complete peer boards, unchanged visible union, and
plausible retained units. It partitions existing overlap and never adds a box.
"""



# ============================================================================
# shared_peer_frame
# ============================================================================
"""Move an incorrect common side to a stronger peer-supported physical frame.

Unlike an overlap-only clip, this can expand one owner while shrinking the
other. Three complete peer panels and stronger image band evidence are required.
Visible union and existing instance count are protected. No annotations or IDs.
"""



# ============================================================================
# fragment_ownership
# ============================================================================
"""Use independent SAM2 ownership for duplicate cuts and tiny frame fragments.

Long genuine photo slivers remain distinct. A mostly-background, sub-unit corner
may be part of a normal owner; two highly overlapping clipped fragments may be
one physical cut. Both decisions require a matching raw mask. At most 64 visible
pixels from a mostly-background image-component artifact may be discarded;
substantive panel coverage and genuine long photo cuts remain protected.
"""




# ============================================================================
# final_prompt_policy
# ============================================================================
"""Interpret raw SAM2 negatives with cross-prompt agreement for photo cuts.

The raw generator and its source identity remain unchanged. Lower-score masks
require agreement between box and point-only prompts and normal unit scale.
"""

def final_prompt_policy__adopt(image, objects, payload, archive):
    assert payload['archive_sha256'] == _frozen_localization_final_prompt_sam.sha(archive)
    normal = _frozen_localization_final_prompt_sam.normal_reference(image, objects)
    if normal is None:
        return ([dict(o) for o in objects], [])
    (hint, typical, reference) = normal
    (h, w) = image.shape[:2]
    pool = []
    with _frozen_localization_final_prompt_sam.np.load(archive) as raw:
        for r in payload['records']:
            if r['quality'] < 0.8:
                continue
            (a, b, c, d) = r['crop_bounds']
            (x0, y0, x1, y1) = r['encoding_bounds']
            if x0 > 0 and a <= x0 + 1 or (y0 > 0 and b <= y0 + 1) or (x1 < w and c >= x1 - 1) or (y1 < h and d >= y1 - 1):
                continue
            mask = _frozen_localization_final_prompt_sam.np.unpackbits(raw[f"mask_{r['index']}"], count=int(_frozen_localization_final_prompt_sam.np.prod(r['mask_shape']))).reshape(r['mask_shape']).astype('uint8')
            pts = _frozen_localization_final_prompt_sam.mask_polygon(mask, _frozen_localization_final_prompt_sam.np.array([a, b]), w, h)
            if pts is None:
                continue
            pool.append(dict(r, points=pts, features=_frozen_localization_final_prompt_sam.mask_features(mask, image, (a, b))))
    result = [dict(o) for o in objects]
    actions = []
    used = set()
    options = {}
    ps = [_frozen_localization_final_prompt_sam.to_poly(o['points']) for o in objects]
    for c in pool:
        i = payload['identity']['routes'][c['route']]['indexes'][0]
        p = ps[i]
        q = _frozen_localization_final_prompt_sam.to_poly(c['points'])
        f = c['features']
        photo = min(p.bounds[0], p.bounds[1], w - p.bounds[2], h - p.bounds[3]) <= 6.51
        ratios = _frozen_localization_final_prompt_sam.scene_dimensions(q, hint) / reference
        if c['quality'] < 0.94:
            if not photo or c['quality'] < 0.82:
                continue
            agree = [z for z in pool if z['route'] == c['route'] and z['prompt_kind'] != c['prompt_kind'] and (z['quality'] >= 0.8) and (q.intersection(_frozen_localization_final_prompt_sam.to_poly(z['points'])).area / q.union(_frozen_localization_final_prompt_sam.to_poly(z['points'])).area >= 0.9)]
            if not agree:
                continue
        if f['foreground_fraction'] < 0.98 or f['solidity'] < 0.94 or f['rectangularity'] < (0.65 if photo else 0.85):
            continue
        if ratios.max() < 0.5 or _frozen_localization_final_prompt_sam.np.any(ratios > 1.25) or (not _frozen_localization_final_prompt_sam.axes_supported(q, hint, ratios, w, h, 6.51)):
            continue
        if _frozen_localization_final_prompt_sam.side_error(q, hint, w, h) > (12 if photo else 6):
            continue
        if not 0.65 <= q.area / p.area <= (1.7 if photo else 1.5) or q.intersection(p).area / q.union(p).area < 0.55:
            continue
        options.setdefault(i, []).append((c, q))
    pair_choices = []
    ids = sorted(options)
    for (at, i) in enumerate(ids):
        for j in ids[at + 1:]:
            if ps[i].distance(ps[j]) > max(4, 0.04 * min(reference)):
                continue
            before = ps[i].union(ps[j])
            others = [p for (k, p) in enumerate(ps) if k not in [i, j]]
            for (a, qa) in options[i]:
                for (b, qb) in options[j]:
                    if min(a['quality'], b['quality']) < 0.94 and max(a['quality'], b['quality']) < 0.94:
                        continue
                    if qa.intersection(qb).area > 0.04 * min(qa.area, qb.area):
                        continue
                    after = qa.union(qb)
                    if not 1.03 <= after.area / before.area <= 1.5:
                        continue
                    if any((q.intersection(r).area > 0.04 * min(q.area, r.area) for q in [qa, qb] for r in others)):
                        continue
                    if _frozen_localization_final_prompt_sam.foreground_fraction(image, after.difference(before.buffer(1))) < 0.98:
                        continue
                    (loss, radius) = _frozen_localization_final_prompt_sam.visible_loss(image, before, after, others)
                    if loss > max(16, 0.02 * before.area) or radius > 2.5:
                        continue
                    pair_choices.append((a['quality'] + b['quality'], i, j, a, qa, b, qb, loss, radius))
    for (_, i, j, a, qa, b, qb, loss, radius) in sorted(pair_choices, key=lambda x: -x[0]):
        if i in used or j in used:
            continue
        current = [_frozen_localization_final_prompt_sam.to_poly(o['points']) for o in result]
        if any((q.intersection(r).area > 0.04 * min(q.area, r.area) for q in [qa, qb] for (k, r) in enumerate(current) if k not in [i, j])):
            continue
        for (index, c, q) in [(i, a, qa), (j, b, qb)]:
            result[index] = dict(result[index], points=c['points'], bbox=list(q.bounds), box=list(q.bounds), needs_recrop=True, geometry_source='joint_consistent_positive_negative_sam2')
        used.update([i, j])
        actions.append(dict(action='jointly_recover_adjacent_units_from_consistent_sam2', indexes=[i, j], qualities=[a['quality'], b['quality']], candidates=[a['index'], b['index']], unexplained_visible_pixels=loss, unexplained_max_radius=radius))
    for iteration in range(2):
        for c in sorted(pool, key=lambda x: -x['quality']):
            i = payload['identity']['routes'][c['route']]['indexes'][0]
            if i in used:
                continue
            p = _frozen_localization_final_prompt_sam.to_poly(result[i]['points'])
            q = _frozen_localization_final_prompt_sam.to_poly(c['points'])
            f = c['features']
            ratios = _frozen_localization_final_prompt_sam.scene_dimensions(q, hint) / reference
            photo = min(p.bounds[0], p.bounds[1], w - p.bounds[2], h - p.bounds[3]) <= 6.51
            agreement = []
            if c['quality'] < 0.94:
                if not photo or c['quality'] < 0.82 or _frozen_localization_final_prompt_sam.np.any(ratios > 1.15):
                    continue
                agreement = [z for z in pool if z['route'] == c['route'] and z['prompt_kind'] != c['prompt_kind'] and (z['quality'] >= 0.8) and (q.intersection(_frozen_localization_final_prompt_sam.to_poly(z['points'])).area / q.union(_frozen_localization_final_prompt_sam.to_poly(z['points'])).area >= 0.9)]
                if not agreement:
                    continue
            if f['foreground_fraction'] < 0.98 or f['solidity'] < 0.95 or f['rectangularity'] < (0.8 if photo else 0.85):
                continue
            if ratios.max() < 0.5 or _frozen_localization_final_prompt_sam.np.any(ratios > 1.25) or (not _frozen_localization_final_prompt_sam.axes_supported(q, hint, ratios, w, h, 6.51)):
                continue
            if _frozen_localization_final_prompt_sam.side_error(q, hint, w, h) > (12 if photo else 6):
                continue
            if not (1.08 if c['quality'] < 0.94 else 1.03) <= q.area / p.area <= (1.7 if photo else 1.5) or q.intersection(p).area < 0.94 * p.area:
                continue
            if _frozen_localization_final_prompt_sam.foreground_fraction(image, q.difference(p.buffer(1))) < 0.97:
                continue
            if _frozen_localization_final_prompt_sam.protect_glare(image, result[i]['points'], c['points'])[1]['rejected']:
                continue
            ps = [_frozen_localization_final_prompt_sam.to_poly(o['points']) for o in result]
            others = [r for (j, r) in enumerate(ps) if j != i]
            if any((q.intersection(r).area > 0.15 * min(q.area, r.area) for r in others)):
                continue
            temporary = [dict(o) for o in result]
            temporary[i] = dict(result[i], points=c['points'], bbox=list(q.bounds), box=list(q.bounds), needs_recrop=True, geometry_source='image_residual_positive_and_peer_negative_sam2')
            (temporary, parts) = _frozen_localization_final_prompt_sam.partition(image, temporary)
            after = [_frozen_localization_final_prompt_sam.to_poly(o['points']) for o in temporary]
            target = after[i]
            if target.area < 1.02 * p.area or any((target.intersection(r).area > 0.04 * min(target.area, r.area) for (j, r) in enumerate(after) if j != i)):
                continue
            (loss, radius) = _frozen_localization_final_prompt_sam.visible_loss(image, p, target, [r for (j, r) in enumerate(after) if j != i])
            if loss > max(16, 0.02 * p.area) or radius > 2.5:
                continue
            result = temporary
            used.add(i)
            actions.append(dict(action='recover_visible_strip_from_consistent_positive_negative_sam2', index=i, quality=c['quality'], candidate=c['index'], cross_prompt_agreement=len(agreement), area_ratio=target.area / p.area, unexplained_visible_pixels=loss, unexplained_max_radius=radius, neighbor_partitions=parts))
    return (result, actions)


# ============================================================================
# foreground_outer_clip
# ============================================================================
"""Clip substantial outer black wedges while retaining all visible foreground."""

def foreground_outer_clip__refine(image, objects, proposals=(), features=None):
    (h, w) = image.shape[:2]
    result = []
    actions = []
    for (i, o) in enumerate(objects):
        p = _scene.tiou__to_poly(o['points'])
        (a, b, c, d) = p.bounds
        (a, b) = (max(0, int(a) - 2), max(0, int(b) - 2))
        (c, d) = (min(w, int(c) + 3), min(h, int(d) + 3))
        inside = np.zeros((d - b, c - a), np.uint8)
        cv2.fillPoly(inside, [np.rint(np.asarray(p.exterior.coords) - [a, b]).astype('int32')], 1)
        foreground = (image[b:d, a:c].max(2) > 8) & (inside > 0)
        black = ((inside > 0) & ~foreground).astype('uint8')
        if black.sum() < max(32, 0.003 * p.area) or cv2.distanceTransform(black, cv2.DIST_L2, 5).max() < 3:
            result.append(dict(o))
            continue
        (yy, xx) = np.where(foreground)
        if len(xx) < 16:
            result.append(dict(o))
            continue
        hull = cv2.convexHull(np.stack([xx, yy], 1).astype('int32'))
        hull = cv2.approxPolyDP(hull, max(0.5, 0.002 * np.sqrt(max(p.area, 1))), True).reshape(-1, 2).astype(float) + [a + 0.5, b + 0.5]
        for (axis, edge) in [(0, 0), (0, w), (1, 0), (1, h)]:
            hull[np.abs(hull[:, axis] - edge) <= 0.51, axis] = edge
        q = _scene.tiou__to_poly(hull.tolist())
        if q is None or not q.is_valid:
            result.append(dict(o))
            continue
        q = p.intersection(q)
        if q.geom_type != 'Polygon' or not q.is_valid or (not 0.85 * p.area < q.area < 0.997 * p.area):
            result.append(dict(o))
            continue
        (loss, radius) = _scene.visible_loss__visible_loss(image, p, q, [])
        if loss > max(8, 0.001 * p.area) or radius > 1:
            result.append(dict(o))
            continue
        points = np.round(np.asarray(q.exterior.coords)[:-1], 3).tolist()
        q = _scene.tiou__to_poly(points)
        result.append(dict(o, points=points, bbox=list(q.bounds), box=list(q.bounds), geometry_source='visible_foreground_outer_black_clip', needs_recrop=True))
        actions.append(dict(action='clip_outer_black_wedge_without_visible_loss', index=i, removed_fraction=1 - q.area / p.area, unexplained_visible_pixels=loss, unexplained_max_radius=radius))
    return (result, actions)


# ============================================================================
# fusion
# ============================================================================
"""Scan, run and evaluate independent-SAM fusion without changing prior outputs."""


def fusion__no_gt(event, args):
    if event != 'open' or not isinstance(args[0], (str, bytes)):
        return
    name = str(args[0]).replace('\\', '/')
    if '/data/train/' in name and '/label/' in name or name.endswith('/gt.json') or '_per_gt.csv' in name:
        raise RuntimeError('Fusion inference may not read GT: ' + name)



# ============================================================================
# gate
# ============================================================================
"""Choose an automatic method per modality and predicted panel size.

Only G02/G07/G10 calibration labels select the rules. Input features at
inference are modality and sqrt(predicted polygon area), never GT size.
"""
gate__EDGES = (32.0, 64.0, 128.0)
gate__MINIMUM = 50




# ============================================================================
# joint_repair
# ============================================================================
"""Jointly replace seam-conflicting polygons with independent SAM instances.

Testing one replacement against unchanged, already-wrong neighbours can reject
all correct proposals. Dependency closure evaluates those neighbours together.
No image IDs, GT, classes or reasons are used.
"""

def joint_repair__complex_outline(p, width, height):
    points = np.asarray(p.simplify(max(1.5, np.sqrt(p.area) * 0.01), preserve_topology=True).exterior.coords)[:-1]
    camera = sum((_frozen_localization_shape_sam.is_frame(a, b, width, height, 2.0) is not None for (a, b) in zip(points, np.roll(points, -1, axis=0))))
    return len(points) > 4 + camera

def joint_repair__refine(image, objects, proposals, features):
    hint = features['scene_grid']
    median = features['median_area']
    (h, w) = image.shape[:2]
    if not hint or hint['confidence'] < 0.8 or (not median):
        return (objects, [])
    old = [_scene.tiou__to_poly(o['points']) for o in objects]
    before = [_frozen_sam_auto_fusion.edge_properties(image, o['points'], hint) for o in objects]
    refs = [_scene.audit_refine__major_axis(p)[1:] for (i, p) in enumerate(old) if 0.85 * median <= p.area <= 1.15 * median and features['objects'][i]['foreground_fraction'] >= 0.95]
    reference = np.median(refs, axis=0) if len(refs) >= 4 else None
    independent = []
    for (j, c) in enumerate(proposals):
        if c['quality'] < 0.94 or c['features']['foreground_fraction'] < 0.95:
            continue
        q = _scene.tiou__to_poly(c['points'])
        edge = _frozen_sam_auto_fusion.edge_properties(image, c['points'], hint)
        if edge['angle_error'] > 4 or edge['edge_evidence'] < 0.1:
            continue
        if reference is not None and min(q.bounds[0], q.bounds[1], w - q.bounds[2], h - q.bounds[3]) > 2:
            ratio = np.asarray(_scene.audit_refine__major_axis(q)[1:]) / reference
            if np.any(ratio < 0.75) or np.any(ratio > 1.25):
                continue
        independent.append((j, c, q, edge))
    options = {}
    seeds = []
    for (i, p) in enumerate(old):
        if p.area < 256 or features['objects'][i]['foreground_fraction'] < 0.9:
            continue
        conflict = any((0.08 <= p.intersection(q).area / min(p.area, q.area) < 0.8 for (k, q) in enumerate(old) if k != i and p.intersects(q)))
        complex_conflict = joint_repair__complex_outline(p, w, h) and any((0.04 <= p.intersection(q).area / min(p.area, q.area) < 0.8 for (k, q) in enumerate(old) if k != i and p.intersects(q)))
        angle_seed = features['objects'][i]['grid_mismatch'] >= 0.12 or before[i]['angle_error'] >= 4
        seed = angle_seed or complex_conflict or (before[i]['edge_evidence'] <= 0.06 and conflict)
        choices = []
        for (j, c, q, edge) in independent:
            overlap = p.intersection(q).area / p.union(q).area
            gain = edge['edge_evidence'] - before[i]['edge_evidence']
            angle_gain = before[i]['angle_error'] - edge['angle_error']
            if overlap < 0.7 or not 0.75 <= q.area / p.area <= 1.25:
                continue
            if gain < (-0.01 if not seed else 0.02) or angle_gain < (1.0 if angle_seed else -1.0):
                continue
            if seed and (not angle_seed) and (not complex_conflict) and (gain < 0.15):
                continue
            if _scene.glare_guard__protect_glare(image, objects[i]['points'], c['points'])[1]['rejected']:
                continue
            merit = gain + 0.02 * angle_gain + 0.01 * c['quality']
            choices.append(dict(proposal=j, polygon=q, points=c['points'], quality=c['quality'], merit=merit, edge=edge, overlap=overlap))
        if choices:
            options[i] = sorted(choices, key=lambda r: r['merit'], reverse=True)
            if seed:
                seeds.append(i)
    current = list(old)
    selected = {}
    actions = []
    for seed in sorted(seeds, key=lambda i: options[i][0]['merit'], reverse=True):
        if seed in selected:
            continue
        accepted = None
        for initial in options[seed]:
            trial = {seed: initial}
            todo = [seed]
            valid = True
            while todo and valid:
                i = todo.pop()
                q = trial[i]['polygon']
                for (j, r) in enumerate(current):
                    if i == j:
                        continue
                    other = trial[j]['polygon'] if j in trial else r
                    allowed = current[i].intersection(r).area + 0.02 * min(q.area, other.area)
                    if q.intersection(other).area <= allowed:
                        continue
                    if j in trial or j in selected or j not in options:
                        valid = False
                        break
                    compatible = [c for c in options[j] if q.intersection(c['polygon']).area <= current[i].intersection(r).area + 0.02 * min(q.area, c['polygon'].area)]
                    if not compatible:
                        valid = False
                        break
                    trial[j] = compatible[0]
                    todo.append(j)
            if not valid:
                continue
            indexes = set(trial)
            new = [trial[i]['polygon'] if i in trial else p for (i, p) in enumerate(current)]
            pairs = [(i, j) for i in range(len(old)) for j in range(i + 1, len(old)) if i in indexes or j in indexes]
            a = sum((current[i].intersection(current[j]).area for (i, j) in pairs))
            b = sum((new[i].intersection(new[j]).area for (i, j) in pairs))
            if b > a + 0.002 * sum((new[i].area for i in indexes)):
                continue
            accepted = (trial, a, b)
            break
        if accepted is None:
            continue
        (trial, a, b) = accepted
        for (i, c) in trial.items():
            current[i] = c['polygon']
            selected[i] = c
        actions.append(dict(action='repair_joint_seams', seed=seed, indexes=sorted(trial), old_overlap_area=a, new_overlap_area=b, replacements=[dict(index=i, proposal=c['proposal'], model_quality=c['quality'], iou_to_input=c['overlap'], before=before[i], after=c['edge']) for (i, c) in sorted(trial.items())]))
    result = [dict(o, points=selected[i]['points'], bbox=list(current[i].bounds), geometry_source='joint_independent_sam_seams', needs_recrop=True) if i in selected else dict(o) for (i, o) in enumerate(objects)]
    return (result, actions)


# ============================================================================
# instance_cleanup
# ============================================================================
"""Remove fully represented interior fragments using complete peer geometry."""

def instance_cleanup__refine(image, objects, features):
    (h, w) = image.shape[:2]
    median = features['median_area']
    old = [_scene.tiou__to_poly(o['points']) for o in objects]
    anchors = [i for (i, p) in enumerate(old) if 0.85 * median <= p.area <= 1.15 * median and features['objects'][i]['foreground_fraction'] >= 0.95 and (not joint_repair__complex_outline(p, w, h))]
    if len(anchors) < 4:
        return (objects, [])
    reference = np.median([_scene.audit_refine__major_axis(old[i])[1:] for i in anchors], axis=0)
    full = []
    for (i, p) in enumerate(old):
        ratio = np.asarray(_scene.audit_refine__major_axis(p)[1:]) / np.maximum(reference, 1.0)
        if 0.75 * median <= p.area <= 1.35 * median and np.all(ratio >= 0.8) and np.all(ratio <= 1.2) and (features['objects'][i]['foreground_fraction'] >= 0.95) and (not joint_repair__complex_outline(p, w, h)):
            full.append(i)
    removed = set()
    actions = []
    for (i, p) in enumerate(old):
        r = features['objects'][i]
        if not 1 <= p.area <= 0.65 * median or min(p.bounds[0], p.bounds[1], w - p.bounds[2], h - p.bounds[3]) <= 3 or r['covered_visible_fraction'] < 0.98:
            continue
        parents = [j for j in full if j != i and old[j].area >= 1.4 * p.area and (p.intersection(old[j]).area / p.area >= 0.98)]
        if parents and r['foreground_fraction'] >= 0.95:
            removed.add(i)
            actions.append(dict(action='remove_confirmed_interior_fragment', index=i, parent_indexes=parents, reference_dimensions=reference.tolist(), evidence=r))
        elif p.area <= 0.1 * median and r['foreground_fraction'] < 0.1 and (r['covered_visible_fraction'] >= 0.99):
            removed.add(i)
            actions.append(dict(action='remove_redundant_background_sliver', index=i, evidence=r))
    camera = [i for (i, p) in enumerate(old) if i not in removed and p.area < 0.75 * median and (min(p.bounds[0], p.bounds[1], w - p.bounds[2], h - p.bounds[3]) <= 2) and (features['objects'][i]['foreground_fraction'] >= 0.95) and np.all(np.asarray(_scene.audit_refine__major_axis(p)[1:]) / np.maximum(reference, 1.0) <= 1.2) and (not joint_repair__complex_outline(p, w, h))]
    for (i, p) in enumerate(old):
        r = features['objects'][i]
        if p.area < 1.65 * median or r['covered_visible_fraction'] < 0.98:
            continue
        children = [j for j in full if j != i and old[j].intersection(p).area / old[j].area >= 0.25]
        if len(children) < 2:
            continue
        supported = [j for j in full + camera if j != i and old[j].intersects(p)]
        coverage = p.intersection(unary_union([old[j] for j in supported])).area / p.area
        if coverage >= 0.98:
            removed.add(i)
            actions.append(dict(action='remove_redundant_coarse_group', index=i, child_indexes=supported, final_polygon_coverage=float(coverage), evidence=r))
    return ([dict(o) for (i, o) in enumerate(objects) if i not in removed], actions)


# ============================================================================
# seam_repair
# ============================================================================
"""Repair image-supported seam displacement after the frozen geometry ensemble.

No IDs, annotations, classes or reasons enter selection. Both the old and new
polygons must describe the same instance. Independent SAM masks supply the
proposal; native image contrast supplies the decision.
"""


def seam_repair__remove_bridges(image, objects, proposals, features):
    """Delete only redundant background bridges supported by full SAM peers."""
    from . import scene as _lazy_scene
    mismatch = _lazy_scene.tail_refine__mismatch
    pp = [_scene.tiou__to_poly(o['points']) for o in objects]
    qq = [_scene.tiou__to_poly(c['points']) for c in proposals]
    removed = set()
    actions = []
    (h, w) = image.shape[:2]
    for i in features['background_bridges']:
        p = pp[i]
        stats = features['objects'][i]
        supported = []
        aligned = []
        distinct = any((c['quality'] >= 0.9 and p.intersection(q).area / p.union(q).area >= 0.65 and (mismatch(c['points'], features['scene_grid'], w, h) < 0.15) for (c, q) in zip(proposals, qq)))
        for peer in stats['peers']:
            j = peer['index']
            q = pp[j]
            r = features['objects'][j]
            if r['foreground_fraction'] >= 0.9 and r['grid_mismatch'] <= 0.15:
                aligned.append(j)
            if any((c['quality'] >= 0.9 and q.intersection(rq).area / q.union(rq).area >= 0.75 for (c, rq) in zip(proposals, qq))):
                supported.append(j)
        if not distinct and len(aligned) >= 2 and supported:
            removed.add(i)
            actions.append(dict(action='remove_background_bridge', index=i, evidence=stats, sam_supported_peers=supported))
    return ([dict(o) for (i, o) in enumerate(objects) if i not in removed], actions)


# ============================================================================
# inventory_policy
# ============================================================================
"""Combine independent segmentation, semantic exclusions and image seams."""

def inventory_policy__refine(image, objects, proposals, features=None, semantic=None):
    features = features or _scene.audit_refine__inspect(image, objects)
    (current, trace) = _scene.audit_refine__refine(image, objects, proposals, features, semantic, grid_refiner=_frozen_localization_inventory_grid2.refine)
    actions = [dict(a, stage='audit') for a in trace['actions']]
    negative = [_scene.tiou__to_poly(objects[a['index']]['points']) for a in trace['actions'] if a['action'] in ['remove_semantic_background', 'remove_cross_array_platform']]
    pp = [c for c in proposals if not any((_scene.tiou__to_poly(c['points']).intersection(p).area / min(_scene.tiou__to_poly(c['points']).area, p.area) >= 0.65 for p in negative))]
    stages = [('independent_instances', _frozen_localization_segmentation_first.refine), ('joint_seams', joint_repair__refine), ('interior_cleanup', instance_cleanup__refine), ('image_grid', _frozen_localization_inventory_grid2.refine), ('background_bridges', seam_repair__remove_bridges), ('single_side_conflicts', _scene.side_repair__refine)]
    for (name, function) in stages:
        state = _scene.audit_refine__inspect(image, current)
        (current, rows) = function(image, current, state) if name in ['interior_cleanup', 'image_grid'] else function(image, current, pp, state)
        actions.extend((dict(r, stage=name) for r in rows))
    current = [dict(o, bbox=list(_scene.tiou__to_poly(o['points']).bounds)) for o in current]
    return (current, dict(before=len(objects), after=len(current), actions=actions, semantic_veto_candidates=len(proposals) - len(pp)))


# ============================================================================
# inventory_route
# ============================================================================
"""Image-only routing for independent foreground-tiled SAM inventories."""

def inventory_route__route(image, objects, features):
    (h, w) = image.shape[:2]
    median = features['median_area']
    complex_indexes = [i for (i, o) in enumerate(objects) if joint_repair__complex_outline(_scene.tiou__to_poly(o['points']), w, h)]
    cover = np.zeros((h, w), 'uint8')
    for o in objects:
        cv2.fillPoly(cover, [np.rint(_scene.tiou__to_poly(o['points']).exterior.coords).astype('int32')], 1)
    unclaimed = ((image.max(2) > 8) & (cv2.dilate(cover, np.ones((3, 3), 'uint8')) == 0)).astype('uint8')
    stats = cv2.connectedComponentsWithStats(unclaimed, connectivity=8)[2]
    gaps = [dict(bounds=[int(x), int(y), int(x + ww), int(y + hh)], area=int(area)) for (x, y, ww, hh, area) in stats[1:] if area >= max(64, 0.35 * median) and min(ww, hh) >= 4]
    return dict(eligible=bool(features['eligible'] or complex_indexes or gaps), audit_eligible=features['eligible'], complex_indexes=complex_indexes, uncovered_components=gaps)


# ============================================================================
# irregular_boundary
# ============================================================================
"""Refit damaged interior segmentation outlines at visible physical sides.

Photo-clipped triangles/pentagons are excluded. Only nearly rectangular,
interior masks with six or more vertices and two verified side corrections
can yield a four-sided candidate; scale, image contrast and neighbors guard it.
"""

def irregular_boundary__refine(image, objects, proposals, features):
    (h, w) = image.shape[:2]
    hint = features['scene_grid']
    median = features['median_area']
    if not median or not hint or hint['confidence'] < 0.8:
        return (objects, [])
    old = [_scene.tiou__to_poly(o['points']) for o in objects]
    current = list(old)
    result = [dict(o) for o in objects]
    actions = []
    for (i, p) in enumerate(old):
        if len(p.exterior.coords) - 1 < 6 or not 0.6 * median <= p.area <= 1.65 * median:
            continue
        if min(p.bounds[0], p.bounds[1], w - p.bounds[2], h - p.bounds[3]) <= 2 or features['objects'][i]['foreground_fraction'] < 0.98:
            continue
        rectangle = p.minimum_rotated_rectangle
        rectangularity = p.area / rectangle.area
        if not 0.9 <= rectangularity < 0.97:
            continue
        before = _frozen_sam_auto_fusion.edge_properties(image, objects[i]['points'], hint)
        if before['angle_error'] < 0.7 or before['edge_evidence'] > 0.25:
            continue
        (points, detail) = _scene.tail_refine__fit_boundary(image, np.asarray(rectangle.exterior.coords)[:-1].tolist(), hint)
        changes = [r for r in detail.get('sides', []) if r.get('changed')]
        if not detail.get('applied') or len(changes) < 2 or np.mean([r['evidence'] for r in changes]) < 0.15:
            continue
        q = _scene.tiou__to_poly(points)
        if not q or not q.is_valid or (not 0.95 <= q.area / p.area <= 1.1) or (p.intersection(q).area < 0.97 * p.area):
            continue
        after = _frozen_sam_auto_fusion.edge_properties(image, points, hint)
        if after['angle_error'] > 4 or before['angle_error'] - after['angle_error'] < 0.3 or after['edge_evidence'] < before['edge_evidence'] - 0.005:
            continue
        if any((q.intersection(r).area - p.intersection(r).area > 0.005 * min(q.area, r.area) for (j, r) in enumerate(current) if j != i)):
            continue
        current[i] = q
        result[i] = dict(objects[i], points=points, bbox=list(q.bounds), box=list(q.bounds), geometry_source='image_verified_irregular_interior_boundary', needs_recrop=True)
        actions.append(dict(action='refit_damaged_interior_mask_at_visible_sides', index=i, original_vertices=len(p.exterior.coords) - 1, rectangularity=rectangularity, area_ratio=q.area / p.area, before_edge=before, after_edge=after, boundary_evidence=detail))
    return (result, actions)


# ============================================================================
# joint_mask_cover
# ============================================================================
"""Jointly reconcile photo-edge overlap clusters with independent SAM2 masks.

Replacing a whole overlapping cluster allows a genuine clipped panel to remain
while a crossing duplicate disappears. Existing foreground union and narrow
photo-edge units are explicitly protected. No labels or image IDs are used.
"""

def joint_mask_cover__refine(image, objects, proposals, features=None):
    state = features or _scene.audit_refine__inspect(image, objects)
    normal = _frozen_localization_instance_resegment.normal_reference(image, objects, state)
    if normal is None:
        return ([dict(o) for o in objects], [])
    (hint, typical, reference) = normal
    (h, w) = image.shape[:2]
    ps = [_scene.tiou__to_poly(o['points']) for o in objects]
    dims = [_frozen_localization_camera_recovery.scene_dimensions(p, hint) / reference for p in ps]
    errors = [_scene.side_repair__side_error(p, hint, w, h) for p in ps]
    links = {i: set() for i in range(len(ps))}
    for (i, p) in enumerate(ps):
        for j in range(i + 1, len(ps)):
            r = ps[j]
            overlap = p.intersection(r).area / min(p.area, r.area)
            if overlap > 0.02:
                links[i].add(j)
                links[j].add(i)
    (clusters, visited) = ([], set())
    for i in links:
        if i in visited or not links[i]:
            continue
        (todo, ids) = ([i], set())
        while todo:
            k = todo.pop()
            if k in ids:
                continue
            ids.add(k)
            todo.extend(links[k] - ids)
        visited.update(ids)
        if len(ids) > 6:
            continue
        clusters.append(sorted(ids))
    (replacements, removed, actions) = ({}, set(), [])
    for ids in clusters:
        photo_cluster = any((min(ps[k].bounds[0], ps[k].bounds[1], w - ps[k].bounds[2], h - ps[k].bounds[3]) <= 6.51 and (dims[k].min() < 0.8 or dims[k].max() > 1.18) for k in ids))
        if not photo_cluster and any((np.any(dims[k] < 0.8) or np.any(dims[k] > 1.25) for k in ids)):
            continue
        before = unary_union([ps[i] for i in ids])
        others = [p for (i, p) in enumerate(ps) if i not in ids]
        pool = []
        for c in sorted(proposals, key=lambda x: -x['quality']):
            f = c.get('features', {})
            if c['quality'] < 0.94 or f.get('foreground_fraction', 0) < 0.98 or f.get('solidity', 0) < 0.95 or (f.get('rectangularity', 0) < 0.85):
                continue
            q = _scene.tiou__to_poly(c['points'])
            if q is None or not q.is_valid or q.area < 16:
                continue
            ratio = _frozen_localization_camera_recovery.scene_dimensions(q, hint) / reference
            if ratio.max() < 0.7 or np.any(ratio > 1.18) or (not _scene.camera_cut__axes_supported(q, hint, ratio, w, h, 6.51)):
                continue
            if _scene.side_repair__side_error(q, hint, w, h) > 4:
                continue
            if q.intersection(before).area < 0.85 * q.area:
                continue
            if any((q.intersection(p).area > 0.03 * min(q.area, p.area) for p in others)):
                hull = before.convex_hull
                hd = _frozen_localization_camera_recovery.scene_dimensions(hull, hint) / reference
                if before.area < 0.97 * hull.area or q.intersection(hull).area < 0.95 * hull.area or np.any(hd > 1.18) or (not _scene.camera_cut__axes_supported(hull, hint, hd, w, h, 6.51)):
                    continue
                if any((hull.intersection(p).area - before.intersection(p).area > 0.01 * min(hull.area, p.area) for p in others)):
                    continue
                q = hull
            if any((q.intersection(r).area / q.union(r).area > 0.9 for (_, r) in pool)):
                continue
            pool.append((c, q))
        if not pool or len(pool) > 14:
            continue
        choices = []
        protected = [i for i in ids if dims[i].min() < 0.25 and _scene.camera_cut__axes_supported(ps[i], hint, dims[i], w, h, 6.51) and (max((ps[i].intersection(ps[j]).area / min(ps[i].area, ps[j].area) for j in ids if j != i), default=0) < 0.15)]
        counts = range(1, min(len(ids), len(pool)) + 1) if photo_cluster else [len(ids)]
        for count in counts:
            for selected in combinations(pool, count):
                qs = [q for (_, q) in selected]
                if not photo_cluster:
                    if any((np.any(_frozen_localization_camera_recovery.scene_dimensions(q, hint) / reference < 0.88) for q in qs)):
                        continue
                    if any((not any((q.intersection(ps[i]).area / q.union(ps[i]).area >= 0.65 and (not _scene.glare_guard__protect_glare(image, objects[i]['points'], np.asarray(q.exterior.coords)[:-1].tolist())[1]['rejected']) for q in qs)) for i in ids)):
                        continue
                if any((a.intersection(b).area > 0.03 * min(a.area, b.area) for (a, b) in combinations(qs, 2))):
                    continue
                if any((not any((q.intersection(ps[i]).area / q.union(ps[i]).area >= 0.65 for q in qs)) for i in protected)):
                    continue
                after = unary_union(qs)
                (loss, radius) = _scene.visible_loss__visible_loss(image, before, after, others)
                if loss > max(16, 0.02 * before.area) or radius > 2.5:
                    continue
                if after.area > 1.35 * before.area:
                    continue
                choices.append((count, -sum((c['quality'] for (c, _) in selected)) / count, loss, selected, radius))
            if choices:
                break
        if not choices:
            continue
        (count, _, loss, selected, radius) = min(choices, key=lambda x: x[:3])
        old_overlap = sum((a.intersection(b).area for (a, b) in combinations([ps[i] for i in ids], 2)))
        new_overlap = sum((a.intersection(b).area for (a, b) in combinations([q for (_, q) in selected], 2)))
        if count == len(ids) and new_overlap > 0.3 * old_overlap:
            continue
        removed.update(ids)
        replacements[ids[0]] = [dict(points=np.round(np.asarray(q.exterior.coords)[:-1], 3).tolist(), bbox=list(q.bounds), box=list(q.bounds), geometry_source='joint_independent_sam2_unit_inventory', needs_recrop=True, needs_classification=True, classification_status='unclassified', new_instance=True) for (c, q) in selected]
        actions.append(dict(action='joint_sam2_unit_cluster_inventory', indexes=ids, before=len(ids), after=count, qualities=[c['quality'] for (c, _) in selected], masks=[c['index'] for (c, _) in selected], unexplained_visible_pixels=loss, unexplained_max_radius=radius, before_overlap=old_overlap, after_overlap=new_overlap))
    result = []
    for (i, o) in enumerate(objects):
        if i in replacements:
            result.extend(replacements[i])
        elif i not in removed:
            result.append(dict(o))
    return (result, actions)


# ============================================================================
# late_instance_policy
# ============================================================================
"""SAM2 evidence interpretation with genuine clipped-predecessor protection, skipping empty polygon differences safely.

Raw evidence retains its original exact source identity; this adopter has its
own pinned source digest in the subsequent batch and runtime graph.
"""

def late_instance_policy__adopt(image, objects, payload, archive):
    assert payload['archive_sha256'] == _frozen_localization_late_instance.sha(archive)
    initial_normal = _frozen_localization_late_instance.normal_reference(image, objects)
    merge_pool = []
    if initial_normal is not None:
        (grid, _, dimensions) = initial_normal
        merge_pool = [c for c in payload['proposals'] if _frozen_localization_late_instance.np.all(_frozen_localization_late_instance.scene_dimensions(_frozen_localization_late_instance.to_poly(c['points']), grid) / dimensions <= 1.18)]
    protected_pool = []
    originals = [_frozen_localization_late_instance.to_poly(o['points']) for o in objects]
    if initial_normal is not None:
        old_dims = [_frozen_localization_late_instance.scene_dimensions(p, grid) / dimensions for p in originals]
        for c in merge_pool:
            q = _frozen_localization_late_instance.to_poly(c['points'])
            qd = _frozen_localization_late_instance.scene_dimensions(q, grid) / dimensions
            ids = [i for (i, p) in enumerate(originals) if q.intersection(p).area >= 0.86 * p.area]
            protect = False
            for i in ids:
                p = originals[i]
                pd = old_dims[i]
                if not _frozen_localization_late_instance.axes_supported(p, grid, pd, image.shape[1], image.shape[0], 6.51):
                    continue
                for ax in [0, 1]:
                    if pd[ax] >= 0.25 or qd[ax] < 0.85:
                        continue
                    if any((j != i and old_dims[j][ax] >= 0.8 and (p.intersection(originals[j]).area < 0.15 * min(p.area, originals[j].area)) for j in ids)):
                        protect = True
            if not protect:
                protected_pool.append(c)
    merge_pool = protected_pool
    (result, actions) = _frozen_localization_late_instance.reconcile(image, objects, merge_pool)
    normal = _frozen_localization_late_instance.normal_reference(image, result)
    if normal is None:
        return (result, actions)
    (hint, typical, reference) = normal
    (h, w) = image.shape[:2]
    current = [_frozen_localization_late_instance.to_poly(o['points']) for o in result]
    used = set()
    original = [_frozen_localization_late_instance.to_poly(o['points']) for o in objects]
    for candidate in sorted(payload['proposals'], key=lambda c: -c['quality']):
        route = payload['identity']['routes'][candidate['route']]
        if route['kind'] not in ['late_conflict', 'late_inset'] or candidate['quality'] < 0.94:
            continue
        source = original[route['indexes'][0]]
        matches = [i for (i, p) in enumerate(current) if i not in used and p.equals(source)]
        if len(matches) != 1:
            continue
        i = matches[0]
        p = current[i]
        q = _frozen_localization_late_instance.to_poly(candidate['points'])
        f = candidate['features']
        ratios = _frozen_localization_late_instance.scene_dimensions(q, hint) / reference
        if f['foreground_fraction'] < 0.98 or f['solidity'] < 0.95 or f['rectangularity'] < 0.85:
            continue
        if ratios.max() < 0.8 or _frozen_localization_late_instance.np.any(ratios > 1.25) or (not _frozen_localization_late_instance.axes_supported(q, hint, ratios, w, h, tolerance=6.51)):
            continue
        if _frozen_localization_late_instance.side_error(q, hint, w, h) > 4 or q.intersection(p).area / q.union(p).area < 0.65:
            continue
        if _frozen_localization_late_instance.protect_glare(image, result[i]['points'], candidate['points'])[1]['rejected']:
            continue
        others = [r for (j, r) in enumerate(current) if j != i]
        before = sum((p.intersection(r).area for r in others))
        after = sum((q.intersection(r).area for r in others))
        if any((q.intersection(r).area > 0.03 * min(q.area, r.area) for r in others)):
            continue
        if route['kind'] == 'late_conflict':
            if before < 0.015 * p.area or after > 0.35 * before or (not 0.5 <= q.area / p.area <= 1.3):
                continue
        else:
            if not 1.04 <= q.area / p.area <= 1.3 or q.intersection(p).area < 0.97 * p.area:
                continue
            d = _frozen_localization_late_instance.scene_dimensions(q, hint)
            if not _frozen_localization_late_instance.np.all(d / reference >= 0.94):
                continue
            gained = q.difference(p.buffer(1))
            (a, b, c, d) = q.bounds
            (a, b) = (max(0, int(a) - 1), max(0, int(b) - 1))
            (c, d) = (min(w, int(c) + 2), min(h, int(d) + 2))
            mask = _frozen_localization_late_instance.np.zeros((d - b, c - a), _frozen_localization_late_instance.np.uint8)
            pieces = [gained] if gained.geom_type == 'Polygon' else list(gained.geoms) if hasattr(gained, 'geoms') else []
            for part in pieces:
                if part.geom_type == 'Polygon' and (not part.is_empty):
                    _frozen_localization_late_instance.cv2.fillPoly(mask, [_frozen_localization_late_instance.np.rint(_frozen_localization_late_instance.np.asarray(part.exterior.coords) - [a, b]).astype('int32')], 1)
            if mask.sum() < 8 or ((image[b:d, a:c].max(2) > 8) & (mask > 0)).sum() < 0.98 * mask.sum():
                continue
        (loss, radius) = _frozen_localization_late_instance.visible_loss(image, p, q, others)
        if loss > max(16, 0.03 * p.area) or radius > max(2.5, 0.02 * min(reference)):
            continue
        result[i] = dict(result[i], points=candidate['points'], bbox=list(q.bounds), box=list(q.bounds), geometry_source='late_independent_sam2_instance_repair', needs_recrop=True)
        current[i] = q
        used.add(i)
        actions.append(dict(action='repair_late_sam2_boundary', index=i, kind=route['kind'], quality=candidate['quality'], area_ratio=q.area / p.area, before_overlap=before, after_overlap=after, unexplained_visible_pixels=loss, unexplained_max_radius=radius))
    return (result, actions)
