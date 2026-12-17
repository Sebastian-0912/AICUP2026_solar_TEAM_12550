"""Consolidated pipeline policies; functions retain descriptive source-family prefixes."""
from . import common as _common
from . import legacy as _legacy
from . import geometry as _geometry
from . import instances as _instances
from . import scene as _scene
import numpy as np
from pathlib import Path as Path
import cv2 as cv2
import sys as sys
import torch as torch
_frozen_independent_sam = _legacy.module('independent_sam')
_frozen_localization_audit_local_sam = _legacy.module('localization_audit_local_sam')
_frozen_localization_audit_semantic_context = _legacy.module('localization_audit_semantic_context')
_frozen_localization_camera_crop = _legacy.module('localization_camera_crop')
_frozen_localization_camera_recovery = _legacy.module('localization_camera_recovery')
_frozen_localization_camera_semantic = _legacy.module('localization_camera_semantic')
_frozen_localization_final_prompt_v2 = _legacy.module('localization_final_prompt_v2')
_frozen_localization_foreign_consensus = _legacy.module('localization_foreign_consensus')
_frozen_localization_inventory_apply = _legacy.module('localization_inventory_apply')
_frozen_localization_late_instance = _legacy.module('localization_late_instance')
_frozen_localization_near_camera = _legacy.module('localization_near_camera')
_frozen_localization_overlap_resegment = _legacy.module('localization_overlap_resegment')
_frozen_localization_semantic_background = _legacy.module('localization_semantic_background')
_frozen_localization_tiled_sam = _legacy.module('localization_tiled_sam')
_frozen_refine_auto = _legacy.module('refine_auto')
_frozen_refine_auto_ensemble = _legacy.module('refine_auto_ensemble')

# ============================================================================
# postprocess
# ============================================================================
"""Deterministic post-core geometry repairs, shared by batch and runtime.

No labels, reasons, image identifiers or annotations affect these choices.
Evidence loading/generation and independent annotation scoring are separate.
"""
postprocess__SOURCES = ['localization_post_refine.py', 'localization_mask_conflicts.py', 'localization_shared_seam.py', 'localization_outer_expansion.py', 'localization_background_strips.py', 'localization_empty_border.py', 'localization_semantic_repair.py', 'localization_supported_split.py', 'localization_camera_expansion.py', 'localization_camera_adopt.py', 'localization_camera_cut.py', 'localization_candidate_pool.py', 'localization_camera_image_split.py', 'localization_camera_seam.py', 'localization_outer_line.py', 'localization_irregular_boundary.py', 'localization_cross_duplicate.py', 'localization_camera_realign.py', 'localization_camera_overlap_split.py', 'localization_overlap_image_seam.py', 'localization_near_camera.py', 'tail_refine.py', 'rotation_refine.py', 'sam_auto_fusion.py']

def postprocess(image, objects, basic_proposals, outer_proposals, camera_masks, camera_payload, semantic):
    current = [dict(o) for o in objects]
    state = _scene.audit_refine__inspect(image, current)
    actions = []
    stages = [('mask_conflicts', _instances.mask_conflicts__refine, basic_proposals), ('shared_boundaries', _scene.shared_seam__refine, []), ('outer_sides', _instances.outer_expansion__refine, outer_proposals), ('background_strips', _scene.background_strips__refine, outer_proposals), ('empty_duplicate_borders', _geometry.empty_border__refine, []), ('empty_pixels', None, []), ('supported_instance_split', _instances.supported_split__refine, []), ('camera_instance_expansion', _scene.camera_expansion__refine, camera_masks)]
    for (name, operation, proposals) in stages:
        (current, rows) = _instances.semantic_repair__refine(image, current) if operation is None else operation(image, current, proposals, state)
        actions.extend((dict(row, stage=name) for row in rows))
        if rows:
            state = _scene.audit_refine__inspect(image, current)
    if camera_payload is not None:
        before = len(current)
        (current, decisions) = _scene.camera_adopt__refine(current, camera_payload, semantic)
        actions.extend((dict(row, stage='independent_camera_addition', action='add_independent_camera_instance') for row in decisions if row['decision'] == 'accepted'))
        if len(current) != before:
            state = _scene.audit_refine__inspect(image, current)
    else:
        decisions = []
    (current, rows) = _scene.shared_seam__refine(image, current, [], state)
    actions.extend((dict(row, stage='final_shared_boundaries') for row in rows))
    if rows:
        state = _scene.audit_refine__inspect(image, current)
    for (name, operation, proposals) in [('cross_instance_duplicate', _geometry.cross_duplicate__refine, outer_proposals), ('independent_camera_realign', _scene.camera_realign__refine, outer_proposals), ('camera_visible_frame_split', _scene.camera_image_split__refine, []), ('camera_partial_duplicate_split', _scene.camera_overlap_split__refine, []), ('camera_shared_boundaries', _scene.camera_seam__refine, []), ('image_verified_overlap_seam', _instances.overlap_image_seam__refine, []), ('verified_black_exterior', _instances.outer_line__refine, []), ('irregular_interior_boundary', _geometry.irregular_boundary__refine, [])]:
        if operation is _scene.camera_image_split__refine and float(np.percentile(np.ptp(image.astype('int16'), axis=2), 99)) > 2:
            (height, width) = image.shape[:2]
            interior = sum((f['foreground_fraction'] >= 0.98 and min(p.bounds[0], p.bounds[1], width - p.bounds[2], height - p.bounds[3]) > 2 for (o, f) in zip(current, state['objects']) for p in [_scene.tiou__to_poly(o['points'])]))
            if interior < 4:
                continue
        (current, rows) = operation(image, current, proposals, state)
        actions.extend((dict(row, stage=name) for row in rows))
        if rows:
            state = _scene.audit_refine__inspect(image, current)
    current = [dict(o, bbox=list(_scene.tiou__to_poly(o['points']).bounds), box=list(_scene.tiou__to_poly(o['points']).bounds)) for o in current]
    return (current, dict(before=len(objects), after=len(current), actions=actions, camera_decisions=decisions))


# ============================================================================
# inventory
# ============================================================================
"""No-GT inference with independent image-foreground SAM2 inventories."""

def inventory_refine(image, objects, modality, image_path, workdir=None, sam2_cache=None, local_cache=None, tiled_cache=None, semantic_cache=None, sam2_service=None, semantic_service=None):
    image_path = Path(image_path)
    workdir = Path(workdir or _scene.audit_refine__OUT / 'inventory_runtime').resolve()
    if not workdir.is_relative_to(_common.ROOT):
        raise ValueError('workdir must be inside the project')
    disk = cv2.imread(str(image_path))
    if disk is None or disk.shape != image.shape or (not np.array_equal(disk, image)):
        raise ValueError('image array must match the identified image file')
    workdir.mkdir(parents=True, exist_ok=True)
    features = _scene.audit_refine__inspect(image, objects)
    routing = _geometry.inventory_route__route(image, objects, features)
    ih = _common.sha(image_path)
    gh = _frozen_localization_audit_semantic_context.geometry_hash(objects)
    pp = []
    sources = {name: _common.sha(_common.ROOT / 'analysis' / name) for name in _frozen_localization_inventory_apply.SOURCES}
    variant = 'default32' if modality == 'EO' or features['median_area'] >= 2500 else 'dense64_crop1'
    semantic = None
    if _scene.audit_refine__needs_global(features):
        source = Path(sam2_cache) if sam2_cache else workdir / f'{ih[:20]}_{variant}.json'
        if sam2_cache and (not source.exists()):
            raise ValueError('Explicit global SAM cache is missing')
        if not source.exists():
            IndependentSAM = _frozen_independent_sam.IndependentSAM
            sam2_service = sam2_service or IndependentSAM()
            sam2_service.generate(image, f'{modality}/{image_path.stem}', 'runtime', source, image_path, variant=variant)
        metadata = _common.read_json(source)
        if metadata['input_image_sha256'] != ih or metadata['config'] != _common.CONFIGS[variant]:
            raise ValueError('Global SAM image/sampler mismatch')
        pp = _scene.audit_refine__candidates(image, source, True, features['median_area'])
        if _frozen_localization_audit_local_sam.rois(image, objects, features):
            source = Path(local_cache) if local_cache else workdir / f'{ih[:20]}_{gh[:16]}_local.json'
            if local_cache:
                expected = dict(image_sha256=ih, geometry_sha256=gh, rois=_frozen_localization_audit_local_sam.rois(image, objects, features), config=_common.CONFIGS['default32'], source_sha256=_common.sha(_common.ROOT / 'analysis/localization_audit_local_sam.py'), weights_sha256=_common.sha(_common.WEIGHT))
                if not source.exists() or _common.read_json(source)['identity'] != expected:
                    raise ValueError('Local SAM image/input/sampler/policy mismatch')
            local = _frozen_localization_audit_local_sam.LocalSAM(sam2_service)
            pp.extend((dict(c, cache=str(source.relative_to(_common.ROOT))) for c in local.predict(image, objects, features, image_path, source)))
            sam2_service = local.service
    if routing['eligible']:
        source = Path(tiled_cache) if tiled_cache else workdir / f'{ih[:20]}_foreground_tiles.json'
        if tiled_cache:
            expected = dict(image_sha256=ih, typical=features['median_area'], rois=[list(r) for r in _frozen_localization_tiled_sam.tile_rois(image, features['median_area'])], config=_common.CONFIGS['default32'], source_sha256=_common.sha(_common.ROOT / 'analysis/localization_tiled_sam.py'), weights_sha256=_common.sha(_common.WEIGHT))
            if not source.exists() or _common.read_json(source)['identity'] != expected:
                raise ValueError('Tiled SAM image/scale/sampler/policy mismatch')
        tiles = _frozen_localization_tiled_sam.TiledSAM(sam2_service)
        pp += tiles.predict(image, features['median_area'], image_path, source)
        sam2_service = tiles.service
    if modality == 'EO' and _frozen_localization_audit_semantic_context.suspects(image, objects, features):
        source = Path(semantic_cache) if semantic_cache else workdir / f'{ih[:20]}_{gh[:16]}_semantic.json'
        if semantic_cache and (not source.exists()):
            raise ValueError('Explicit semantic cache is missing')
        if source.exists() and (_common.read_json(source)['identity'] != _frozen_localization_audit_semantic_context.identity(image_path, objects) or _common.read_json(source)['routed'] != _frozen_localization_audit_semantic_context.suspects(image, objects, features)):
            raise ValueError('Semantic image/input/policy mismatch')
        semantic_service = semantic_service or _frozen_localization_audit_semantic_context.SemanticSAM3()
        semantic = semantic_service.predict(image, objects, features, image_path, source)
    (result, trace) = _geometry.inventory_policy__refine(image, objects, pp, features, semantic)
    trace['provenance'] = dict(input_image_sha256=ih, input_geometry_sha256=gh, sources=sources, route=routing, individual_detector_box_prompts_in_foreground_inventory=False)
    return (result, trace)

def inventory__main(args):
    from . import geometry as _lazy_geometry
    no_gt = _lazy_geometry.fusion__no_gt
    sys.addaudithook(no_gt)
    torch.set_num_threads(4)
    cv2.setNumThreads(4)
    image = cv2.imread(str(args.image))
    if image is None:
        raise FileNotFoundError(args.image)
    payload = _common.read_json(args.boxes)
    field = 'objects' if isinstance(payload, dict) and 'objects' in payload else 'shapes'
    objects = payload[field] if isinstance(payload, dict) else payload
    if args.input_stage == 'detector':
        initial = _frozen_refine_auto.refine
        from . import scene as _lazy_scene
        load_raw = _lazy_scene.complete_boxes__load_raw
        raw = load_raw(args.raw_labels, image.shape[1], image.shape[0]) if args.raw_labels else None
        objects = initial(image, objects, args.modality, fold='all', shape_mode='native', guard_glare=True, recall_policy='auto', raw_candidates=raw, rotation_mode='auto', rescue_mode='auto')
    if args.input_stage in ['detector', 'accepted']:
        refine_ensemble = _frozen_refine_auto_ensemble.refine_ensemble
        (objects, _) = refine_ensemble(image, objects, args.modality, args.image)
    (result, trace) = inventory_refine(image, objects, args.modality, args.image, sam2_cache=args.sam2_cache, local_cache=args.local_cache, tiled_cache=args.tiled_cache, semantic_cache=args.semantic_cache)
    _common.write_json(args.output, dict(payload, **{field: result}) if isinstance(payload, dict) else result)
    _common.write_json(args.output.with_suffix('.trace.json'), trace)
    print(dict(before=len(objects), after=len(result), actions=len(trace['actions'])), flush=True)


# ============================================================================
# pipeline
# ============================================================================
"""No-GT runtime including reviewed physical-unit ownership and final repairs.

Explicit caches must match image pixels, geometry, sampler, source and weights.
Absent caches are generated automatically from image evidence. Publication and
annotation scoring are separate operations.
"""
pipeline__FINAL_SOURCES = ['localization_mask_unit_ownership.py', 'localization_peer_frame_completion.py', 'localization_clipped_partial_owner.py', 'localization_late_instance.py', 'localization_late_instance_adopt_v4.py', 'localization_joint_mask_cover_v4.py', 'localization_photo_partition_v3.py', 'localization_thermal_partial_split.py', 'localization_paired_frame_gap.py', 'localization_foreground_outer_clip.py', 'localization_foreign_consensus.py', 'localization_foreign_context_v3.py', 'localization_foreign_context_v2.py', 'localization_tight_background.py', 'localization_peer_appearance.py', 'localization_physical_corner.py', 'localization_peer_consensus_seam.py', 'localization_outer_line_v2.py', 'localization_paired_frame_gap_v2.py', 'localization_peer_frame_completion_v4.py', 'localization_partial_sam_boundary_v2.py', 'localization_final_prompt_v2.py', 'localization_final_prompt_sam.py', 'localization_final_prompt_adopt_v2.py', 'localization_supported_sam_expansion_v2.py']
pipeline__EXTRA_SOURCES = ['refine_auto_inventory_v6.py', 'refine_auto_inventory_v2.py', 'localization_supported_overlap_seam.py', 'localization_instance_resegment.py', 'localization_overlap_resegment.py', 'localization_semantic_background.py']

def pipeline__require_explicit_evidence(path, identity, label):
    if not path.exists() or _common.read_json(path)['identity'] != identity:
        raise ValueError('Explicit ' + label + ' cache identity mismatch')
    if not path.with_suffix('.npz').exists() or _common.read_json(path)['archive_sha256'] != _common.sha(path.with_suffix('.npz')):
        raise ValueError('Explicit ' + label + ' raw archive mismatch')

def _run_pipeline(image, objects, modality, image_path, workdir=None, sam2_cache=None, local_cache=None, tiled_cache=None, semantic_cache=None, outer_tiled_cache=None, camera_cache=None, camera_crop_cache=None, camera_semantic_cache=None, near_camera_cache=None, residual_cache=None, background_cache=None, sam2_service=None, semantic_service=None, late_cache=None, foreign_cache=None, final_prompt_cache=None):
    image_path = Path(image_path)
    workdir = Path(workdir or _common.ROOT / 'outputs/localization_review_20261203/runtime_v6').resolve()
    if not workdir.is_relative_to(_common.ROOT):
        raise ValueError('workdir must be inside the project')
    source_hashes = {name: _common.sha(_common.ROOT / 'analysis' / name) for name in postprocess__SOURCES + pipeline__EXTRA_SOURCES + _geometry.final_cleanup__SOURCES + pipeline__FINAL_SOURCES}
    original_features = _scene.audit_refine__inspect(image, objects)
    routing = _geometry.inventory_route__route(image, objects, original_features)
    ih = _common.sha(image_path)
    gh = _frozen_localization_audit_semantic_context.geometry_hash(objects)
    weight_hash = _common.sha(_common.WEIGHT)
    variant = 'default32' if modality == 'EO' or original_features['median_area'] >= 2500 else 'dense64_crop1'
    (core, core_trace) = inventory_refine(image, objects, modality, image_path, workdir=workdir, sam2_cache=sam2_cache, local_cache=local_cache, tiled_cache=tiled_cache, semantic_cache=semantic_cache, sam2_service=sam2_service, semantic_service=semantic_service)
    basic = []
    if _scene.audit_refine__needs_global(original_features):
        source = Path(sam2_cache) if sam2_cache else workdir / f'{ih[:20]}_{variant}.json'
        basic += _scene.audit_refine__candidates(image, source, True, original_features['median_area'])
        if _frozen_localization_audit_local_sam.rois(image, objects, original_features):
            source = Path(local_cache) if local_cache else workdir / f'{ih[:20]}_{gh[:16]}_local.json'
            basic += _common.read_json(source)['proposals']
    if routing['eligible']:
        source = Path(tiled_cache) if tiled_cache else workdir / f'{ih[:20]}_foreground_tiles.json'
        basic += _common.read_json(source)['proposals']
    outer = list(basic)
    (preliminary, _) = _instances.mask_conflicts__refine(image, core, basic, _scene.audit_refine__inspect(image, core))
    (preliminary, _) = _scene.shared_seam__refine(image, preliminary, [], _scene.audit_refine__inspect(image, preliminary))
    if not routing['eligible'] and _instances.outer_expansion__needs_outer(image, preliminary, _scene.audit_refine__inspect(image, preliminary)):
        source = Path(outer_tiled_cache) if outer_tiled_cache else workdir / f'{ih[:20]}_outer_tiles.json'
        if outer_tiled_cache:
            expected = dict(image_sha256=ih, typical=original_features['median_area'], rois=[list(r) for r in _frozen_localization_tiled_sam.tile_rois(image, original_features['median_area'])], config=_common.CONFIGS['default32'], source_sha256=_common.sha(_common.ROOT / 'analysis/localization_tiled_sam.py'), weights_sha256=weight_hash)
            if not source.exists() or _common.read_json(source)['identity'] != expected:
                raise ValueError('Explicit outer SAM cache identity mismatch')
        outer += _frozen_localization_tiled_sam.TiledSAM(sam2_service).predict(image, original_features['median_area'], image_path, source)
    cg = _frozen_localization_audit_semantic_context.geometry_hash(core)
    full_path = Path(camera_cache) if camera_cache else workdir / f'{ih[:20]}_{cg[:16]}_camera.json'
    crop_path = Path(camera_crop_cache) if camera_crop_cache else workdir / f'{ih[:20]}_{cg[:16]}_camera_crop.json'
    (routes, _) = _frozen_localization_camera_recovery.discover(image, core)
    expected = dict(image_sha256=ih, geometry_sha256=cg, source_sha256=_common.sha(_common.ROOT / 'analysis/localization_camera_recovery.py'), weights={'sam2': weight_hash}, routes=routes, semantic_check_applied=False)
    if camera_cache and (not full_path.exists() or _common.read_json(full_path)['identity'] != expected):
        raise ValueError('Explicit camera SAM cache identity mismatch')
    crop_expected = dict(expected, source_sha256=_common.sha(_common.ROOT / 'analysis/localization_camera_crop.py'), route_source_sha256=expected['source_sha256'], encoding='automatic_local_crop')
    if camera_crop_cache and (not crop_path.exists() or _common.read_json(crop_path)['identity'] != crop_expected):
        raise ValueError('Explicit cropped camera SAM cache identity mismatch')
    full_service = _frozen_localization_camera_recovery.CameraSAM()
    full = full_service.generate(image, core, image_path, full_path)
    del full_service
    crop_service = _frozen_localization_camera_crop.CropCameraSAM()
    crop = crop_service.generate(image, core, image_path, crop_path)
    del crop_service
    (masks, provenance) = _scene.camera_expansion__load_masks(image, core, [('full', full_path), ('crop', crop_path)], dict(image=ih, weights=weight_hash, full=_common.sha(_common.ROOT / 'analysis/localization_camera_recovery.py'), crop=_common.sha(_common.ROOT / 'analysis/localization_camera_crop.py')))
    payload = None
    semantic = None
    if full['proposals'] or crop['proposals']:
        assert full['identity']['routes'] == crop['identity']['routes']
        semantic_path = Path(camera_semantic_cache) if camera_semantic_cache else workdir / f'{ih[:20]}_{cg[:16]}_camera_semantic.json'
        expected = dict(image_sha256=ih, camera_metadata_sha256=_common.sha(full_path), weights_sha256=_common.sha(_frozen_localization_audit_semantic_context.WEIGHTS), source_sha256=_common.sha(_common.ROOT / 'analysis/localization_camera_semantic.py'), prompts=list(_frozen_localization_camera_semantic.PROMPTS))
        if camera_semantic_cache and (not semantic_path.exists() or _common.read_json(semantic_path)['identity'] != expected):
            raise ValueError('Explicit camera semantics cache identity mismatch')
        semantic = _frozen_localization_camera_semantic.check(semantic_service or _frozen_localization_audit_semantic_context.SemanticSAM3(), image, image_path, full_path, semantic_path)
        (h, w) = image.shape[:2]
        payload = dict(full, height=h, width=w, proposals=[dict(c, candidate_source='full') for c in full['proposals']] + [dict(c, candidate_source='crop') for c in crop['proposals']])
    (result, trace) = postprocess(image, core, basic, outer, masks, payload, semantic)
    (result, rows) = _instances.supported_overlap_seam__refine(image, result, [], _scene.audit_refine__inspect(image, result))
    trace['actions'].extend((dict(row, stage='peer_supported_residual_overlap') for row in rows))
    residual_routes = _frozen_localization_overlap_resegment.discover(image, result)
    rg = _frozen_localization_audit_semantic_context.geometry_hash(result)
    residual_path = Path(residual_cache) if residual_cache else workdir / f'{ih[:20]}_{rg[:16]}_residual_sam.json'
    residual_service = _frozen_localization_overlap_resegment.ResidualSAM()
    residual_expected = residual_service.identity(image_path, result, residual_routes)
    if residual_cache:
        pipeline__require_explicit_evidence(residual_path, residual_expected, 'residual instance SAM')
    residual_payload = residual_service.generate(image, result, image_path, residual_path, residual_routes)
    assert residual_payload['archive_sha256'] == _common.sha(residual_path.with_suffix('.npz'))
    (result, rows) = _frozen_localization_overlap_resegment.adopt(image, result, residual_payload)
    trace['actions'].extend((dict(row, stage='independent_residual_instance_sam') for row in rows))
    trace['residual_sam'] = dict(metadata_sha256=_common.sha(residual_path), archive_sha256=residual_payload['archive_sha256'], identity=residual_expected)
    del residual_service
    background_routes = _frozen_localization_semantic_background.discover(image, result, modality)
    bg = _frozen_localization_audit_semantic_context.geometry_hash(result)
    background_path = Path(background_cache) if background_cache else workdir / f'{ih[:20]}_{bg[:16]}_background_sam3.json'
    background_service = _frozen_localization_semantic_background.BackgroundSAM3()
    if semantic_service is not None:
        background_service.service = semantic_service
    background_expected = background_service.identity(image_path, result, modality, background_routes)
    if background_cache:
        pipeline__require_explicit_evidence(background_path, background_expected, 'post-geometry SAM3 concepts')
    background_payload = background_service.generate(image, result, modality, image_path, background_path, background_routes)
    (result, rows) = _frozen_localization_semantic_background.adopt(image, result, background_payload, background_path.with_suffix('.npz'))
    trace['actions'].extend((dict(row, stage='independent_sam3_instance_and_background') for row in rows))
    trace['background_sam3'] = dict(metadata_sha256=_common.sha(background_path), archive_sha256=background_payload['archive_sha256'], identity=background_expected)
    del background_service
    cleanup_input = _frozen_localization_audit_semantic_context.geometry_hash(result)
    (result, rows) = _geometry.final_cleanup__refine(image, result, background_payload, background_path.with_suffix('.npz'))
    trace['actions'].extend(rows)
    trace['final_ownership'] = dict(input_geometry_sha256=cleanup_input, output_geometry_sha256=_frozen_localization_audit_semantic_context.geometry_hash(result), actions=len(rows))
    ng = _frozen_localization_audit_semantic_context.geometry_hash(result)
    near_routes = _frozen_localization_near_camera.discover(image, result)
    near_path = Path(near_camera_cache) if near_camera_cache else workdir / f'{ih[:20]}_{ng[:16]}_near_camera.json'
    near_service = _frozen_localization_near_camera.NearCameraSAM()
    near_expected = dict(image_sha256=ih, geometry_sha256=ng, source_sha256=near_service.source, helper_sha256=_common.sha(_common.ROOT / 'analysis/localization_camera_recovery.py'), weights=near_service.weights, routes=near_routes, encoding='automatic_local_crop_near_photo_border', no_gt=True)
    if near_camera_cache:
        if not near_path.exists() or _common.read_json(near_path)['identity'] != near_expected:
            raise ValueError('Explicit post-geometry near-camera SAM cache identity mismatch')
        if not near_path.with_suffix('.npz').exists() or _common.read_json(near_path)['archive_sha256'] != _common.sha(near_path.with_suffix('.npz')):
            raise ValueError('Explicit post-geometry near-camera SAM raw archive mismatch')
    near_payload = near_service.generate(image, result, image_path, near_path, near_routes)
    assert near_payload['archive_sha256'] == _common.sha(near_path.with_suffix('.npz'))
    (result, near_actions) = _frozen_localization_near_camera.adopt(image, result, near_payload)
    trace['actions'].extend((dict(row, stage='post_geometry_independent_camera_rescan') for row in near_actions))
    inventory_proposals = list(basic) + list(full['proposals']) + list(crop['proposals']) + list(masks) + list(residual_payload['proposals'])
    inventory_path = Path(tiled_cache or outer_tiled_cache) if tiled_cache or outer_tiled_cache else workdir / f'{ih[:20]}_inventory_tiles.json'
    inventory_expected = dict(image_sha256=ih, typical=original_features['median_area'], rois=[list(r) for r in _frozen_localization_tiled_sam.tile_rois(image, original_features['median_area'])], config=_common.CONFIGS['default32'], source_sha256=_common.sha(_common.ROOT / 'analysis/localization_tiled_sam.py'), weights_sha256=weight_hash)
    if (tiled_cache or outer_tiled_cache) and (not inventory_path.exists() or _common.read_json(inventory_path)['identity'] != inventory_expected):
        raise ValueError('Explicit inventory tile cache identity mismatch')
    inventory_proposals += _frozen_localization_tiled_sam.TiledSAM(sam2_service).predict(image, original_features['median_area'], image_path, inventory_path)
    (result, rows) = _instances.mask_unit_ownership__refine(image, result, inventory_proposals)
    trace['actions'].extend((dict(row, stage='complete_independent_mask_ownership') for row in rows))
    for (operation, name) in [(_instances.peer_frame_completion__refine, 'peer_physical_frame_completion'), (_geometry.clipped_partial_owner__refine, 'photo_partial_ownership')]:
        (result, rows) = operation(image, result)
        trace['actions'].extend((dict(row, stage=name) for row in rows))
    lg = _frozen_localization_audit_semantic_context.geometry_hash(result)
    late_routes = _frozen_localization_late_instance.discover(image, result, modality)
    late_path = Path(late_cache) if late_cache else workdir / f'{ih[:20]}_{lg[:16]}_late_sam2.json'
    late_service = _frozen_localization_late_instance.Service()
    late_expected = late_service.identity(image_path, result, modality, late_routes)
    if late_cache:
        pipeline__require_explicit_evidence(late_path, late_expected, 'late independent SAM2')
    late_payload = late_service.generate(image, result, modality, image_path, late_path, late_routes)
    (result, rows) = _geometry.late_instance_policy__adopt(image, result, late_payload, late_path.with_suffix('.npz'))
    trace['actions'].extend((dict(row, stage='late_independent_sam2') for row in rows))
    (result, rows) = _geometry.joint_mask_cover__refine(image, result, late_payload['proposals'])
    trace['actions'].extend((dict(row, stage='joint_photo_mask_inventory') for row in rows))
    for (operation, name) in [(_instances.photo_partition__refine, 'physical_photo_partition'), (_instances.thermal_partial_split__refine, 'dark_thermal_partial_split'), (_geometry.paired_frame_gap__refine, 'paired_continuous_physical_frame'), (_instances.physical_corner__refine, 'physical_corner_completion'), (_instances.peer_consensus_seam__refine, 'robust_shared_owner_partition'), (_geometry.foreground_outer_clip__refine, 'outer_foreground_black_clip')]:
        (result, rows) = operation(image, result)
        trace['actions'].extend((dict(row, stage=name) for row in rows))
    trace['late_sam2'] = dict(identity=late_expected, metadata_sha256=_common.sha(late_path), archive_sha256=late_payload['archive_sha256'])
    del late_service
    fg = _frozen_localization_audit_semantic_context.geometry_hash(result)
    foreign_routes = _frozen_localization_foreign_consensus.discover(image, result, modality)
    foreign_path = Path(foreign_cache) if foreign_cache else workdir / f'{ih[:20]}_{fg[:16]}_foreign_consensus.json'
    foreign_service = _frozen_localization_foreign_consensus.Service()
    foreign_expected = foreign_service.identity(image_path, result, modality, foreign_routes)
    if foreign_cache:
        pipeline__require_explicit_evidence(foreign_path, foreign_expected, 'multiscale SAM3 peer appearance')
    foreign_payload = foreign_service.generate(image, result, modality, image_path, foreign_path, foreign_routes)
    (result, rows) = _frozen_localization_foreign_consensus.adopt(image, result, foreign_payload, foreign_path.with_suffix('.npz'))
    trace['actions'].extend((dict(row, stage='multiscale_sam3_and_peer_appearance') for row in rows))
    trace['foreign_consensus'] = dict(identity=foreign_expected, metadata_sha256=_common.sha(foreign_path), archive_sha256=foreign_payload['archive_sha256'])
    del foreign_service
    for (operation, name) in [(_instances.final_outer_line__refine, 'final_visible_exterior'), (_instances.final_frame_gap__refine, 'scaled_multiside_physical_gap'), (_instances.final_frame_completion__refine, 'conservative_peer_frame'), (_instances.physical_corner__refine, 'post_gap_physical_corner'), (_instances.peer_consensus_seam__refine, 'post_gap_owner_partition'), (_geometry.foreground_outer_clip__refine, 'post_gap_foreground_clip')]:
        (result, rows) = operation(image, result)
        trace['actions'].extend((dict(row, stage=name) for row in rows))
    (result, rows) = _instances.partial_sam_boundary__refine(image, result, late_payload['proposals'])
    trace['actions'].extend((dict(row, stage='consistent_perspective_photo_boundary') for row in rows))
    pg = _frozen_localization_audit_semantic_context.geometry_hash(result)
    prompt_routes = _frozen_localization_final_prompt_v2.discover(image, result, modality)
    prompt_path = Path(final_prompt_cache) if final_prompt_cache else workdir / f'{ih[:20]}_{pg[:16]}_final_prompt_sam2.json'
    prompt_service = _frozen_localization_final_prompt_v2.Service()
    prompt_expected = prompt_service.identity(image_path, result, modality, prompt_routes)
    if final_prompt_cache:
        pipeline__require_explicit_evidence(prompt_path, prompt_expected, 'final positive-negative SAM2')
    prompt_payload = prompt_service.generate(image, result, modality, image_path, prompt_path, prompt_routes)
    (result, rows) = _geometry.final_prompt_policy__adopt(image, result, prompt_payload, prompt_path.with_suffix('.npz'))
    trace['actions'].extend((dict(row, stage='visible_strip_positive_and_peer_negative_sam2') for row in rows))
    trace['final_prompt_sam2'] = dict(identity=prompt_expected, metadata_sha256=_common.sha(prompt_path), archive_sha256=prompt_payload['archive_sha256'])
    del prompt_service
    (result, rows) = _instances.supported_sam_expansion__refine(image, result, late_payload['proposals'])
    trace['actions'].extend((dict(row, stage='sam2_inset_with_joint_physical_ownership') for row in rows))
    trace['after'] = len(result)
    trace['near_camera'] = dict(metadata_sha256=_common.sha(near_path), archive_sha256=near_payload['archive_sha256'], identity=near_expected)
    del near_service
    assert all((value == _common.sha(_common.ROOT / 'analysis' / name) for (name, value) in source_hashes.items()))
    trace['core'] = core_trace
    trace['provenance'] = dict(input_image_sha256=ih, input_geometry_sha256=gh, core_geometry_sha256=cg, sources=source_hashes, camera_masks=provenance, no_gt=True, published=False)
    return (result, trace)


# Public contract: validate inputs, lock work, isolate GT, and clip final geometry.
from .common import ROOT, bootstrap, execution_sources, lock, digest, read_json, verify_resources, verify_sources, install_inference_guard


def clip_to_canvas(image, objects):
    """Intersect numerical edge extrapolations with the actual photo boundary."""
    import numpy as np
    from shapely.geometry import Polygon, box
    h,w=image.shape[:2];canvas=box(0,0,w,h);result=[];actions=[]
    for index,obj in enumerate(objects):
        points=np.asarray(obj['points'],float)
        if (points>=0).all() and (points[:,0]<=w).all() and (points[:,1]<=h).all():
            result.append(obj);continue
        polygon=Polygon(points);clipped=polygon.intersection(canvas)
        if clipped.geom_type!='Polygon' or clipped.area<=0 or not clipped.is_valid:
            raise ValueError(f'Object {index} has no valid visible polygon inside the image')
        new=dict(obj,points=np.asarray(clipped.exterior.coords)[:-1].tolist(),bbox=list(clipped.bounds),box=list(clipped.bounds))
        result.append(new);actions.append(dict(stage='final_canvas_intersection',action='clip_to_photo',index=index,before_area=polygon.area,after_area=clipped.area))
    return result,actions

"""Validated public API around the single retained inference pipeline."""
import copy
from pathlib import Path
import sys
CACHE_NAMES = ('sam2', 'local', 'tiled', 'semantic', 'outer_tiled', 'camera', 'camera_crop', 'camera_semantic', 'near_camera', 'residual', 'background', 'late', 'foreign', 'final_prompt')

def unpack_objects(payload):
    if isinstance(payload, list):
        return (payload, None)
    if isinstance(payload, dict):
        fields = [name for name in ('objects', 'shapes') if name in payload]
        if len(fields) == 1 and isinstance(payload[fields[0]], list):
            return (payload[fields[0]], fields[0])
    raise ValueError('Boxes must be a list, or a JSON object with exactly one objects/shapes list')

def validate(image, objects, modality):
    import numpy as np
    from shapely.geometry import Polygon
    if modality not in ('EO', 'IR'):
        raise ValueError('modality must be EO or IR')
    if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3 or (image.dtype != np.uint8):
        raise ValueError('image must be an OpenCV uint8 BGR image with three channels')
    if not isinstance(objects, list) or not objects:
        raise ValueError('The ensemble input must contain at least one initial polygon')
    (height, width) = image.shape[:2]
    for (index, obj) in enumerate(objects):
        try:
            points = np.asarray(obj['points'], dtype=float)
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f'Object {index} has no numeric points') from error
        if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3 or (not np.isfinite(points).all()):
            raise ValueError(f'Object {index} needs at least three finite 2D points')
        if (points < 0).any() or (points[:, 0] > width).any() or (points[:, 1] > height).any():
            raise ValueError(f'Object {index} extends outside the image')
        polygon = Polygon(points)
        if not polygon.is_valid or polygon.area <= 0:
            raise ValueError(f'Object {index} is a degenerate or self-intersecting polygon')

def refine(image, objects, modality, image_path, *, workdir=None, input_stage='ensemble', repair_service=None, sam3_repair_service=None, **options):
    """Refine ensemble polygons with image-derived SAM evidence, without GT.

    The initial stage is the frozen SAM ensemble, not raw detector rectangles.
    Returns (objects, trace). Empty initial inventories are rejected explicitly.
    Inference installs an irreversible process-wide GT read guard; run evaluation
    in a separate process, as the CLI does.
    """
    bootstrap()
    verify_sources()
    install_inference_guard()
    validate(image, objects, modality)
    if input_stage not in ('ensemble', 'current', 'physical'):
        raise ValueError('input_stage must be ensemble, current, or physical')
    allowed = {f'{name}_cache' for name in CACHE_NAMES} | {'sam2_service', 'semantic_service'}
    unknown = set(options) - allowed
    if unknown:
        raise TypeError(f'Unknown inference options: {sorted(unknown)}')
    image_path = Path(image_path).resolve(strict=True)
    workdir = Path(workdir or ROOT / 'outputs/localization_runtime').resolve()
    if not workdir.is_relative_to(ROOT / 'outputs'):
        raise ValueError('workdir must be inside the project outputs directory')
    import cv2
    import numpy as np
    disk = cv2.imread(str(image_path))
    if disk is None or disk.shape != image.shape or (not np.array_equal(disk, image)):
        raise ValueError('image array must match the identified image file')
    verify_resources()
    pipeline = _run_pipeline
    with lock(workdir / '.pipeline.lock'):
        if input_stage == 'ensemble':
            (result, trace) = pipeline(image, copy.deepcopy(objects), modality, image_path, workdir=workdir, **options)
        else:
            if any(value is not None for value in options.values()):
                raise ValueError('Earlier ensemble caches cannot be supplied for current-stage repairs')
            result, trace = copy.deepcopy(objects), dict(actions=[])
        result, clipping = clip_to_canvas(image, result)
        trace['actions'].extend(clipping)
        if input_stage != 'physical':
            result, repair_trace = final_image_repairs(image, result, image_path, workdir / 'physical_repairs', repair_service)
            trace['actions'].extend(repair_trace['actions'])
            trace['physical_repairs'] = repair_trace
        result, sam3_trace = sam3_shared_repairs(image, result, image_path, workdir / 'sam3_shared', sam3_repair_service, modality)
        trace['actions'].extend(sam3_trace['actions'])
        trace['sam3_shared'] = sam3_trace
        result, clipping = clip_to_canvas(image, result)
        trace["actions"].extend(clipping)
        validate(image, result, modality)
        verify_sources()
        trace['execution_adapter'] = execution_sources()
        trace['input_stage'] = input_stage
        trace['published'] = False
        return (result, trace)


# Final image evidence is sampled independently from adoption policy. A cache
# binds pixels, geometry, prompts, source bytes and official model weights.
def repair_routes(image, objects):
    from shapely.geometry import Polygon
    h, w = image.shape[:2]
    polys = [Polygon(o['points']) for o in objects]
    typical = float(np.median([p.area for p in polys]))
    bad = set()
    for i, p in enumerate(polys):
        for j in range(i + 1, len(polys)):
            if p.intersection(polys[j]).area / min(p.area, polys[j].area) > .08:
                bad.update((i, j))
    seeds = [dict(point=list(polys[i].centroid.coords[0]), kind='overlap', old_index=i) for i in sorted(bad)]
    covered = np.zeros((h, w), np.uint8)
    for o in objects:
        cv2.fillPoly(covered, [np.rint(o['points']).astype(np.int32)], 1)
    missing = ((image.max(2) > 12) & (cv2.dilate(covered, np.ones((3, 3), np.uint8)) == 0)).astype(np.uint8)
    _, _, stats, centers = cv2.connectedComponentsWithStats(missing)
    for ci, (x, y, ww, hh, area) in enumerate(stats[1:], 1):
        if area >= max(64, .03 * typical) and max(ww, hh) / max(1, min(ww, hh)) < 10:
            seeds.append(dict(point=centers[ci].tolist(), kind='uncovered', bounds=list(map(int, (x, y, x + ww, y + hh))), area=int(area)))
    for seed in seeds:
        point = np.asarray(seed['point'])
        reliable = [np.asarray(p.centroid.coords[0]) for j, p in enumerate(polys)
                    if j not in bad and p.area >= .65 * typical
                    and np.linalg.norm(np.asarray(p.centroid.coords[0]) - point) > .4 * np.sqrt(typical)]
        negatives = sorted(reliable, key=lambda p: np.linalg.norm(p - point))[:4]
        seed['point_coords'] = [point.tolist()] + [p.tolist() for p in negatives]
        seed['point_labels'] = [1] + [0] * len(negatives)
    fg = cv2.morphologyEx((image.max(2) > 12).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    _, lab, stats, _ = cv2.connectedComponentsWithStats(fg)
    rois = []
    for ci, (x, y, ww, hh, area) in enumerate(stats[1:], 1):
        if area < 128 or min(ww, hh) < 5:
            continue
        roi = list(map(int, (max(0, x - 8), max(0, y - 8), min(w, x + ww + 8), min(h, y + hh + 8))))
        ids = [j for j, p in enumerate(polys) if lab[min(h - 1, max(0, round(p.centroid.y))), min(w - 1, max(0, round(p.centroid.x)))] == ci]
        grid = _instances.repair_grid_count(image, roi)
        wrong_count = grid is not None and grid[0] * grid[1] >= 8 and len(ids) > 1.2 * grid[0] * grid[1]
        if wrong_count or any(j in bad for j in ids) or any(x <= s['point'][0] <= x + ww and y <= s['point'][1] <= y + hh for s in seeds):
            rois.append(dict(roi=roi, physical_grid=grid, prior_objects=len(ids)))
    return dict(seeds=seeds, components=rois)


class RepairSAM:
    """Lazy shared official SAM2.1; raw caches are atomic and checked on reuse."""
    def __init__(self):
        self.service = None
        self.predictor = None

    def identity(self, image_path, objects, routes):
        import inspect
        return dict(image_sha256=digest(image_path), geometry_sha256=_common.fingerprint([o['points'] for o in objects]),
                    routes=routes, weights_sha256=_common.sha(_common.WEIGHT), config=_common.CONFIGS['default32'],
                    sampler_sha256=_common.fingerprint(inspect.getsource(RepairSAM) + inspect.getsource(repair_routes)),
                    model_source_sha256=_legacy.source_hash('independent_sam'))

    def _model(self):
        if self.service is None:
            self.service = _frozen_independent_sam.IndependentSAM()
        return self.service

    def evidence(self, image, objects, image_path, folder, routes):
        import os, tempfile
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        identity = self.identity(image_path, objects, routes)
        paths = []
        jobs = [('component', i, row) for i, row in enumerate(routes['components'])]
        if routes['seeds']:
            jobs.append(('prompts', 0, dict(roi=[0, 0, image.shape[1], image.shape[0]])))
        for kind, index, row in jobs:
            path = folder / f'{kind}_{index:03d}.json'
            expected = dict(identity, sampling_kind=kind, sampling_region=row)
            if path.exists():
                payload = read_json(path)
                if payload.get('repair_identity') != expected or not path.with_suffix('.npz').exists() or payload.get('archive_sha256') != digest(path.with_suffix('.npz')):
                    raise ValueError('Invalid final repair SAM2 cache: ' + str(path))
                paths.append(path)
                continue
            a, b, c, d = row['roi']
            roi = image[b:d, a:c]
            if kind == 'component':
                # The frozen sampler writes its own truthful source/model identity.
                raw = folder / f'.raw_{index:03d}.json'
                self._model().generate(roi, 'automatic_component', 'runtime', raw, image_path, variant='default32')
                payload = read_json(raw)
                os.replace(raw.with_suffix('.npz'), path.with_suffix('.npz'))
                raw.unlink()
            else:
                if self.predictor is None:
                    model = self._model().model
                    from sam2.sam2_image_predictor import SAM2ImagePredictor
                    self.predictor = SAM2ImagePredictor(model)
                records, archive = [], {}
                with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                    self.predictor.set_image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
                    for seed in routes['seeds']:
                        masks, scores, _ = self.predictor.predict(point_coords=np.asarray(seed['point_coords']), point_labels=np.asarray(seed['point_labels']), multimask_output=True)
                        for mask, score in zip(masks, scores):
                            if score < .88 or not mask.any():
                                continue
                            yy, xx = np.where(mask)
                            left, top, right, bottom = int(xx.min()), int(yy.min()), int(xx.max()) + 1, int(yy.max()) + 1
                            crop = mask[top:bottom, left:right].astype(np.uint8)
                            rid = len(records)
                            archive[f'mask_{rid}'] = np.packbits(crop)
                            records.append(dict(index=rid, predicted_iou=float(score), crop_bounds=[left, top, right, bottom], mask_shape=list(crop.shape),
                                                features=_instances._frozen_sam2_auto.features(crop, image, (left, top)), seed=seed))
                with tempfile.NamedTemporaryFile(dir=folder, suffix='.npz', delete=False) as stream:
                    temporary = Path(stream.name)
                try:
                    np.savez_compressed(temporary, **archive)
                    os.replace(temporary, path.with_suffix('.npz'))
                finally:
                    temporary.unlink(missing_ok=True)
                payload = dict(records=records)
            payload['component_identity'] = dict(roi=row['roi'])
            payload['repair_identity'] = expected
            payload['archive_sha256'] = digest(path.with_suffix('.npz'))
            _common.write_json(path, payload)
            paths.append(path)
        return paths


def final_image_repairs(image, objects, image_path, workdir, service=None):
    """Repair only image-supported ownership/coverage defects; never read GT."""
    hint = _scene.rotation_refine__grid_hint(image)
    if hint is None:
        return objects, dict(actions=[], routes=dict(seeds=[], components=[]), evidence=[])
    routes = repair_routes(image, objects)
    service = service or RepairSAM()
    paths = service.evidence(image, objects, image_path, workdir, routes) if routes['components'] or routes['seeds'] else []
    typical = float(np.median([_scene.tiou__to_poly(o['points']).area for o in objects]))
    pool, groups = [], {}
    for path in paths:
        pool.extend(_instances.repair_load_candidates(image, path, hint, typical))
        if path.name.startswith('component'):
            groups[str(path)] = _instances.repair_component_candidates(image, path, hint)
    current, actions = _instances.repair_adopt(image, objects, pool, groups)
    for step in (_instances.repair_fragments, _instances.repair_shared_boundaries, _instances.repair_clip_exterior, _instances.repair_prune):
        current, rows = step(image, current)
        actions.extend(rows)
    return current, dict(actions=actions, routes=routes,
                         evidence=[dict(path=str(p.relative_to(ROOT)), metadata_sha256=digest(p), archive_sha256=digest(p.with_suffix('.npz'))) for p in paths])


def sam3_shared_routes(image, objects):
    """Route residual overlapping or uncovered shared faces; no image IDs or GT."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    from shapely.strtree import STRtree
    if np.percentile(np.ptp(image.astype(np.int16), axis=2), 99) <= 2:
        return []
    hint = _scene.rotation_refine__grid_hint(image)
    if hint is None:
        return []
    h, w = image.shape[:2]
    polys = [Polygon(o['points']) for o in objects]
    tree, bad = STRtree(polys), set()
    bad.update(i for i, obj in enumerate(objects)
               if obj.get('geometry_source') == 'robust_local_shared_physical_line' and polys[i].area >= 512)
    angle = np.deg2rad(hint['angle'])
    axes = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
    union = None
    for i, p in enumerate(polys):
        if p.area < 512:
            continue
        for jj in tree.query(p.buffer(20)):
            j = int(jj)
            q = polys[j]
            if j <= i or q.area < 512:
                continue
            overlap = p.intersection(q).area / min(p.area, q.area)
            if overlap > .5:
                if any(objects[k].get('geometry_source') == 'automatic_final_sam2_unit' for k in (i, j)):
                    bad.update((i, j))
                continue
            if overlap > .025:
                bad.update((i, j))
                continue
            delta = np.asarray(q.centroid.coords[0]) - np.asarray(p.centroid.coords[0])
            pa, qa = np.asarray(p.exterior.coords)[:-1], np.asarray(q.exterior.coords)[:-1]
            widths = [min(np.ptp(pa @ n), np.ptp(qa @ n)) for n in axes]
            axis = int(np.argmax(np.abs(axes @ delta) / np.maximum(widths, 1)))
            n = axes[axis] * (1 if axes[axis] @ delta > 0 else -1)
            local = _scene.shared_seam__edge_pair(p, q)
            if local is not None:
                n = local[0]
            t = np.array([-n[1], n[0]])
            aa, bb, ta, tb = pa @ n, qa @ n, pa @ t, qa @ t
            lo, hi = max(ta.min(), tb.min()), min(ta.max(), tb.max())
            if hi - lo < .6 * min(np.ptp(ta), np.ptp(tb)) or abs(delta @ t) > .4 * min(np.ptp(ta), np.ptp(tb)):
                continue
            center_a, center_b = p.centroid.coords[0], q.centroid.coords[0]
            na, nb = np.asarray(center_a) @ n, np.asarray(center_b) @ n
            if na >= nb:continue
            clip = Polygon([n * x + t * y for x, y in [(na,lo+.15*(hi-lo)),(nb,lo+.15*(hi-lo)),(nb,hi-.15*(hi-lo)),(na,hi-.15*(hi-lo))]])
            gap = p.union(q).convex_hull.intersection(clip)
            if union is None:
                union = unary_union(polys)
            if _instances.repair_foreground_area(image, gap.difference(union)) > max(32, .01 * min(p.area, q.area)):
                bad.update((i, j))
    if not bad:
        return []
    fg = cv2.morphologyEx((image.max(2) > 12).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    _, labels = cv2.connectedComponents(fg)
    groups = {}
    memberships = []
    for i, p in enumerate(polys):
        cx, cy = p.representative_point().coords[0]
        label = int(labels[min(h - 1, max(0, round(cy))), min(w - 1, max(0, round(cx)))])
        memberships.append(label)
        if label:
            groups.setdefault(label, []).append(i)
    selected = set(bad)
    for i in list(bad):
        group = groups.get(memberships[i], [])
        if len(group) <= 40:
            selected.update(group)
        else:
            selected.update(int(j) for j in tree.query(polys[i].buffer(20)))
    return sorted(i for i in selected if polys[i].area >= 512)



class SharedSAM3:
    """Official SAM3 box+point masks; never replace complete contours blindly."""
    def __init__(self):
        self.model = None
        self.processor = None
        self.model_sources = None

    def identity(self, image_path, objects, indexes):
        import inspect
        if self.model_sources is None:
            self.model_sources = {str(p.relative_to(ROOT)): digest(p) for p in sorted((ROOT / 'third_party/sam3/sam3').rglob('*.py'))}
        _common.verify_resources()
        return dict(image_sha256=digest(image_path), geometry_sha256=_common.fingerprint([o['points'] for o in objects]),
                    indexes=indexes, weights_sha256=_common.configuration()['models']['sam3']['sha256'],
                    sampler_sha256=_common.fingerprint(inspect.getsource(SharedSAM3)),
                    model_sources=self.model_sources, positive_point='representative_point', expanded_box_sqrt_area=.05,
                    multimask_output=True, dtype='bfloat16', binary_threshold=.5)

    def _load(self):
        if self.model is None:
            sys.path.insert(0, str(ROOT / 'third_party/sam3'))
            from sam3.model_builder import build_sam3_image_model
            from sam3.model.sam3_image_processor import Sam3Processor
            self.model = build_sam3_image_model(checkpoint_path=str(ROOT / _common.configuration()['models']['sam3']['path']),
                                               load_from_HF=False, enable_inst_interactivity=True)
            self.processor = Sam3Processor(self.model)

    def evidence(self, image, objects, image_path, path, indexes):
        import os, tempfile
        from PIL import Image
        from shapely.geometry import Polygon
        path = Path(path)
        identity = self.identity(image_path, objects, indexes)
        if path.exists():
            payload = read_json(path)
            intact = payload.get('payload_sha256') == _common.fingerprint({k: v for k, v in payload.items() if k != 'payload_sha256'})
            stored = payload.get('identity', {})
            compatible = stored.get('sampler_sha256') in _common.configuration().get('sam3_compatible_sampler_sha256', [])
            bindings_match = {k:v for k,v in stored.items() if k != 'sampler_sha256'} == {k:v for k,v in identity.items() if k != 'sampler_sha256'}
            if not intact or not bindings_match or (stored.get('sampler_sha256') != identity['sampler_sha256'] and not compatible) or not path.with_suffix('.npz').exists() or payload.get('archive_sha256') != digest(path.with_suffix('.npz')):
                raise ValueError('Invalid SAM3 shared-boundary cache: ' + str(path))
            return payload
        path.parent.mkdir(parents=True, exist_ok=True)
        self._load()
        h, w = image.shape[:2]
        records, archive = [], {}
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            state = self.processor.set_image(Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)))
            for index in indexes:
                polygon = Polygon(objects[index]['points'])
                a, b, c, d = polygon.buffer(.05 * np.sqrt(polygon.area)).bounds
                prompt_box = np.array([max(0, a), max(0, b), min(w, c), min(h, d)])
                point = np.array([polygon.representative_point().coords[0]])
                masks, scores, _ = self.model.predict_inst(state, box=prompt_box, point_coords=point, point_labels=np.array([1]), multimask_output=True)
                for mask, score in zip(masks, scores):
                    if score < .90:
                        continue
                    binary = (mask > .5).astype(np.uint8)
                    yy, xx = np.where(binary)
                    if not len(xx):
                        continue
                    left, top, right, bottom = int(xx.min()), int(yy.min()), int(xx.max()) + 1, int(yy.max()) + 1
                    crop = binary[top:bottom, left:right]
                    rid = len(records)
                    archive[f'mask_{rid}'] = np.packbits(crop)
                    records.append(dict(index=rid, object_index=index, quality=float(score), crop_bounds=[left, top, right, bottom],
                                        mask_shape=list(crop.shape), box=prompt_box.tolist(), point_coords=point.tolist(), point_labels=[1]))
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix='.npz', delete=False) as stream:
            temporary = Path(stream.name)
        try:
            np.savez_compressed(temporary, **archive)
            os.replace(temporary, path.with_suffix('.npz'))
        finally:
            temporary.unlink(missing_ok=True)
        payload = dict(identity=identity, records=records, archive_sha256=digest(path.with_suffix('.npz')))
        payload['payload_sha256'] = _common.fingerprint(payload)
        _common.write_json(path, payload)
        return payload


def sam3_shared_cache_path(workdir, indexes):
    path = Path(workdir) / 'sam3_shared.json'
    if path.exists():
        prior = read_json(path)
        if prior.get('payload_sha256') != _common.fingerprint({k:v for k,v in prior.items() if k != 'payload_sha256'}):
            raise ValueError('Invalid SAM3 shared-boundary metadata: ' + str(path))
        if prior.get('identity', {}).get('indexes') != indexes:
            path = path.with_name('sam3_shared_' + _common.fingerprint(indexes)[:12] + '.json')
    return path


def sam3_shared_repairs(image, objects, image_path, workdir, service=None, modality='EO'):
    from shapely.geometry import Polygon
    indexes = sam3_shared_routes(image, objects) if modality == 'EO' else []
    trace = dict(actions=[], indexes=indexes, evidence=None)
    current = objects
    if indexes:
        service = service or SharedSAM3()
        path = sam3_shared_cache_path(workdir, indexes)
        payload = service.evidence(image, objects, image_path, path, indexes)
        candidates, ownership_support = {}, {}
        with np.load(path.with_suffix('.npz')) as archive:
            for row in payload['records']:
                if row['quality'] < .95:
                    continue
                shape = row['mask_shape']
                mask = np.unpackbits(archive[f"mask_{row['index']}"])[:np.prod(shape)].reshape(shape)
                pts = _frozen_localization_camera_recovery.mask_polygon(mask, np.asarray(row['crop_bounds'][:2]), image.shape[1], image.shape[0])
                if not pts:
                    continue
                candidate = Polygon(pts)
                i = row['object_index']
                old = Polygon(objects[i]['points'])
                agreement = candidate.intersection(old).area / candidate.union(old).area
                if agreement < .6 or _instances.final_frame_gap__foreground_fraction(image, candidate) < .97:
                    continue
                photo = min(old.bounds[0], old.bounds[1], image.shape[1] - old.bounds[2], image.shape[0] - old.bounds[3]) <= 2
                if agreement >= .88 and (i not in ownership_support or row['quality'] > ownership_support[i]['quality']):
                    ownership_support[i] = dict(polygon=candidate, quality=row['quality'], sam2_photo=photo and objects[i].get('geometry_source') == 'automatic_final_sam2_unit')
                if row['quality'] >= .97 and (i not in candidates or row['quality'] > candidates[i]['quality']):
                    candidates[i] = dict(polygon=candidate, quality=row['quality'])
        for _ in range(2):
            current, rows = _instances.repair_shared_boundaries(image, current, model_candidates=candidates)
            trace['actions'].extend(rows)
            if not rows:
                break
        current, rows = _instances.repair_verified_photo_ownership(image, current, ownership_support)
        trace['actions'].extend(rows)
        trace['evidence'] = dict(metadata_sha256=digest(path), archive_sha256=digest(path.with_suffix('.npz')),
                                 evidence_sampler_sha256=payload['identity']['sampler_sha256'], path=str(path.relative_to(ROOT)))
    # Exterior clipping already ran in the physical stage. Repeating it with a
    # weaker trigger disturbed otherwise accurate subpixel image boundaries.
    return current, trace
