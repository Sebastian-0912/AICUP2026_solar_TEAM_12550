"""Existing-GT train metrics and separate no-GT runtime verification."""
import argparse, collections, copy, csv, json, subprocess, sys
from pathlib import Path
import cv2
import numpy as np
import shapely
import torch
from .common import ROOT, AUDIT_OUT as OUT, read_json as read, write_json as write, sha, configuration, no_gt
from . import legacy as _legacy
from .scene import tiou__to_poly as to_poly
def refine(*args,**kwargs):
    from .common import install_inference_guard
    install_inference_guard()
    from .pipeline import refine as run
    return run(*args,**kwargs)
from .scene import audit_refine__needs_global as needs_global
from .scene import audit_refine__cache_path as cache_path
geometry_hash = _legacy.module('localization_audit_semantic_context').geometry_hash
unordered_signature = _legacy.module('localization_inventory_apply').unordered_signature
THRESHOLDS=(.5,.9,.95,.99)

def match(g, p):
    (ng, npred) = (len(g), len(p))
    inter = np.zeros((ng, npred), dtype=float)
    if ng and npred:
        inter = shapely.area(shapely.intersection(np.array(g, object)[:, None], np.array(p, object)[None, :]))
    (ga, pa) = (np.array([x.area for x in g]), np.array([x.area for x in p]))
    denom = ga[:, None] + pa[None, :] - inter
    ious = np.divide(inter, denom, out=np.zeros_like(inter), where=denom > 0)
    (gi, pi) = np.where(ious > 0)
    order = np.lexsort((pi, gi, -ious[gi, pi]))
    (used_g, used_p, pairs) = (set(), set(), [])
    for ix in order:
        (a, b) = (int(gi[ix]), int(pi[ix]))
        if a not in used_g and b not in used_p:
            used_g.add(a)
            used_p.add(b)
            overlap = float(ious[a, b])
            pairs.append((a, b, overlap, 2 * overlap / (1 + overlap)))
    return pairs

def metrics(gt, objects):
    pairs = match([to_poly(o['points']) for o in gt], [to_poly(o['points']) for o in objects])
    scores = {i: v for (i, _, v, _) in pairs}
    return dict(ng=len(gt), np=len(objects), iou=sum((v[2] for v in pairs)), dice=sum((v[3] for v in pairs)), tp={str(t): sum((v[2] >= t for v in pairs)) for t in THRESHOLDS}, per_gt=[scores.get(i, 0.0) for i in range(len(gt))])

def summary(rows):
    ng = sum((r['ng'] for r in rows))
    n = sum((r['np'] for r in rows))
    result = dict(images=len(rows), n_gt=ng, n_pred=n, iou=sum((r['iou'] for r in rows)) / max(ng, 1), dice=sum((r['dice'] for r in rows)) / max(ng, 1))
    for t in THRESHOLDS:
        tp = sum((r['tp'][str(t)] for r in rows))
        s = str(round(100 * t))
        result.update({f'tp_{s}': tp, f'fp_{s}': n - tp, f'fn_{s}': ng - tp, f'f1_{s}': 2 * tp / max(ng + n, 1)})
    return result

def signature(objects):
    return sorted((tuple(map(tuple, o['points'])) for o in objects))

def _evaluate(args):
    gt = read(ROOT / 'outputs/localization_refine_20261201/gt.json')
    old_path = ROOT / 'outputs/localization_ensemble_20261202/predictions/refined_train_all.json'
    old = read(old_path)
    new = read(args.predictions)
    assert set(old) == set(new) == set(gt)
    rows = {}
    for (n, k) in enumerate(sorted(old)):
        # Equal object counts cannot establish that an old score cache belongs
        # to these polygon coordinates. Score the actual supplied geometry.
        a = metrics(gt[k], old[k])
        b = a if signature(old[k]) == signature(new[k]) else metrics(gt[k], new[k])
        rows[k] = dict(previous=a, final=b)
        if (n + 1) % 300 == 0:
            print('inventory score', n + 1, flush=True)
    with (ROOT / 'data/supplement/train_groups.csv').open() as stream:
        groups = {r['frame_id']: r['group'] for r in csv.DictReader(stream)}
    report = {name: summary([r[name] for r in rows.values()]) for name in ['previous', 'final']}
    report['by_group'] = {g: {name: summary([r[name] for (k, r) in rows.items() if groups[k.split('/')[1]] == g]) for name in ['previous', 'final']} for g in sorted(set(groups.values()))}
    report['by_modality'] = {m: {name: summary([r[name] for (k, r) in rows.items() if k.startswith(m + '/')]) for name in ['previous', 'final']} for m in ['EO', 'IR']}
    report['changed'] = [dict(image=k, before=rows[k]['previous']['iou'] / max(len(gt[k]), 1), after=rows[k]['final']['iou'] / max(len(gt[k]), 1), before_count=len(old[k]), after_count=len(new[k])) for k in old if signature(old[k]) != signature(new[k])]
    report['tp50_regressions'] = [k for (k, r) in rows.items() if r['final']['tp']['0.5'] < r['previous']['tp']['0.5']]
    report['per_gt_improve_degrade_unchanged'] = [sum((b - a > 1e-12 if mode == 0 else a - b > 1e-12 if mode == 1 else abs(b - a) <= 1e-12 for r in rows.values() for (a, b) in zip(r['previous']['per_gt'], r['final']['per_gt']))) for mode in range(3)]
    report.update(predictions_sha256=sha(args.predictions), previous_sha256=sha(old_path),
                  gt_sha256=sha(ROOT / 'outputs/localization_refine_20261201/gt.json'), evaluator_sha256=sha(Path(__file__)),
                  note='Freshly scored adaptive train diagnostic; original GT retained. Polygon IoU/Dice and localization F1 are not the official classification/reason score. No test GT or new human annotations used.')
    write(args.output, report)
    write(args.output.with_name(args.output.stem + '_per_image.json'), rows)
    print({k: report[k] for k in ['previous', 'final', 'tp50_regressions', 'per_gt_improve_degrade_unchanged']}, flush=True)

def evaluate_main():
    p=argparse.ArgumentParser(description="Polygon IoU/Dice and localization F1 on existing train GT")
    p.add_argument("--predictions",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    if args.predictions.resolve()==args.output.resolve():raise ValueError("Output cannot replace predictions")
    _evaluate(args)

def cache_options(key, state, near_root=None, residual_root=None, background_root=None, split='test', late_root=None, foreign_root=None, final_prompt_root=None):
    (m, s) = key.split('/')

    def existing(path):
        return path if path.exists() else None
    return dict(sam2_cache=cache_path(split, key, state['median_area']) if needs_global(state) else None, local_cache=existing(OUT / f'local_sam/{split}/{m}_{s}.json'), tiled_cache=existing(OUT / f'tiled_sam/{split}/{m}_{s}.json'), outer_tiled_cache=existing(OUT / f'tiled_sam/{split}/{m}_{s}.json'), semantic_cache=existing(OUT / f'semantic_context/{split}/{m}_{s}.json'), camera_cache=ROOT / f'outputs/localization_review_20261203/camera_core_v3/{split}/{m}_{s}.json', camera_crop_cache=ROOT / f'outputs/localization_review_20261203/camera_crop_v1/{split}/{m}_{s}.json', camera_semantic_cache=existing(ROOT / f'outputs/localization_review_20261203/camera_core_semantic_v3/{split}/{m}_{s}.json'), near_camera_cache=existing(near_root / f'{split}/{m}_{s}.json') if near_root else None, residual_cache=existing(residual_root / f'{split}/{m}_{s}.json') if residual_root else None, background_cache=existing(background_root / f'{split}/{m}_{s}.json') if background_root else None, late_cache=existing(late_root / f'{split}/{m}_{s}.json') if late_root else None, foreign_cache=existing(foreign_root / f'{split}/{m}_{s}.json') if foreign_root else None, final_prompt_cache=existing(final_prompt_root / f'{split}/{m}_{s}.json') if final_prompt_root else None)

def verify_main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--expected', type=Path)
    p.add_argument('--profile', choices=['current'])
    p.add_argument('--keys', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--fresh', action='store_true')
    p.add_argument('--near-root', type=Path)
    p.add_argument('--residual-root', type=Path)
    p.add_argument('--background-root', type=Path)
    p.add_argument('--late-root', type=Path)
    p.add_argument('--foreign-root', type=Path)
    p.add_argument('--final-prompt-root', type=Path)
    p.add_argument('--split', choices=['train', 'test'], default='test')
    args = p.parse_args()
    if args.profile:
        profile=configuration()['profiles'][args.profile]
        if args.expected is None:args.expected=ROOT/profile['expected']/f'refined_{args.split}_all.json'
        for name,path in profile['evidence'].items():
            if getattr(args,name) is None:setattr(args,name,ROOT/path)
    if args.expected is None:p.error('--expected or --profile is required')
    if args.fresh and (args.output/'work').exists() and any((args.output/'work').rglob('*.json')):
        p.error('Fresh verification requires an empty work directory')
    args.output.mkdir(parents=True, exist_ok=True)
    original_path = ROOT / f'outputs/localization_ensemble_20261202/predictions/refined_{args.split}_all.json'
    original = read(original_path)
    expected = read(args.expected)
    scan = read(OUT / f'scan_{args.split}.json')
    original_sha = sha(original_path)
    expected_sha = sha(args.expected)
    from .common import no_gt
    sys.addaudithook(no_gt)
    torch.set_num_threads(4)
    cv2.setNumThreads(4)
    try:
        open(str(ROOT / 'outputs/localization_refine_20261201/gt.json'))
    except RuntimeError:
        guard = True
    else:
        raise AssertionError('GT audit guard failed')
    results = []
    rows = {}
    keys = read(args.keys)
    for (number, key) in enumerate(keys):
        (m, s) = key.split('/')
        path = ROOT / f'data/{args.split}/{m}/image/{s}.jpg'
        image = cv2.imread(str(path))
        options = {} if args.fresh else cache_options(key, scan[key], args.near_root, args.residual_root, args.background_root, args.split, args.late_root, args.foreign_root, args.final_prompt_root)
        workdir = args.output / 'work' / f'{m}_{s}'
        (actual, trace) = refine(image, copy.deepcopy(original[key]), m, path, workdir=workdir, **options)
        same = unordered_signature(actual) == unordered_signature(expected[key])
        write(args.output / f'{m}_{s}_api.json', actual)
        write(args.output / f'{m}_{s}_trace.json', trace)
        row = dict(image=key, api_matches_batch=same, expected_geometry_sha256=geometry_hash(expected[key]), actual_geometry_sha256=geometry_hash(actual), fresh_model_inference=args.fresh)
        if not args.fresh and number < 2:
            perturbed = [dict(o, label='classification_perturbation', reason='reason perturbation', class_id=-999) for o in copy.deepcopy(original[key])]
            (alternative, _) = refine(image, perturbed, m, path, workdir=workdir, **options)
            row['class_reason_independent'] = unordered_signature(alternative) == unordered_signature(actual)
            boxes = args.output / f'{m}_{s}_input.json'
            output = args.output / f'{m}_{s}_cli.json'
            write(boxes, dict(objects=original[key]))
            command = [sys.executable, str(Path(__file__).parent.parent/'solar.py'), 'refine', '--image', str(path), '--boxes', str(boxes), '--output', str(output), '--modality', m, '--workdir', str(workdir), '--force']
            for (name, value) in options.items():
                if value is not None:
                    command.extend(['--' + name.replace('_', '-'), str(value)])
            cli = subprocess.run(command, capture_output=True, text=True, cwd=ROOT)
            row['cli_returncode'] = cli.returncode
            row['cli_matches_api'] = cli.returncode == 0 and unordered_signature(read(output)['objects']) == unordered_signature(actual)
            if cli.returncode:
                row['cli_error'] = cli.stderr[-3000:]
        rows[key] = row
        results.append(same and row.get('class_reason_independent', True) and row.get('cli_matches_api', True))
        print('runtime check', number + 1, len(keys), key, row, flush=True)
    if not args.fresh and keys:
        key = keys[0]
        (m, s) = key.split('/')
        options = cache_options(key, scan[key], args.near_root, args.residual_root, args.background_root, args.split, args.late_root, args.foreign_root, args.final_prompt_root)
        bad = args.output / 'corrupt_camera.json'
        payload = read(options['camera_cache'])
        payload['identity']['image_sha256'] = '0' * 64
        write(bad, payload)
        before = sha(bad)
        options['camera_cache'] = bad
        path = ROOT / f'data/{args.split}/{m}/image/{s}.jpg'
        try:
            refine(cv2.imread(str(path)), original[key], m, path, workdir=args.output / 'corrupt_work', **options)
        except ValueError as error:
            rejected = 'camera SAM cache identity mismatch' in str(error)
        else:
            rejected = False
        assert rejected and sha(bad) == before, 'Explicit corrupt cache was not safely rejected'
        corrupt_branches = {}
        for field in ['residual_cache', 'background_cache', 'near_camera_cache', 'late_cache', 'foreign_cache', 'final_prompt_cache']:
            options = cache_options(key, scan[key], args.near_root, args.residual_root, args.background_root, args.split, args.late_root, args.foreign_root, args.final_prompt_root)
            field_key = key
            if options[field] is None:
                for candidate_key in keys:
                    candidate_options = cache_options(candidate_key, scan[candidate_key], args.near_root, args.residual_root, args.background_root, args.split, args.late_root, args.foreign_root, args.final_prompt_root)
                    if candidate_options[field] is not None:
                        field_key = candidate_key
                        options = candidate_options
                        break
                else:
                    continue
            (field_m, field_s) = field_key.split('/')
            field_path = ROOT / f'data/{args.split}/{field_m}/image/{field_s}.jpg'
            bad = args.output / f'corrupt_{field}.json'
            payload = read(options[field])
            payload['identity']['geometry_sha256'] = '0' * 64
            write(bad, payload)
            before = sha(bad)
            options[field] = bad
            try:
                refine(cv2.imread(str(field_path)), original[field_key], field_m, field_path, workdir=args.output / f'corrupt_{field}_work', **options)
            except ValueError as error:
                safe = 'cache identity mismatch' in str(error)
            else:
                safe = False
            assert safe and sha(bad) == before, ('Invalid explicit evidence was accepted or overwritten', field)
            corrupt_branches[field] = True
    else:
        rejected = None
        corrupt_branches = {}
    assert sha(original_path) == original_sha and sha(args.expected) == expected_sha
    report = dict(cases=rows, passed=all(results), gt_guard_probe_passed=guard, corrupt_explicit_cache_rejected=rejected, expected_sha256=expected_sha, source_predictions_sha256=original_sha, fresh=args.fresh, split=args.split, corrupt_additional_branches_rejected=corrupt_branches, note='Geometry parity and no-GT applicability checks; not a test-set accuracy estimate.')
    write(args.output / 'verification.json', report)
    if not all(results):
        raise RuntimeError('Runtime mismatch retained; see verification.json')
