"""One command surface; model code stays outside argument and file handling."""
import argparse
import importlib
import json
import os
from pathlib import Path
import sys
from functools import lru_cache
from contextlib import ExitStack

from .common import ROOT, bootstrap, execution_sources, configuration, CACHE_NAMES, doctor
from .common import digest, fingerprint, lock, read_json, write_json

FORWARD = {'evaluate': ('evaluate','evaluate_main'), 'verify':('evaluate','verify_main'),
           'review':('review','prepare_main'), 'diagnose':('review','diagnose_main'),
           'record-review':('review','record_main')}


def _run_command(command,args):
    module,function=FORWARD[command]
    sys.argv=[str(Path(__file__).parent.parent/'solar.py')+' '+command,*args]
    operation=importlib.import_module('.'+module,__package__)
    getattr(operation,function)()
    return 0


def _profile(name):
    profiles = configuration()["profiles"]
    if name not in profiles:
        raise ValueError(f"Unknown profile: {name}")
    return profiles[name]


@lru_cache(maxsize=2)
def _scan(path, size, modified):
    return read_json(path)


def _cache_options(profile, split, key):
    from .evaluate import cache_options
    from .common import AUDIT_OUT as OUT
    path = OUT / f"scan_{split}.json"
    stat = path.stat()
    state = _scan(path, stat.st_size, stat.st_mtime_ns)[key]
    roots = {name: ROOT / value for name, value in profile["evidence"].items()}
    return cache_options(key, state, split=split, **roots)


def _refine(args):
    from .pipeline import refine, unpack_objects
    import cv2
    import torch
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(args.threads)
    image_path, boxes_path, output = args.image.resolve(), args.boxes.resolve(), args.output.resolve()
    trace_path = output.with_suffix(".trace.json")
    manifest_path = output.with_suffix(".run.json")
    destinations = [output, trace_path, manifest_path]
    if len(set(destinations)) != 3 or set(destinations) & {image_path, boxes_path}:
        raise ValueError("Output/trace/manifest must be distinct from each other and all inputs")
    with lock(output.with_name(output.name + ".lock")):
        if not args.force and any(path.exists() for path in destinations):
            raise FileExistsError("Output already exists; choose a new name or pass --force")
        payload = read_json(boxes_path)
        objects, field = unpack_objects(payload)
        options = {name + "_cache": getattr(args, name + "_cache") for name in _cache_names()}
        result, trace = refine(cv2.imread(str(image_path)), objects, args.modality, image_path,
                               workdir=args.workdir or output.parent / "cache" / output.stem,
                               input_stage=args.input_stage, **options)
        final = dict(payload, **{field: result}) if field else result
        write_json(trace_path, trace)
        write_json(output, final)
        write_json(manifest_path, dict(status="complete", input_sha256=digest(boxes_path),
            image_sha256=digest(image_path), output_sha256=digest(output), trace_sha256=digest(trace_path),
            input_stage=args.input_stage, before=len(objects), after=len(result), published=False))
    print(json.dumps(dict(output=str(output), before=len(objects), after=len(result),
                          actions=len(trace["actions"])), ensure_ascii=False))
    return 0


def _batch_worker(image_path, objects, modality, workdir, options, input_stage, threads):
    import cv2, torch
    from .pipeline import refine, RepairSAM, SharedSAM3
    torch.set_num_threads(threads)
    cv2.setNumThreads(threads)
    if not hasattr(_batch_worker, 'service'):
        _batch_worker.service = RepairSAM()
        _batch_worker.sam3_service = SharedSAM3()
    return refine(cv2.imread(str(image_path)), objects, modality, image_path,
                  workdir=workdir, input_stage=input_stage, repair_service=_batch_worker.service,
                  sam3_repair_service=_batch_worker.sam3_service, **options)


def _batch(args):
    from .pipeline import refine, RepairSAM, SharedSAM3
    from .common import verify_resources
    import cv2
    import torch
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(args.threads)
    source = args.predictions.resolve(strict=True)
    predictions = read_json(source)
    if not isinstance(predictions, dict) or not predictions:
        raise ValueError("Batch input must be a nonempty image-key to objects mapping")
    keys = read_json(args.keys) if args.keys else sorted(predictions)
    if not isinstance(keys, list) or not keys or len(set(keys)) != len(keys) or set(keys) - set(predictions):
        raise ValueError("Keys must be a nonempty list of distinct existing image keys")
    for key in keys:
        pieces = key.split("/")
        if len(pieces) != 2 or pieces[0] not in ("EO", "IR") or not pieces[1].startswith(args.split + "_") or Path(pieces[1]).name != pieces[1]:
            raise ValueError(f"Invalid image key for split {args.split}: {key}")
    output = args.output.resolve()
    if not output.is_relative_to(ROOT / "outputs"):
        raise ValueError("Batch output must be inside the project outputs directory")
    profile = _profile(args.profile) if args.profile else None
    input_stage = getattr(args, 'input_stage', 'ensemble')
    if input_stage in ('current', 'physical') and profile:
        raise ValueError('The ensemble cache profile cannot be used with current-stage repairs')
    repair_service = RepairSAM()
    sam3_service = SharedSAM3()
    identity = dict(input_sha256=digest(source), split=args.split, keys=sorted(keys),
                    execution=execution_sources(), profile=profile, input_stage=input_stage)
    manifest = output / "batch.json"
    final_path = output / f"refined_{args.split}_all.json"
    if source == final_path:
        raise ValueError("Batch output cannot replace its input")
    verify_resources()
    with lock(output / ".batch.lock"), ExitStack() as stack:
        if manifest.exists():
            if read_json(manifest)["identity"] != identity:
                raise ValueError("Resume identity changed; choose a new output directory")
        elif any(output.glob("records/*.json")) or final_path.exists():
            raise ValueError("Existing output has no batch identity; choose a new directory")
        write_json(manifest, dict(identity=identity, status="incomplete", published=False))
        results = {}
        futures = {}
        if getattr(args, 'workers', 1) > 1:
            import multiprocessing
            from concurrent.futures import ProcessPoolExecutor
            pool = stack.enter_context(ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('spawn')))
            for key in sorted(keys):
                modality, stem = key.split('/')
                if not (output / 'records' / f'{modality}_{stem}.json').exists():
                    image_path = ROOT / f'data/{args.split}/{modality}/image/{stem}.jpg'
                    options = _cache_options(profile, args.split, key) if profile else {}
                    futures[key] = pool.submit(_batch_worker, image_path, predictions[key], modality,
                        output / 'cache' / f'{modality}_{stem}', options, input_stage, args.threads)
        for number, key in enumerate(sorted(keys), 1):
            modality, stem = key.split("/")
            image_path = ROOT / f"data/{args.split}/{modality}/image/{stem}.jpg"
            options = _cache_options(profile, args.split, key) if profile else {}
            bindings = {}
            for name, path in options.items():
                if path is not None:
                    bindings[name] = dict(path=str(path.resolve()), metadata_sha256=digest(path))
                    if path.with_suffix(".npz").exists():
                        bindings[name]["archive_sha256"] = digest(path.with_suffix(".npz"))
            entry_identity = dict(batch=fingerprint(identity), image_sha256=digest(image_path),
                                  objects_sha256=fingerprint(predictions[key]), explicit_caches=bindings)
            record = output / "records" / f"{modality}_{stem}.json"
            if record.exists():
                row = read_json(record)
                if (row["identity"] != entry_identity or row["result_sha256"] != fingerprint(row["objects"])
                        or row["trace_sha256"] != fingerprint(row["trace"])):
                    raise ValueError(f"Corrupt or stale resume record: {record}")
            else:
                if key in futures:
                    try:
                        objects, trace = futures.pop(key).result()
                    except BaseException:
                        for pending in futures.values():
                            pending.cancel()
                        raise
                else:
                    objects, trace = refine(cv2.imread(str(image_path)), predictions[key], modality, image_path,
                        workdir=output / "cache" / f"{modality}_{stem}", input_stage=input_stage,
                        repair_service=repair_service, sam3_repair_service=sam3_service, **options)
                row = dict(identity=entry_identity, objects=objects, trace=trace,
                           result_sha256=fingerprint(objects), trace_sha256=fingerprint(trace))
                write_json(record, row)
            results[key] = row["objects"]
            print(f"batch {number}/{len(keys)} {key}: {len(predictions[key])} -> {len(results[key])}", flush=True)
        write_json(final_path, results)
        write_json(manifest, dict(identity=identity, status="complete", images=len(results),
            objects=sum(map(len, results.values())), predictions_sha256=digest(final_path), published=False,
            note="Geometry output. Classification and actual visual approval are separate."))
    return 0


def _cache_names():
    return CACHE_NAMES


def _doctor(args):
    report = doctor(weights=args.weights)
    if args.output:
        write_json(args.output, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["passed"] else 1


def _history(args):
    print('Original analysis/classification scripts (preserved): analysis/')
    print('Original source backup: archives/analysis_before_cleanup_20261203.tar.gz')
    print('First layout checkpoint: archives/analysis_layout_attempt1_20261203.tar.gz')
    print('Frozen source dependency: analysis/localization/'+configuration()['frozen_sources']['path'])
    return 0


def parser():
    main = argparse.ArgumentParser(description="太陽能板定位：統一推論、評分、檢視與驗證入口")
    subs = main.add_subparsers(dest="command", required=True)
    doctor = subs.add_parser("doctor", help="檢查來源、依賴、影像與模型資源")
    doctor.add_argument("--weights", action="store_true", help="核對模型權重 SHA-256")
    doctor.add_argument("--output", type=Path)
    refine = subs.add_parser("refine", help="以目前唯一流程修正單張 ensemble 結果")
    for name in ("image", "boxes", "output"):
        refine.add_argument("--" + name, type=Path, required=True)
    refine.add_argument("--modality", choices=("EO", "IR"), required=True)
    refine.add_argument("--input-stage", choices=("ensemble", "current", "physical"), default="ensemble")
    refine.add_argument("--workdir", type=Path)
    refine.add_argument("--threads", type=int, choices=range(1, 17), default=4)
    refine.add_argument("--force", action="store_true")
    for name in _cache_names():
        refine.add_argument("--" + name.replace("_", "-") + "-cache", type=Path)
    batch = subs.add_parser("batch", help="批次推論，支援嚴格核對後續跑")
    batch.add_argument("--predictions", type=Path, required=True)
    batch.add_argument("--output", type=Path, required=True)
    batch.add_argument("--keys", type=Path)
    batch.add_argument("--split", choices=("train", "test"), required=True)
    batch.add_argument("--profile", choices=("current",))
    batch.add_argument("--input-stage", choices=("ensemble", "current", "physical"), default="ensemble")
    batch.add_argument("--threads", type=int, choices=range(1, 17), default=4)
    batch.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    for name, text in (("evaluate", "評分既有 train GT"), ("review", "產生全 test 紅框檢視圖"),
                       ("diagnose", "產生 train 退步／改善對照圖"), ("verify", "驗證 API、CLI、快取及 GT 隔離")):
        subs.add_parser(name, help=text, add_help=False)
    subs.add_parser("history", help="列出保留的歷史研究及備份")
    subs.add_parser("record-review", help="記錄實際看圖後的審查", add_help=False)
    return main


def main(argv=None):
    bootstrap()
    argv = list(sys.argv[1:] if argv is None else argv)
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "outputs/.matplotlib"))
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    try:
        if argv and argv[0] in {'refine','batch','verify','review'}:
            from .common import install_inference_guard
            install_inference_guard()
        if argv and argv[0] in FORWARD:
            return _run_command(argv[0], argv[1:])
        args = parser().parse_args(argv)
        return {"refine": _refine, "batch": _batch, "doctor": _doctor, "history": _history}[args.command](args)
    except (OSError, ValueError, TypeError, RuntimeError, KeyError, ImportError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
