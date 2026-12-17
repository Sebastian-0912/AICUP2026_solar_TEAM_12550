"""Shared paths, strict I/O, resource checks and reproducible source identities."""
from __future__ import annotations
from contextlib import contextmanager
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile

ROOT=next(path for path in Path(__file__).resolve().parents if (path/'baseline/pipeline.py').is_file() and (path/'data').is_dir())
PACKAGE=Path(__file__).resolve().parent
SAM_OUT=ROOT/'outputs/sam2_auto_20261202'
AUDIT_OUT=ROOT/'outputs/localization_audit_20261202'
WEIGHT=ROOT/'outputs/localization_refine_20261201/weights/sam2.1_hiera_large.pt'
CACHE_NAMES=('sam2','local','tiled','semantic','outer_tiled','camera','camera_crop','camera_semantic','near_camera','residual','background','late','foreign','final_prompt')
CONFIGS={
 'default32':dict(points_per_side=32,points_per_batch=32,pred_iou_thresh=.8,stability_score_thresh=.95,stability_score_offset=1.,crop_n_layers=0,box_nms_thresh=.7,min_mask_region_area=0,use_m2m=False),
 'dense64_crop1':dict(points_per_side=64,points_per_batch=16,pred_iou_thresh=.7,stability_score_thresh=.92,stability_score_offset=.7,crop_n_layers=1,box_nms_thresh=.7,crop_n_points_downscale_factor=2,min_mask_region_area=0,use_m2m=True),
}

def bootstrap():
    paths=[str(ROOT/'third_party/localization_deps'/name) for name in ('selector','geometry','sam','sam3') if (ROOT/'third_party/localization_deps'/name).is_dir()]
    sys.path[0:0]=[p for p in paths if p not in sys.path]
    parent=str(PACKAGE.parent)
    old=os.environ.get('PYTHONPATH','').split(os.pathsep)
    os.environ['PYTHONPATH']=os.pathsep.join(dict.fromkeys([parent,*paths,*filter(None,old)]))
    os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'outputs/.matplotlib'))
    os.environ.setdefault('OMP_NUM_THREADS','1')


def _reject_constant(value):
    raise ValueError('Non-finite JSON number: '+value)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'),parse_constant=_reject_constant)


def configuration():
    return read_json(PACKAGE/'config.json')


def frozen_archive_path():
    return PACKAGE / configuration()["frozen_sources"]["path"]


def code_path(domain):
    return str(PACKAGE/(domain+'.py'))


def digest(path):
    value=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):
            value.update(block)
    return value.hexdigest()


def sha(path):
    path=Path(path)
    absolute=path.absolute()
    if absolute.parent==ROOT/'analysis' and absolute.suffix=='.py':
        domain=configuration()['source_map'].get(absolute.stem)
        if domain=='frozen':
            from .legacy import source_hash
            return source_hash(absolute.stem)
        if domain is not None:
            return digest(code_path(domain))
    return digest(path)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode()).hexdigest()


def write_json(path,value):
    path=Path(path)
    data=json.dumps(value,ensure_ascii=False,allow_nan=False,separators=(',',':'))
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=None
    try:
        with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8',dir=path.parent,prefix='.'+path.name+'.',suffix='.tmp',delete=False) as stream:
            temporary=Path(stream.name)
            stream.write(data);stream.flush();os.fsync(stream.fileno())
        os.replace(temporary,path)
    finally:
        if temporary is not None:temporary.unlink(missing_ok=True)


@contextmanager
def lock(path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a') as stream:
        try:fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as error:raise RuntimeError('Another process is using this output/cache: '+str(path)) from error
        try:yield
        finally:fcntl.flock(stream,fcntl.LOCK_UN)


_checked_weights={}
def verify_resources():
    for name,entry in configuration()['models'].items():
        path=ROOT/entry['path'];stat=path.stat()
        version=(str(path),stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns,entry['sha256'])
        if _checked_weights.get(name)!=version:
            if digest(path)!=entry['sha256']:raise ValueError('Pinned model weight changed: '+str(path))
            _checked_weights[name]=version


def execution_sources():
    paths=[*sorted(PACKAGE.glob('*.py')),PACKAGE/'config.json',frozen_archive_path(),PACKAGE.parent/'solar.py']
    return {str(p.relative_to(ROOT)):digest(p) for p in paths if p.is_file()}


def no_gt(event,args):
    if event!='open' or not isinstance(args[0],(str,bytes)):return
    name=str(args[0]).replace('\\','/')
    if ('/data/train/' in name and '/label/' in name) or name.endswith('/gt.json') or '_per_gt.csv' in name:
        raise RuntimeError('Localization inference may not read GT: '+name)


def doctor(weights=False):
    bootstrap()
    errors=[]
    required=('torch','torchvision','numpy','cv2','shapely','sklearn','scipy','matplotlib','hydra','omegaconf','iopath','pycocotools','ftfy','einops','timm','transformers','huggingface_hub')
    modules={name:importlib.util.find_spec(name) is not None for name in required}
    errors.extend('Missing dependency: '+n for n,v in modules.items() if not v)
    repositories={'sam2':ROOT/'third_party/sam2/sam2/build_sam.py','sam3':ROOT/'third_party/sam3/sam3/model_builder.py'}
    errors.extend('Missing official model source: '+str(path) for path in repositories.values() if not path.is_file())
    config=configuration();bundle=frozen_archive_path()
    if not bundle.is_file() or digest(bundle)!=config['frozen_sources']['sha256']:errors.append('Frozen source archive is missing or changed')
    for entry in config['models'].values():
        p=ROOT/entry['path']
        if not p.is_file() or (weights and digest(p)!=entry['sha256']):errors.append('Missing or altered model: '+str(p))
    return dict(passed=not errors,python=sys.version.split()[0],source_files=len(list(PACKAGE.glob('*.py'))),dependencies=modules,weights_verified=weights,errors=errors,note='Integrity checks do not certify image quality or test accuracy.')

bootstrap()


_guard_installed=False
def install_inference_guard():
    global _guard_installed
    if not _guard_installed:
        sys.addaudithook(no_gt)
        _guard_installed=True


_SOURCE_SNAPSHOT=execution_sources()
def verify_sources():
    if execution_sources()!=_SOURCE_SNAPSHOT:
        raise RuntimeError('Source/configuration changed after process start; restart with a new output directory')
