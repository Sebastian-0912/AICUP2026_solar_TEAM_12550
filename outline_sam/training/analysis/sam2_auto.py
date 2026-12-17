"""Detector-free SAM2 AMG experiment: inference and frozen sample protocol.

Inference reads images, site metadata and official SAM2 weights only. Annotation
and previous detector/polygon exports are blocked by a Python audit hook.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/sam2_auto_20261202'
WEIGHT=ROOT/'outputs/localization_refine_20261201/weights/sam2.1_hiera_large.pt'
TEST_KEYS=['EO/test_248','IR/test_055','IR/test_251','IR/test_194','EO/test_300','IR/test_098',
           'IR/test_071','IR/test_393','EO/test_001','IR/test_001','EO/test_588','IR/test_588']
CONFIGS={
    'default32':dict(points_per_side=32,points_per_batch=32,pred_iou_thresh=.8,stability_score_thresh=.95,
                     stability_score_offset=1.,crop_n_layers=0,box_nms_thresh=.7,min_mask_region_area=0,use_m2m=False),
    'dense64_crop1':dict(points_per_side=64,points_per_batch=16,pred_iou_thresh=.7,stability_score_thresh=.92,
                       stability_score_offset=.7,crop_n_layers=1,box_nms_thresh=.7,crop_n_points_downscale_factor=2,
                       min_mask_region_area=0,use_m2m=True),
}


def write(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,ensure_ascii=False,separators=(',',':')),encoding='utf-8')


def read(path):return json.loads(path.read_text())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def lean_generator(model,config):
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
    class LeanAMG(SAM2AutomaticMaskGenerator):
        def _process_batch(self,*args,**kwargs):
            result=super()._process_batch(*args,**kwargs)
            # Official code retains these logits across all grid batches even
            # after optional m2m. No later AMG stage reads them. Release only
            # this unused tensor; masks/scores/RLE/NMS remain official code.
            del result['low_res_masks']
            return result
    return LeanAMG(model,output_mode='uncompressed_rle',**config)


def protocol():
    file=OUT/'protocol.json'
    if file.exists():return read(file)
    groups={r['frame_id']:r['group'] for r in csv.DictReader((ROOT/'data/supplement/train_groups.csv').open())}
    frames=[]
    for group in sorted(set(groups.values())):
        choices=sorted((stem for stem,g in groups.items() if g==group),
                       key=lambda stem:hashlib.sha256(('sam2-auto-20261202:'+stem).encode()).hexdigest())
        frames.extend(choices[:2])
    result=dict(seed='sam2-auto-20261202',train=[f'{mod}/{stem}' for stem in frames for mod in ('EO','IR')],
                test=TEST_KEYS,groups={stem:groups[stem] for stem in frames},calibration_groups=['G02','G07','G10'],
                validation_groups=sorted(set(groups.values())-{'G02','G07','G10'}),configs=CONFIGS,
                note='Two deterministic frames per site, both modalities:48 train images. Frozen before inference/GT evaluation.12 prior test examples are visual diagnostics, not a random accuracy estimate. Detector saw all train; comparison is a practical train-image diagnostic.')
    write(file,result);return result


def guard(event,args):
    if event!='open' or not isinstance(args[0],(str,bytes)):return
    name=str(args[0]).replace('\\','/')
    denied=('/data/train/' in name and '/label/' in name or name.endswith('/gt.json') or '_per_gt.csv' in name
            or name.endswith('/baseline.json') or '/baseline/' in name
            or 'refined_test_boxes.json' in name or 'refined_train_boxes.json' in name
            or '/predictions/' in name or '/outputs/analysis/detect/' in name)
    if denied:raise RuntimeError('Detector-free inference cannot read annotations or baseline outputs: '+name)


def features(mask,image,origin):
    a,b=origin;height,width=mask.shape
    contours=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
    largest=max(contours,key=cv2.contourArea) if contours else None
    if largest is None:return {}
    hull=cv2.convexHull(largest); hull_area=cv2.contourArea(hull)
    rect=cv2.minAreaRect(largest);sides=sorted(rect[1]);area=int(mask.sum())
    gray=image[b:b+height,a:a+width].max(2);pixels=gray[mask>0]
    fullheight,fullwidth=image.shape[:2]
    return dict(area=area,foreground_fraction=float((pixels>8).mean()),gray_median=float(np.median(pixels)),
                solidity=float(area/max(hull_area,1.)),rectangularity=float(area/max(sides[0]*sides[1],1.)),
                aspect=float(sides[1]/max(sides[0],1.)),min_side=float(sides[0]),
                largest_component_fraction=float(cv2.contourArea(largest)/max(area,1.)),
                frame=min(a,b,fullwidth-a-width,fullheight-b-height)<=1,
                image_area_fraction=area/(fullheight*fullwidth))


def infer(args):
    proto=protocol();sys.addaudithook(guard)
    # A blocked-file probe verifies that GT cannot accidentally become an input.
    try:open(str(ROOT/'outputs/localization_refine_20261201/gt.json'))
    except RuntimeError:blocked=True
    else:raise AssertionError('GT guard failed')
    cv2.setNumThreads(4);torch.set_num_threads(4)
    sys.path.insert(0,str(ROOT/'third_party/sam2'))
    from sam2.build_sam import build_sam2
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
    from sam2.utils.amg import rle_to_mask
    model=build_sam2('configs/sam2.1/sam2.1_hiera_l.yaml',str(WEIGHT),device='cuda',apply_postprocessing=False)
    keys=[('train',k) for k in proto['train']]+[('test',k) for k in proto['test']]
    if args.keys:keys=[(split,key) for split,key in keys if key in args.keys]
    started=time.time()
    for variant in args.variants:
        config=CONFIGS[variant];generator=lean_generator(model,config)
        for n,(split,key) in enumerate(keys):
            name=key.replace('/','_');target=OUT/'raw'/variant/split/f'{name}.json'
            if target.exists():
                cached=read(target);assert cached['config']==config
                continue
            mod,stem=key.split('/');path=ROOT/'data'/split/mod/'image'/f'{stem}.jpg';image=cv2.imread(str(path))
            assert image is not None,path
            tick=time.time()
            with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
                annotations=generator.generate(cv2.cvtColor(image,cv2.COLOR_BGR2RGB))
            records=[];archive={}
            for i,ann in enumerate(annotations):
                mask=rle_to_mask(ann.pop('segmentation')).astype(np.uint8)
                yy,xx=np.where(mask)
                if not len(xx):continue
                a,b,c,d=int(xx.min()),int(yy.min()),int(xx.max())+1,int(yy.max())+1
                crop=mask[b:d,a:c];index=len(records)
                archive[f'mask_{index}']=np.packbits(crop,axis=None)
                records.append(dict(index=index,**ann,crop_bounds=[a,b,c,d],mask_shape=list(crop.shape),features=features(crop,image,(a,b))))
            target.parent.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(target.with_suffix('.npz'),**archive)
            elapsed=time.time()-tick
            write(target,dict(image=key,split=split,width=image.shape[1],height=image.shape[0],config=config,
                              input_image_sha256=sha(path),records=records,elapsed_seconds=elapsed,
                              no_detector=True,no_gt=True,guard_probe_passed=blocked))
            print(variant,split,key,len(records),'masks',round(elapsed,2),'sec',n+1,'/',len(keys),flush=True)
    write(OUT/'inference_manifest.json',dict(weights_sha256=sha(WEIGHT),source_sha256=sha(Path(__file__)),configs=CONFIGS,
          official_reference='https://github.com/facebookresearch/sam2/blob/main/notebooks/automatic_mask_generator_example.ipynb',
          changes_from_official_example='points_per_batch32 default /16 dense for memory; min_mask_region_area0 to retain raw regions; RLE serialization; geometry/semantic filters are evaluated separately',
          detector_inputs=False,annotation_inputs=False,regular_point_grid_only=True,guard_probe_passed=blocked,elapsed_seconds=time.time()-started))


def masks(path):
    payload=read(path);archive=np.load(path.with_suffix('.npz'),allow_pickle=False)
    try:
        for record in payload['records']:
            shape=tuple(record['mask_shape']);count=int(np.prod(shape))
            yield record,np.unpackbits(archive[f'mask_{record["index"]}'],count=count).reshape(shape)
    finally:archive.close()


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--variants',nargs='+',choices=list(CONFIGS),default=list(CONFIGS))
    ap.add_argument('--keys',nargs='+');infer(ap.parse_args())
