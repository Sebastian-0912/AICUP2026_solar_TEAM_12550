"""Generate SAM3 geometry alternatives from automatic predictions, without GT."""
import argparse
import sys
import time

import cv2
import numpy as np
import torch

from sam2_auto import ROOT,read,write,sha
from sam_auto_fusion import OUT as FUSION
from localization_fusion import previous,no_gt
from localization_shape_sam import polygon_from_mask
from tiou import to_poly

OUT=ROOT/'outputs/localization_ensemble_20261202'
WEIGHT=ROOT/'outputs/localization_refine_20261201/weights/sam3.pt'


def input_objects(split,key,old):
    path=FUSION/'applied'/split/f'{key.replace("/","_")}.json'
    if path.exists():return read(path)['results']['angular']['objects']
    return old[key]


def main(args):
    sys.addaudithook(no_gt);cv2.setNumThreads(4);torch.set_num_threads(4)
    try:open(str(ROOT/'outputs/localization_refine_20261201/gt.json'))
    except RuntimeError:pass
    else:raise AssertionError('GT audit did not block annotations')
    from localization_refine import sam_model
    model=None;tick=time.time();done=0;weight_hash=sha(WEIGHT)
    for split in args.splits:
        old=previous(split);scan=read(FUSION/f'scan_{split}.json')
        keys=[key for key in sorted(old) if args.all_images or scan[key]['eligible']]
        for key in keys:
            applied=FUSION/'applied'/split/f'{key.replace("/","_")}.json'
            if scan[key]['eligible'] and not applied.exists():continue
            dest=OUT/'sam3'/split/f'{key.replace("/","_")}.json'
            objects=input_objects(split,key,old)
            points_hash=__import__('hashlib').sha256(__import__('json').dumps([o['points'] for o in objects],sort_keys=True).encode()).hexdigest()
            if dest.exists() and read(dest)['input_points_sha256']==points_hash:continue
            mod,stem=key.split('/');path=ROOT/'data'/split/mod/'image'/f'{stem}.jpg';image=cv2.imread(str(path));height,width=image.shape[:2]
            if model is None:model=sam_model('sam3')
            records=[];archive={}
            with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
                model.set_image(cv2.cvtColor(image,cv2.COLOR_BGR2RGB))
                for start in range(0,len(objects),8):
                    chunk=objects[start:start+8];boxes=np.array([to_poly(o['points']).bounds for o in chunk])
                    mm,ss,_=model.predict(box=boxes,multimask_output=True)
                    mm=np.asarray(mm,bool).reshape(len(chunk),-1,height,width);ss=np.asarray(ss).reshape(len(chunk),-1)
                    for offset,(obj,masks,scores) in enumerate(zip(chunk,mm,ss)):
                        index=start+offset;seed=np.asarray(to_poly(obj['points']).centroid.coords[0])
                        for alternative,(mask,score) in enumerate(zip(masks,scores)):
                            points=polygon_from_mask(mask,np.zeros(2),1.,width,height,seed,False)
                            if points is None:continue
                            yy,xx=np.where(mask);a,b,c,d=int(xx.min()),int(yy.min()),int(xx.max())+1,int(yy.max())+1
                            name=f'{index}_{alternative}';archive[name]=np.packbits(mask[b:d,a:c],axis=None)
                            records.append(dict(index=index,alternative=alternative,points=points,quality=float(score),crop_bounds=[a,b,c,d],mask_shape=[d-b,c-a],mask_name=name))
            dest.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(dest.with_suffix('.npz'),**archive)
            write(dest,dict(image=key,split=split,objects=objects,records=records,width=width,height=height,no_gt=True,
                            automatic_prompts=True,prompt_source='angular SAM2 fusion polygons bounds',input_image_sha256=sha(path),weight_sha256=weight_hash,
                            input_points_sha256=points_hash))
            done+=1
            if done%10==0:print('sam3',split,done,'/',len(keys),'seconds',round(time.time()-tick,1),flush=True)
    write(OUT/'generation_manifest.json',dict(weight_sha256=weight_hash,source_sha256=sha(ROOT/'analysis/localization_ensemble_generate.py'),
                                           no_gt=True,manual_prompts=False,generated_this_run=done,seconds=time.time()-tick))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--splits',nargs='+',default=['train','test'],choices=['train','test']);ap.add_argument('--all-images',action='store_true');main(ap.parse_args())
