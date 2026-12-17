"""Prepare observable candidate features; no GT is read in this process."""
import argparse
import hashlib
import sys
import time

import cv2

from sam2_auto import ROOT,read,write,sha
from sam_auto_fusion import OUT as FUSION
from localization_fusion import no_gt
from localization_ensemble_generate import OUT
from geometry_ensemble import alternatives,FEATURES
from rotation_refine import grid_hint


def main(args):
    sys.addaudithook(no_gt);cv2.setNumThreads(4);source_hash=sha(ROOT/'analysis/geometry_ensemble.py');done=0;tick=time.time()
    for split in args.splits:
        for path in sorted((OUT/'sam3'/split).glob('*.json')):
            shard,parts=map(int,args.shard.split('/'))
            if int(hashlib.sha256(path.name.encode()).hexdigest(),16)%parts!=shard:continue
            record=read(path);key=record['image'];dest=OUT/'candidates'/split/path.name
            applied=FUSION/'applied'/split/path.name;fusion_hash=sha(applied) if applied.exists() else None
            if dest.exists():
                old=read(dest)
                if old['source_sha256']==source_hash and old['sam3_sha256']==sha(path) and old.get('fusion_sha256')==fusion_hash:continue
            mod,stem=key.split('/');image=cv2.imread(str(ROOT/'data'/split/mod/'image'/f'{stem}.jpg'))
            row=read(applied) if applied.exists() else None;hint=grid_hint(image) or dict(angle=0.,confidence=0.,lines=0)
            objects=record['objects'];independent=row['boundary_proposals'] if row else [];fine=row['results']['fine']['objects'] if row else []
            candidates=alternatives(image,objects,record['records'],independent,fine,hint,mod)
            write(dest,dict(image=key,objects=objects,candidates=candidates,feature_names=FEATURES,scene=hint,
                            source_sha256=source_hash,sam3_sha256=sha(path),fusion_sha256=fusion_hash,no_gt=True))
            done+=1
            if done%20==0:print('ensemble features',split,done,'seconds',round(time.time()-tick,1),flush=True)
    print('completed',done,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--splits',nargs='+',default=['train','test'],choices=['train','test']);ap.add_argument('--shard',default='0/1');main(ap.parse_args())
