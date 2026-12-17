"""Scan, run and evaluate independent-SAM fusion without changing prior outputs."""
import argparse
import collections
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

from sam2_auto import ROOT,read,write
from sam_auto_fusion import OUT,risk,cache_path,candidates,fuse,POLICIES


def previous(split):
    path=ROOT/('outputs/localization_tail_20261202/predictions/rescue_selected_all.json' if split=='train' else 'outputs/localization_test_20261202/predictions/refined_test_all.json')
    return read(path)


def no_gt(event,args):
    if event!='open' or not isinstance(args[0],(str,bytes)):return
    name=str(args[0]).replace('\\','/')
    if '/data/train/' in name and '/label/' in name or name.endswith('/gt.json') or '_per_gt.csv' in name:
        raise RuntimeError('Fusion inference may not read GT: '+name)


def scan(args):
    sys.addaudithook(no_gt);cv2.setNumThreads(4);started=time.time()
    for split in args.splits:
        source=previous(split);rows={}
        for n,(key,objects) in enumerate(sorted(source.items())):
            mod,stem=key.split('/');image=cv2.imread(str(ROOT/'data'/split/mod/'image'/f'{stem}.jpg'))
            rows[key]=risk(image,objects)
            if (n+1)%100==0:print('scan',split,n+1,'/',len(source),'eligible',sum(r['eligible'] for r in rows.values()),'seconds',round(time.time()-started,1),flush=True)
        write(OUT/f'scan_{split}.json',rows)
        summary=dict(images=len(rows),eligible=sum(r['eligible'] for r in rows.values()),by_modality={mod:sum(r['eligible'] for key,r in rows.items() if key.startswith(mod+'/')) for mod in ('EO','IR')},
                     reasons=dict(collections.Counter(reason for r in rows.values() for reason in r['reasons'])),
                     max_overlap_excess=max(r['overlap_excess'] for r in rows.values()),no_gt=True)
        write(OUT/f'scan_{split}_summary.json',summary);print(split,summary,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('action',choices=['scan']);ap.add_argument('--splits',nargs='+',default=['train','test'],choices=['train','test']);args=ap.parse_args();scan(args)
