"""Separate GT evaluation and automatic candidate selection for detector-free AMG.

All SAM masks are generated and saved by sam2_auto.py before this process reads
annotations. Selection uses calibration sites only; masks are never GT prompts.
Metrics rasterize both the old and new methods to the same native pixel grid.
"""
import argparse
import collections
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from sam2_auto import ROOT,OUT,CONFIGS,protocol,read,write,masks

POLICIES=('raw','foreground','rect','rect_quality','rect_outer')
THRESHOLDS=(.5,.75,.9,.95,.99)


def intersect(a,b):
    ra,ma=a;rb,mb=b
    a0,b0,a1,b1=ra['crop_bounds'];c0,d0,c1,d1=rb['crop_bounds']
    x0,y0,x1,y1=max(a0,c0),max(b0,d0),min(a1,c1),min(b1,d1)
    if x0>=x1 or y0>=y1:return 0
    return int(np.count_nonzero(ma[y0-b0:y1-b0,x0-a0:x1-a0]&mb[y0-d0:y1-d0,x0-c0:x1-c0]))


def automatic_indexes(items,policy):
    if policy=='raw':return list(range(len(items)))
    candidates=[]
    for i,(r,_) in enumerate(items):
        f=r['features']
        if f['area']<16 or f['foreground_fraction']<.85 or f['largest_component_fraction']<.75:continue
        if policy!='foreground':
            if f['solidity']<.75 or f['aspect']>12 or f['min_side']<2:continue
            if not f['frame'] and (f['rectangularity']<.72 or not 1.15<=f['aspect']<=4.5):continue
            if f['frame'] and f['rectangularity']<.35:continue
        candidates.append(i)
    if policy in ('foreground','rect'):return candidates
    if policy=='rect_outer':candidates.sort(key=lambda i:(-items[i][0]['area'],-items[i][0]['predicted_iou'],i))
    else:candidates.sort(key=lambda i:(-items[i][0]['predicted_iou']-.1*items[i][0]['stability_score'],i))
    kept=[]
    for i in candidates:
        if any(intersect(items[i],items[j])/min(items[i][0]['area'],items[j][0]['area'])>=.85 for j in kept):continue
        kept.append(i)
    return sorted(kept)


def raster(objects,width,height):
    result=[]
    for index,obj in enumerate(objects):
        points=np.asarray(obj['points'],float)
        if len(points)==2:
            (x0,y0),(x1,y1)=points;points=np.array([[x0,y0],[x1,y0],[x1,y1],[x0,y1]])
        canvas=np.zeros((height,width),np.uint8)
        cv2.fillPoly(canvas,[np.rint(points).astype(np.int32)],1)
        yy,xx=np.where(canvas)
        if not len(xx):raise ValueError(('Empty native pixel polygon',obj))
        a,b,c,d=int(xx.min()),int(yy.min()),int(xx.max())+1,int(yy.max())+1
        result.append((dict(index=index,crop_bounds=[a,b,c,d],area=int(canvas.sum())),canvas[b:d,a:c]))
    return result


def image_metrics(gt,pred,width,height):
    ng,npred=len(gt),len(pred);ious=np.zeros((ng,npred),float)
    for gi,g in enumerate(gt):
        for pi,p in enumerate(pred):
            common=intersect(g,p)
            if common:ious[gi,pi]=common/(g[0]['area']+p[0]['area']-common)
    gi,pi=np.where(ious>0);order=np.lexsort((pi,gi,-ious[gi,pi]));usedg=set();usedp=set();pairs=[]
    for n in order:
        a,b=int(gi[n]),int(pi[n])
        if a not in usedg and b not in usedp:
            usedg.add(a);usedp.add(b);pairs.append([a,b,float(ious[a,b])])
    matched={a:score for a,_,score in pairs}
    sums=dict(ng=ng,np=npred,iou=sum(matched.values()),dice=sum(2*s/(1+s) for s in matched.values()),
              tp={str(t):sum(s>=t for s in matched.values()) for t in THRESHOLDS},
              oracle={str(t):int((ious.max(1)>=t).sum()) if npred else 0 for t in THRESHOLDS})
    union=[]
    for objects in (gt,pred):
        canvas=np.zeros((height,width),np.uint8)
        for r,m in objects:
            a,b,c,d=r['crop_bounds'];canvas[b:d,a:c]|=m
        union.append(canvas)
    sums['union_intersection']=int(np.count_nonzero(union[0]&union[1]));sums['union_gt']=int(union[0].sum());sums['union_pred']=int(union[1].sum())
    return dict(sums=sums,pairs=pairs,per_gt=[matched.get(i,0.) for i in range(ng)],
                candidate_best_per_gt=ious.max(1).tolist() if npred else [0.]*ng)


def summary(rows):
    counts=dict(images=len(rows),n_gt=sum(r['sums']['ng'] for r in rows),n_pred=sum(r['sums']['np'] for r in rows))
    ng,npred=counts['n_gt'],counts['n_pred']
    counts.update(iou=sum(r['sums']['iou'] for r in rows)/max(ng,1),dice=sum(r['sums']['dice'] for r in rows)/max(ng,1))
    for t in THRESHOLDS:
        tp=sum(r['sums']['tp'][str(t)] for r in rows);suffix=str(round(t*100))
        counts.update({f'tp_{suffix}':tp,f'fp_{suffix}':npred-tp,f'fn_{suffix}':ng-tp,
                       f'precision_{suffix}':tp/max(npred,1),f'recall_{suffix}':tp/max(ng,1),f'f1_{suffix}':2*tp/max(ng+npred,1),
                       f'candidate_oracle_recall_{suffix}':sum(r['sums']['oracle'][str(t)] for r in rows)/max(ng,1)})
    common=sum(r['sums']['union_intersection'] for r in rows);g=sum(r['sums']['union_gt'] for r in rows);p=sum(r['sums']['union_pred'] for r in rows)
    counts.update(union_iou=common/max(g+p-common,1),union_dice=2*common/max(g+p,1))
    return counts


def compare_inputs():
    from failure_analysis import apply,load_pred_raw,CLASSES
    baseline=apply(load_pred_raw(str(ROOT/'outputs/analysis/detect'),str(ROOT/'data/train')),{c:.25 for c in CLASSES})
    return dict(baseline_rectangle=baseline,current=read(ROOT/'outputs/localization_tail_20261202/predictions/rescue_selected_all.json'))


def evaluate(args):
    proto=protocol(); comparisons=compare_inputs();gtall=read(ROOT/'outputs/localization_refine_20261201/gt.json')
    variants=args.variants; allrows={}; payloads={}
    for key in proto['train']:
        mod,stem=key.split('/');image=cv2.imread(str(ROOT/'data/train'/mod/'image'/f'{stem}.jpg'));height,width=image.shape[:2]
        gt=raster(gtall[key],width,height);perimage={}
        for method,objects in comparisons.items():
            dest=OUT/'metrics/per_image'/method/f'{mod}_{stem}.json'
            result=read(dest) if dest.exists() else image_metrics(gt,raster(objects[key],width,height),width,height)
            write(dest,result);perimage[method]=result
        for variant in variants:
            source=OUT/'raw'/variant/'train'/f'{mod}_{stem}.json'
            if not source.exists():
                if args.partial:continue
                raise FileNotFoundError(source)
            raw=read(source);items=list(masks(source));choices={}
            for policy in POLICIES:
                indexes=automatic_indexes(items,policy);choices[policy]=indexes;method=variant+'_'+policy
                dest=OUT/'metrics/per_image'/method/f'{mod}_{stem}.json'
                result=read(dest) if dest.exists() else image_metrics(gt,[items[i] for i in indexes],width,height)
                write(dest,result);perimage[method]=result
            write(OUT/'indexes'/variant/'train'/f'{mod}_{stem}.json',choices)
        for method,result in perimage.items():allrows.setdefault(method,{})[key]=result
    totals={}
    for method,rows in allrows.items():
        totals[method]={}
        for scope in ('all','calibration','validation','calibration/EO','calibration/IR','validation/EO','validation/IR','EO','IR'):
            selected=[]
            for key,row in rows.items():
                partition='calibration' if proto['groups'][key.split('/')[1]] in proto['calibration_groups'] else 'validation'
                if scope in ('all',partition,key.split('/')[0],partition+'/'+key.split('/')[0]):selected.append(row)
            if selected:totals[method][scope]=summary(selected)
    write(OUT/'metrics/all_methods.json',totals)
    selection={}
    for mod in ('EO','IR'):
        eligible={method:scopes['calibration/'+mod] for method,scopes in totals.items() if method not in comparisons and scopes.get('calibration/'+mod,{}).get('images')==6}
        if eligible:
            chosen=max(sorted(eligible),key=lambda method:(eligible[method]['f1_50'],eligible[method]['iou']))
            selection[mod]=chosen
    if len(selection)==2:
        selected_rows={key:allrows[selection[key.split('/')[0]]][key] for key in proto['train'] if key in allrows[selection[key.split('/')[0]]]}
        totals['selected_sam2']={}
        for scope in ('all','calibration','validation','calibration/EO','calibration/IR','validation/EO','validation/IR','EO','IR'):
            rows=[row for key,row in selected_rows.items() if scope in ('all',key.split('/')[0],('calibration' if proto['groups'][key.split('/')[1]] in proto['calibration_groups'] else 'validation'),('calibration' if proto['groups'][key.split('/')[1]] in proto['calibration_groups'] else 'validation')+'/'+key.split('/')[0])]
            if rows:totals['selected_sam2'][scope]=summary(rows)
        write(OUT/'selection.json',dict(selected=selection,criterion='calibration F1@0.5, then mean IoU; separate EO/IR; validation not used',calibration_groups=proto['calibration_groups'],policies=POLICIES,
                                      warning='Geometry/foreground heuristics are detector-free but not a semantic panel classifier; raw automatic SAM masks include background, groups and cells.'))
        write(OUT/'metrics/all_methods.json',totals)
    # Test receives exactly the same automatic filtering. No GT is read here.
    for variant in variants:
        for key in proto['test']:
            name=key.replace('/','_');source=OUT/'raw'/variant/'test'/f'{name}.json'
            if not source.exists():continue
            items=list(masks(source));write(OUT/'indexes'/variant/'test'/f'{name}.json',{p:automatic_indexes(items,p) for p in POLICIES})
    print(json.dumps({m:{s:r for s,r in z.items() if s in ('calibration','validation')} for m,z in totals.items() if m in ('baseline_rectangle','current','selected_sam2','default32_raw','dense64_crop1_raw')},ensure_ascii=False),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--variants',nargs='+',default=list(CONFIGS),choices=list(CONFIGS));ap.add_argument('--partial',action='store_true')
    evaluate(ap.parse_args())
