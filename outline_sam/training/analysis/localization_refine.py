"""Detector-prompted localization experiments. GT is used only by evaluate().

prepare: freeze site split and a reproducible screening image list.
cv: compare expanded foreground hulls and robust straight-edge fitting.
sam: compare full-image or per-object crop SAM2.1 / HQ-SAM2 masks.
evaluate: class-agnostic IoU, Dice and object F1, preserving missed GTs.
"""
import argparse
import collections
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

import cv2
import numpy as np
from shapely.geometry import Polygon
from shapely.ops import unary_union

import failure_analysis as fa
from poly_refine import refine
from train_geometry_eval import KW, load_cleanup, match
from tiou import to_poly

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/localization_refine_20261201'
CALIBRATION={'G02','G07','G10'}


def write(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,ensure_ascii=False))


def prepare():
    groups={r['frame_id']:r['group'] for r in csv.DictReader(open(ROOT/'data/supplement/train_groups.csv'))}
    rng=random.Random(20261201)
    screen=[]
    # Same frames in both modalities; fixed random sample independent of GT errors.
    for group in sorted(set(groups.values())):
        frames=sorted(k for k,v in groups.items() if v==group)
        picked=sorted(rng.sample(frames,min(8,len(frames))))
        screen += [f'{mod}/{stem}' for stem in picked for mod in ('EO','IR')]
    data=dict(seed=20261201,calibration_groups=sorted(CALIBRATION),validation_groups=sorted(set(groups.values())-CALIBRATION),
              screen=screen,groups=groups,
              note='Site split holds out refinement parameters only: the frozen official detector was trained on all sites. No GT boxes or points are used as input prompts.')
    write(OUT/'protocol.json',data)
    gt={k:v for k,v in fa.load_gt(str(ROOT/'data/train')).items() if not k.endswith('#size')}
    raw=fa.apply(fa.load_pred_raw(str(ROOT/'outputs/analysis/detect'),str(ROOT/'data/train')),{c:.25 for c in fa.CLASSES})
    cleanup=load_cleanup(); baseline={}
    for ix,(key,objs) in enumerate(sorted(raw.items())):
        mod,stem=key.split('/')
        im=cv2.imread(str(ROOT/'data/train'/mod/'image'/f'{stem}.jpg')); gray=im.max(2)
        pp=[dict(o,points=[[round(x,1),round(y,1)] for x,y in refine(gray,o['box'],**KW[mod])]) for o in objs]
        changes,_=cleanup([to_poly(o['points']) for o in pp],[o['label'] for o in pp]) if pp else ({},[])
        baseline[key]=[o for i,o in enumerate(pp) if changes.get(i) not in ('group','fragment','double')]
        if (ix+1)%300==0: print('prepare',ix+1,flush=True)
    write(OUT/'baseline.json',baseline); write(OUT/'gt.json',gt)
    evaluate('baseline',baseline,screen)


def protocol(): return json.loads((OUT/'protocol.json').read_text())
def base(): return json.loads((OUT/'baseline.json').read_text())


def keys_for(scope):
    p=protocol()
    return sorted(base()) if scope=='all' else p['screen']


def evaluate(name,preds,keys):
    gt=json.loads((OUT/'gt.json').read_text()); protocol_=protocol()
    buckets={}; rows=[]
    for key in keys:
        objs=preds[key]
        g=[to_poly(o['points']) for o in gt[key]]
        p=[to_poly(o['points']) for o in objs]
        assert all(q is not None for q in p),(name,key)
        pairs=match(g,p)
        split='calibration' if protocol_['groups'][key.split('/')[1]] in CALIBRATION else 'validation'
        for scope in ('all',split,split+'/'+key.split('/')[0],key.split('/')[0]):
            z=buckets.setdefault(scope,dict(ng=0,np=0,iou=0.,dice=0.,tp50=0,tp75=0,tp90=0,tp95=0,tp99=0,images=0))
            z['ng']+=len(g);z['np']+=len(p);z['images']+=1
            z['iou']+=sum(r[2] for r in pairs);z['dice']+=sum(r[3] for r in pairs)
            for t in (50,75,90,95,99):z[f'tp{t}']+=sum(r[2]>=t/100 for r in pairs)
        by_gt={a:(b,iou,dice) for a,b,iou,dice in pairs}
        for gi in range(len(g)):
            pi,iou,dice=by_gt.get(gi,(-1,0.,0.))
            rows.append(dict(image=key,gt=gi,pred=pi,iou=iou,dice=dice,split=split))
    result={}
    for scope,z in buckets.items():
        result[scope]=dict(images=z['images'],n_gt=z['ng'],n_pred=z['np'],iou=z['iou']/z['ng'],dice=z['dice']/z['ng'],
                           **{f'f1_{t}':2*z[f'tp{t}']/(z['ng']+z['np']) for t in (50,75,90,95,99)},
                           **{f'fn_{t}':z['ng']-z[f'tp{t}'] for t in (50,75,90,95,99)})
    write(OUT/'metrics'/f'{name}.json',result)
    with (OUT/'metrics'/f'{name}_per_gt.csv').open('w',newline='') as fh:
        w=csv.DictWriter(fh,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(name,json.dumps({s:result[s] for s in ('calibration','validation') if s in result}),flush=True)
    return result


def contour_poly(mask,origin,off,eps=.004):
    cnts=cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0]
    if not cnts:return None
    cnt=max(cnts,key=cv2.contourArea)
    if cv2.contourArea(cnt)<8:return None
    hull=cv2.convexHull(cnt)
    pts=cv2.approxPolyDP(hull,eps*cv2.arcLength(hull,True),True).reshape(-1,2).astype(float)
    if len(pts)<3:return None
    return pts+np.array(origin)+off


def component_mask(binary,seed_xy,reference=None):
    n,l,st,_=cv2.connectedComponentsWithStats(binary.astype(np.uint8),connectivity=4)
    if n<=1:return None
    x,y=np.rint(seed_xy).astype(int); x=int(np.clip(x,0,l.shape[1]-1));y=int(np.clip(y,0,l.shape[0]-1))
    k=int(l[y,x])
    if not k:k=1+int(np.argmax(st[1:,cv2.CC_STAT_AREA]))
    return (l==k).astype(np.uint8)


def fit_edges(gray,pts,band=3.,ransac=False):
    """Fit each polygon side to nearby image edges, then intersect lines.

    A robust normal-gradient profile restricts evidence to the existing side,
    avoiding panel cell-grid edges far inside the panel. RANSAC rejects outliers.
    """
    pp=np.asarray(pts,float)
    if len(pp)!=4:
        cnt=pp.astype(np.float32).reshape(-1,1,2)
        for frac in (.008,.012,.02,.03,.04):
            q=cv2.approxPolyDP(cnt,frac*cv2.arcLength(cnt,True),True).reshape(-1,2)
            if len(q)==4:pp=q.astype(float);break
        if len(pp)!=4:return np.asarray(pts,float)
    lines=[]
    for a,b in zip(pp,np.roll(pp,-1,axis=0)):
        vec=b-a; length=np.linalg.norm(vec)
        if length<5:return pp
        u=vec/length;n=np.array([-u[1],u[0]])
        ts=np.linspace(.12,.88,max(8,min(100,int(length))))
        ds=np.arange(-band,band+.01,.25)
        samples=a[None,None,:]+ts[:,None,None]*vec+n[None,None,:]*ds[None,:,None]
        values=cv2.remap(gray,samples[:,:,0].astype(np.float32),samples[:,:,1].astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        gradient=np.abs(np.gradient(values,axis=1))
        # Favor real near-side transitions; weight decays away from the seed.
        merit=gradient*np.exp(-.5*(ds[None,:]/max(1,band*.55))**2)
        best=merit.argmax(1);strength=gradient[np.arange(len(ts)),best]
        good=strength>max(1.,float(np.percentile(strength,35)))
        xy=samples[np.arange(len(ts)),best][good]
        if len(xy)<5:
            lines.append((a,u));continue
        if ransac:
            # Deterministic local RANSAC in tangent/normal coordinates.
            uv=(xy-a)@np.stack([u,n],axis=1)
            best_in=np.ones(len(xy),bool);best_score=-1
            rng=np.random.default_rng(17)
            for _ in range(48):
                i,j=rng.choice(len(xy),2,replace=False)
                if abs(uv[j,0]-uv[i,0])<length*.15:continue
                slope=(uv[j,1]-uv[i,1])/(uv[j,0]-uv[i,0])
                if abs(slope)>.12:continue
                resid=np.abs(uv[:,1]-(uv[i,1]+slope*(uv[:,0]-uv[i,0])))
                inside=resid<.7
                score=int(inside.sum())
                if score>best_score:best_score=score;best_in=inside
            xy=xy[best_in]
        if len(xy)<3:lines.append((a,u));continue
        vx,vy,x,y=cv2.fitLine(xy.astype(np.float32),cv2.DIST_HUBER,0,.01,.01).reshape(-1)
        direction=np.array([vx,vy],float)
        if abs(np.dot(direction,u))<.98:lines.append((a,u))
        else:lines.append((np.array([x,y],float),direction))
    out=[]
    for i in range(4):
        a,u=lines[i-1];b,v=lines[i]
        mat=np.stack([u,-v],axis=1)
        if abs(np.linalg.det(mat))<.05:return pp
        out.append(a+u*np.linalg.solve(mat,b-a)[0])
    out=np.asarray(out)
    q=Polygon(out)
    old=Polygon(pp)
    if not q.is_valid or q.area<.7*old.area or q.area>1.3*old.area or np.max(np.linalg.norm(out-pp,axis=1))>band*3:
        return pp
    return out


def quad_extrapolate(points):
    """Remove short detector-clipping sides by intersecting four dominant sides."""
    p=np.asarray(points,float)
    if len(p)<4:return p
    v=np.roll(p,-1,axis=0)-p
    lengths=np.linalg.norm(v,axis=1)
    selected=sorted(np.argsort(lengths)[-4:])
    lines=[(p[i],v[i]/max(lengths[i],1e-9)) for i in selected]
    q=[]
    for i in range(4):
        a,u=lines[i-1];b,d=lines[i]
        mat=np.stack([u,-d],axis=1)
        if abs(np.linalg.det(mat))<.15:return p
        q.append(a+u*np.linalg.solve(mat,b-a)[0])
    q=np.asarray(q);poly=Polygon(q);old=Polygon(p)
    if not poly.is_valid or poly.area<.8*old.area or poly.area>1.25*old.area:return p
    if poly.intersection(old).area/old.area<.95:return p
    if np.max(np.abs(q))>1e5:return p
    return q


def cv_candidates(im,objs,method,gray=None):
    gray=im.max(2) if gray is None else gray;h,w=gray.shape
    if method.startswith(('edge','quad')):gray=gray.astype(np.float32,copy=False)
    parts=method.split('_')
    out=[]
    for obj in objs:
        p=np.asarray(obj['points'],float)
        if method.startswith('quad'):
            q=quad_extrapolate(p)
            if len(parts)>1:q=fit_edges(gray,q,float(parts[-1]),'ransac' in method)
        elif method.startswith('edge'):
            band=float(parts[-1]);q=fit_edges(gray,p,band,'ransac' in method)
        else:
            ring=int(parts[1]);off=float(parts[2]);thr=int(parts[3])
            x0,y0,x1,y1=obj['box']
            a,b=max(0,int(np.floor(x0))-ring),max(0,int(np.floor(y0))-ring)
            c,d=min(w,int(np.ceil(x1))+ring+1),min(h,int(np.ceil(y1))+ring+1)
            mask=component_mask(gray[b:d,a:c]>thr,[(x0+x1)/2-a,(y0+y1)/2-b])
            q=contour_poly(mask,(a,b),off) if mask is not None else None
            if q is None:q=p
            else:
                new,old=Polygon(q),Polygon(p)
                # Bounded area and overlap checks do not consult GT.
                if not new.is_valid or new.area<.65*old.area or new.area>1.35*old.area or new.intersection(old).area/old.area<.7:q=p
        out.append(dict(obj,points=np.round(q,3).tolist()))
    return out


def run_cv(args):
    baseline=base();keys=keys_for(args.scope)
    methods=args.methods.split(',') if args.methods else [f'hull_{r}_{o}_{t}' for r in (0,1,2,4) for o in (0,.5) for t in (8,24)] + [f'edge_{r}_{b}' for r in ('huber','ransac') for b in (1.5,3)]
    predictions={m:{} for m in methods}
    for ix,key in enumerate(keys):
        mod,stem=key.split('/');im=cv2.imread(str(ROOT/'data/train'/mod/'image'/f'{stem}.jpg'))
        gray=im.max(2)
        for method in methods:predictions[method][key]=cv_candidates(im,baseline[key],method,gray)
        if (ix+1)%20==0:print('CV',ix+1,'/',len(keys),flush=True)
    for m,p in predictions.items():
        name=m+('_all' if args.scope=='all' else '')
        write(OUT/'predictions'/f'{name}.json',p);evaluate(name,p,keys)


def sam_model(which):
    import torch
    if which=='sam3':
        sys.path.insert(0,str(ROOT/'third_party/sam3'))
        from PIL import Image
        from sam3.model_builder import build_sam3_image_model
        from sam3.model.sam3_image_processor import Sam3Processor
        checkpoint=OUT/'weights/sam3.pt'
        if not checkpoint.exists():raise FileNotFoundError(f'Official gated checkpoint needed: {checkpoint}')
        model=build_sam3_image_model(checkpoint_path=str(checkpoint),load_from_HF=False,device='cuda',enable_inst_interactivity=True)
        processor=Sam3Processor(model)
        class Adapter:
            def set_image(self,rgb):self.state=processor.set_image(Image.fromarray(rgb))
            def predict(self,**kwargs):return model.predict_inst(self.state,**kwargs)
            def set_image_batch(self,rgbs):self.state=processor.set_image_batch([Image.fromarray(im) for im in rgbs])
            def predict_batch(self,**kwargs):return model.predict_inst_batch(self.state,**kwargs)
        return Adapter()
    repo=ROOT/'third_party'/('sam-hq/sam-hq2' if which=='hq' else 'sam2')
    sys.path.insert(0,str(repo))
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    cfg='configs/sam2.1/sam2.1_hq_hiera_l.yaml' if which=='hq' else 'configs/sam2.1/sam2.1_hiera_l.yaml'
    ckpt=OUT/'weights'/('sam2.1_hq_hiera_large.pt' if which=='hq' else 'sam2.1_hiera_large.pt')
    model=build_sam2(cfg,str(ckpt),device='cuda')
    return SAM2ImagePredictor(model)


def sam_polygons(mask,obj,off,origin=(0,0),scale=1.):
    # SAM can return a disconnected array or neighboring panel; choose the
    # component containing the detector center, then hull as panels are convex.
    x0,y0,x1,y1=obj['box'];cx,cy=(x0+x1)/2,(y0+y1)/2
    seed=[(cx-origin[0])*scale,(cy-origin[1])*scale]
    region=component_mask(mask,seed)
    if region is None:return obj['points']
    pts=contour_poly(region,(0,0),off*scale,eps=.004)
    if pts is None:return obj['points']
    pts=pts/scale+np.array(origin)
    q,p=Polygon(pts),to_poly(obj['points'])
    if not q.is_valid or q.area<.45*p.area or q.area>1.7*p.area:return obj['points']
    return np.round(pts,3).tolist()


def run_sam(args):
    import torch
    torch.set_num_threads(4)
    predictor=sam_model(args.model)
    baseline=base();keys=keys_for(args.scope)
    if args.partition!='all':
        groups=protocol()['groups']
        keys=[k for k in keys if (groups[k.split('/')[1]] in CALIBRATION)==(args.partition=='calibration')]
    if args.limit:keys=keys[:args.limit]
    name=f'sam_{args.model}_{args.mode}'+('_all' if args.scope=='all' else '')
    pred_path=OUT/'predictions'/f'{name}.json'
    preds=json.loads(pred_path.read_text()) if pred_path.exists() else {}
    start=time.time()
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        for ix,key in enumerate(keys):
            if key in preds:continue
            mod,stem=key.split('/');im=cv2.imread(str(ROOT/'data/train'/mod/'image'/f'{stem}.jpg'))
            rgb=cv2.cvtColor(im,cv2.COLOR_BGR2RGB);objs=baseline[key];out=[]
            off=.5 if mod=='EO' else 0.
            if args.mode=='full':
                predictor.set_image(rgb)
                for j in range(0,len(objs),12):
                    chunk=objs[j:j+12];boxes=np.array([o['box'] for o in chunk],float)
                    masks,scores,_=predictor.predict(box=boxes,multimask_output=False)
                    if masks.ndim==3:masks=masks[:,None]
                    for obj,mask in zip(chunk,masks):
                        out.append(dict(obj,points=sam_polygons(mask[0],obj,off)))
            else:
                h,w=im.shape[:2]
                prepared=[]
                for obj in objs:
                    x0,y0,x1,y1=obj['box'];side=max(x1-x0,y1-y0)*1.6
                    a,b=max(0,int((x0+x1-side)/2)),max(0,int((y0+y1-side)/2))
                    c,d=min(w,int((x0+x1+side)/2)+1),min(h,int((y0+y1+side)/2)+1)
                    crop=rgb[b:d,a:c]
                    # Enlarge tiny modules before SAM encoding; pixel coordinates
                    # are mapped back to the original image after prediction.
                    scale=max(1.,min(4.,512/max(crop.shape[:2])))
                    if scale!=1:crop=cv2.resize(crop,None,fx=scale,fy=scale,interpolation=cv2.INTER_LINEAR)
                    box=(np.array(obj['box'])-np.array([a,b,a,b]))*scale
                    prior=None
                    if args.mode=='prior':
                        prior=np.zeros(crop.shape[:2],np.uint8)
                        pts=(np.asarray(obj['points'])-[a,b])*scale
                        cv2.fillPoly(prior,[np.round(pts*256).astype(np.int32)],255,lineType=cv2.LINE_AA,shift=8)
                        mask_size=288 if args.model=='sam3' else 256
                        prior=(cv2.resize(prior,(mask_size,mask_size),interpolation=cv2.INTER_LINEAR).astype(np.float32)/255*8-4)[None]
                    prepared.append((obj,crop,box,(a,b),scale,prior))
                batch_size=2 if args.model=='sam3' else 4
                for j in range(0,len(prepared),batch_size):
                    batch=prepared[j:j+batch_size]
                    predictor.set_image_batch([r[1] for r in batch])
                    extra=dict(mask_input_batch=[r[5] for r in batch]) if args.mode=='prior' else {}
                    masks,_,_=predictor.predict_batch(box_batch=[r[2] for r in batch],multimask_output=False,**extra)
                    for row,mask in zip(batch,masks):
                        obj,_,_,origin,scale,_=row
                        out.append(dict(obj,points=sam_polygons(mask[0],obj,off,origin,scale)))
            preds[key]=out
            if (ix+1)%5==0:
                write(pred_path,preds)
                print(name,ix+1,'/',len(keys),'seconds',round(time.time()-start,1),flush=True)
    write(pred_path,preds);evaluate(name,preds,keys)


def run_fusion(args):
    original=base();other=json.loads(args.predictions.read_text());keys=sorted(other)
    prefix=args.predictions.stem
    methods=args.methods.split(',') if args.methods else [f'union{cap}' for cap in (3,6,12)] + [f'buffer{r}' for r in (.25,.5,1.)]
    for method in methods:
        preds={}
        for key in keys:
            out=[]
            assert len(original[key])==len(other[key])
            peers=[to_poly(o['points']) for o in original[key]]
            for index,(obj,alt) in enumerate(zip(original[key],other[key])):
                p,q=to_poly(obj['points']),to_poly(alt['points'])
                if method.startswith('union'):
                    candidate=p.union(q).convex_hull
                    free=method.startswith('unionfree')
                    cap=int(method[9:] if free else method[5:])/100
                    if candidate.area>(1+cap)*p.area or q.intersection(p).area<.6*q.area:candidate=p
                    if free and candidate.area>p.area+1e-6:
                        added=candidate.difference(p)
                        neighbors=[g for j,g in enumerate(peers) if j!=index and added.intersects(g)]
                        if neighbors and added.intersection(unary_union(neighbors)).area>.1*added.area:candidate=p
                else:
                    candidate=q.buffer(float(method[6:]),join_style='mitre')
                out.append(dict(obj,points=np.round(np.asarray(candidate.exterior.coords)[:-1],3).tolist()))
            preds[key]=out
        name=prefix+'_'+method
        write(OUT/'predictions'/f'{name}.json',preds);evaluate(name,preds,keys)


def run_components(args):
    original=base();keys=keys_for(args.scope)
    methods=[f'cc_{thr}_{offset}_{cap}' for thr in (8,24) for offset in (0.,.5) for cap in (.06,.18)]
    variants={m:{} for m in methods}
    for ix,key in enumerate(keys):
        mod,stem=key.split('/');im=cv2.imread(str(ROOT/'data/train'/mod/'image'/f'{stem}.jpg'));gray=im.max(2)
        objs=original[key];pp=[to_poly(o['points']) for o in objs]
        cache={}
        for thr in (8,24):
            n,lab,stats,_=cv2.connectedComponentsWithStats((gray>thr).astype(np.uint8),connectivity=4)
            cc=[]
            for i in range(1,n):
                x,y,w,h,area=stats[i]
                if area<20 or w<3 or h<3:continue
                pts=contour_poly((lab[y:y+h,x:x+w]==i).astype(np.uint8),(x,y),0.,eps=.002)
                if pts is not None:cc.append(pts)
            cache[thr]=cc
        for method in methods:
            _,thr,off,cap=method.split('_');thr=int(thr);off=float(off);cap=float(cap)
            cc=[Polygon(q+off) for q in cache[thr]]
            replacement={}
            used=set()
            for gi,ci,iou,_ in match(pp,cc):
                old,new=pp[gi],cc[ci]
                ratio=new.area/old.area
                # A full connected component is trusted only if it is a single
                # panel-sized convex region with almost the same existing area.
                if iou>=.8 and 1-cap<=ratio<=1+cap:
                    replacement[gi]=np.round(np.asarray(new.exterior.coords)[:-1],3).tolist();used.add(ci)
            variants[method][key]=[dict(o,points=replacement.get(i,o['points'])) for i,o in enumerate(objs)]
        if (ix+1)%30==0:print('components',ix+1,'/',len(keys),flush=True)
    for name,pred in variants.items():
        if args.scope=='all':name+='_all'
        write(OUT/'predictions'/f'{name}.json',pred);evaluate(name,pred,keys)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('command',choices=['prepare','cv','sam','fusion','components','evaluate'])
    ap.add_argument('--scope',choices=['screen','all'],default='screen')
    ap.add_argument('--methods',default='')
    ap.add_argument('--model',choices=['sam2','hq','sam3'],default='sam2')
    ap.add_argument('--mode',choices=['full','crop','prior'],default='full')
    ap.add_argument('--limit',type=int,default=0)
    ap.add_argument('--partition',choices=['all','calibration','validation'],default='all')
    ap.add_argument('--predictions',type=Path)
    args=ap.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    if args.command=='prepare':prepare()
    elif args.command=='cv':run_cv(args)
    elif args.command=='sam':run_sam(args)
    elif args.command=='fusion':run_fusion(args)
    elif args.command=='components':run_components(args)
    else:
        p=json.loads(args.predictions.read_text());evaluate(args.predictions.stem,p,sorted(p))


if __name__=='__main__':main()
