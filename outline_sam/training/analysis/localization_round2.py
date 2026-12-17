"""Round 2: fit complete digital contours, not detector-clipped hulls.

No annotation is read while generating candidates. Calibration and evaluation
reuse the frozen site split from the first refinement experiment.
"""
import argparse
import csv
import json
from pathlib import Path
import time

import cv2
import numpy as np
from shapely.geometry import Polygon

import localization_refine as lr
from tiou import to_poly

ROOT=lr.ROOT
PREVIOUS=lr.OUT
OUT=ROOT/'outputs/localization_round2_20261201'
SELECTED='sam_sam2_full_all_unionfree3'


def read(path):return json.loads(path.read_text())


def setup():
    OUT.mkdir(parents=True,exist_ok=True)
    for name in ('protocol.json','gt.json'):
        target=OUT/name
        if not target.exists():target.write_bytes((PREVIOUS/name).read_bytes())
    lr.OUT=OUT


def baseline():return read(PREVIOUS/'predictions'/f'{SELECTED}.json')


def quad_fit(contour):
    """Four-line fit to long, central contour runs; retain perspective."""
    hull=cv2.convexHull(contour.astype(np.float32).reshape(-1,1,2))
    length=cv2.arcLength(hull,True)
    seed=None
    for epsilon in (.004,.006,.01,.015,.02,.03,.04,.06,.08):
        points=cv2.approxPolyDP(hull,epsilon*length,True).reshape(-1,2)
        if len(points)==4:seed=points.astype(float);break
        if len(points)<4:break
    if seed is None:return None
    points=contour.reshape(-1,2).astype(float)
    # Assignment to nearest polygon side prevents a corner belonging to both.
    starts=seed;vectors=np.roll(seed,-1,axis=0)-seed
    lengths=np.linalg.norm(vectors,axis=1)
    if min(lengths)<5:return None
    tangents=vectors/lengths[:,None]
    rel=points[:,None,:]-starts[None,:,:]
    along=(rel*tangents[None,:,:]).sum(2)
    cross=np.abs(rel[:,:,0]*tangents[None,:,1]-rel[:,:,1]*tangents[None,:,0])
    assignment=np.argmin(cross+np.maximum(-along,0)+np.maximum(along-lengths[None,:],0),axis=1)
    lines=[]
    center=seed.mean(0)
    for side,(a,u,length) in enumerate(zip(starts,tangents,lengths)):
        good=(assignment==side)&(along[:,side]>.12*length)&(along[:,side]<.88*length)&(cross[:,side]<3.)
        support=points[good]
        if len(support)<max(4,int(length*.25)):return None
        vx,vy,x,y=cv2.fitLine(support.astype(np.float32),cv2.DIST_HUBER,0,.001,.001).reshape(-1)
        v=np.array([vx,vy],float);origin=np.array([x,y],float)
        if abs(v@u)<.97:return None
        normal=np.array([-v[1],v[0]])
        if (origin-center)@normal<0:normal=-normal
        lines.append((origin,v,normal))
    return lines


def intersect(lines,xy_offset=0.,outward=0.):
    result=[]
    for i in range(4):
        a,u,n=lines[i-1];b,v,m=lines[i]
        a=a+outward*n;b=b+outward*m
        mat=np.stack([u,-v],axis=1)
        if abs(np.linalg.det(mat))<.15:return None
        result.append(a+u*np.linalg.solve(mat,b-a)[0]+xy_offset)
    q=np.array(result)
    poly=Polygon(q)
    return q if poly.is_valid and poly.area>20 else None


def watershed(im,objects,threshold=8):
    gray=im.max(2)
    markers=np.zeros(gray.shape,np.int32)
    markers[gray<=threshold]=1
    for i,obj in enumerate(objects):
        p=np.array(obj['points'],float);center=np.array(to_poly(p).centroid.coords[0])
        core=(p-center)*.3+center
        mask=np.zeros(gray.shape,np.uint8)
        cv2.fillPoly(mask,[np.rint(core).astype(np.int32)],1)
        markers[(mask!=0)&(gray>threshold)]=i+2
    return cv2.watershed(im,markers)


def candidates(im,objects,source):
    """Return fitted side lines from full components or seeded watershed."""
    gray=im.max(2)
    if source=='component':
        _,labels,stats,_=cv2.connectedComponentsWithStats((gray>8).astype(np.uint8),connectivity=4)
    else:labels=watershed(im,objects)
    contours={};fitted=[]
    for i,obj in enumerate(objects):
        old=to_poly(obj['points'])
        if source=='component':
            x,y=np.rint(old.centroid.coords[0]).astype(int)
            x=np.clip(x,0,im.shape[1]-1);y=np.clip(y,0,im.shape[0]-1)
            index=int(labels[y,x])
            if index<=0 or not .65*old.area<stats[index,cv2.CC_STAT_AREA]<1.4*old.area:
                fitted.append(None);continue
            x,y,w,h=stats[index,:4]
        else:
            index=i+2;x,y,x1,y1=old.bounds
            pad=max(8,int(max(x1-x,y1-y)*.15))
            x,y=max(0,int(x)-pad),max(0,int(y)-pad)
            w,h=min(im.shape[1],int(x1)+pad+1)-x,min(im.shape[0],int(y1)+pad+1)-y
        if index not in contours:
            mask=(labels[y:y+h,x:x+w]==index).astype(np.uint8)
            cnts=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0]
            contour=max(cnts,key=cv2.contourArea).reshape(-1,2)+[x,y] if cnts else None
            contours[index]=quad_fit(contour) if contour is not None else None
        fitted.append(contours[index])
    return fitted


def guarded(points,obj,peers,index):
    if points is None:return obj['points']
    p=to_poly(obj['points']);q=Polygon(points)
    intersection=q.intersection(p).area
    iou=intersection/(q.area+p.area-intersection)
    if iou<.85 or not .8*p.area<q.area<1.2*p.area:return obj['points']
    # Very large overlaps with another original panel indicate a bad component.
    for j,g in enumerate(peers):
        if j!=index and q.intersects(g) and q.intersection(g).area>.08*min(q.area,g.area):return obj['points']
    return np.round(points,3).tolist()


def run_contour(args):
    setup();b=baseline();keys=sorted(b) if args.scope=='all' else read(OUT/'protocol.json')['screen']
    methods=args.methods.split(',') if args.methods else [f'{s}_{xy}_{out}' for s in ('component','watershed') for xy in (0.,.5) for out in (0.,.25,.5)]
    preds={m:{} for m in methods};start=time.time()
    for n,key in enumerate(keys):
        mod,stem=key.split('/');im=cv2.imread(str(ROOT/'data/train'/mod/'image'/f'{stem}.jpg'))
        peers=[to_poly(o['points']) for o in b[key]]
        fits={source:candidates(im,b[key],source) for source in set(m.split('_')[0] for m in methods)}
        for method in methods:
            source,xy,out=method.split('_')
            preds[method][key]=[dict(obj,points=guarded(intersect(lines,float(xy),float(out)) if lines is not None else None,obj,peers,i)) for i,(obj,lines) in enumerate(zip(b[key],fits[source]))]
        if (n+1)%10==0:print('contour',n+1,'/',len(keys),'seconds',round(time.time()-start,1),flush=True)
    lr.evaluate('previous_best'+('_all' if args.scope=='all' else ''),{k:b[k] for k in keys},keys)
    for method,p in preds.items():
        name=method+('_all' if args.scope=='all' else '')
        lr.write(OUT/'predictions'/f'{name}.json',p);lr.evaluate(name,p,keys)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('command',choices=['contour'])
    ap.add_argument('--scope',choices=['screen','all'],default='screen')
    ap.add_argument('--methods',default='')
    args=ap.parse_args();cv2.setNumThreads(4)
    run_contour(args)


if __name__=='__main__':main()
