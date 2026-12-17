"""Image-supported frame-line correction for large, frame-clipped EO panels.

The local edge CNN cannot search far enough when a detector rectangle misses
a tilted side by tens of pixels. This optional branch searches complete white
frame ridges. It keeps a variable number of sides and clips to the image plane.
No labels, GT points, frame IDs or manual corner selections enter inference.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import Polygon,box

from tiou import to_poly


def ridge_scores(gray,a,u,n,length,d0,d1,radius):
    t=np.linspace(.12,.88,48)
    offsets=d0[:,None]*(1-t)+d1[:,None]*t
    xy=a+t[None,:,None]*length*u+offsets[:,:,None]*n
    def sample(delta):
        q=xy+delta*n
        return cv2.remap(gray,q[:,:,0].astype(np.float32),q[:,:,1].astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
    central=(sample(-radius*.18)+sample(0)+sample(radius*.18))/3
    surround=(sample(-radius)+sample(radius))/2
    return (central-surround).mean(1)/255


def search_side(gray,a,b,size,maximum_band=64.):
    vector=b-a;length=np.linalg.norm(vector);u=vector/length;n=np.array([-u[1],u[0]])
    band=min(float(maximum_band),size*.25);radius=max(4.,min(18.,size*.08))
    grid=np.arange(-band,band+.01,2.)
    d0,d1=np.meshgrid(grid,grid);d0=d0.ravel();d1=d1.ravel()
    def score(x,y):
        evidence=ridge_scores(gray,a,u,n,length,x,y,radius)
        return evidence-.035*(abs(x)+abs(y))/(2*band)
    scores=score(d0,d1);best=int(scores.argmax())
    fine=np.arange(-2.,2.01,.25)
    x,y=np.meshgrid(fine+d0[best],fine+d1[best]);x=x.ravel();y=y.ravel();fine_scores=score(x,y);i=int(fine_scores.argmax())
    evidence=float(ridge_scores(gray,a,u,n,length,x[i:i+1],y[i:i+1],radius)[0])
    original=float(ridge_scores(gray,a,u,n,length,np.array([0.]),np.array([0.]),radius)[0])
    if evidence<.14 or evidence-original<.025:return a,u,dict(changed=False,evidence=evidence,original=original)
    ends=np.array([a+n*x[i],b+n*y[i]]);direction=ends[1]-ends[0];direction/=np.linalg.norm(direction)
    if abs(direction@u)<.9:return a,u,dict(changed=False,evidence=evidence,original=original)
    return ends[0],direction,dict(changed=True,evidence=evidence,original=original,offsets=[float(x[i]),float(y[i])])


def refine_shape(image,obj):
    """Return unchanged input when this image-specific branch lacks support."""
    p=to_poly(obj['points']);height,width=image.shape[:2];size=np.sqrt(p.area)
    if p.geom_type!='Polygon' or size<64:return obj['points'],dict(applied=False,reason='size_or_geometry')
    points=np.asarray(p.exterior.coords)[:-1]
    if len(points)<3:return obj['points'],dict(applied=False,reason='empty')
    # A side at the image frame is a clipping constraint, not a physical panel
    # edge. Its location must not drift inside the image with the edge network.
    edges=[];frame_count=0;gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY).astype(np.float32)
    for a,b in zip(points,np.roll(points,-1,axis=0)):
        frame=None
        for axis,border in ((0,0.),(0,float(width)),(1,0.),(1,float(height))):
            if max(abs(a[axis]-border),abs(b[axis]-border))<max(2.,size*.025):
                aa=a.copy();bb=b.copy();aa[axis]=border;bb[axis]=border
                # The visible image must actually continue to the frame here.
                samples=np.linspace(aa,bb,32);xx=np.clip(np.rint(samples[:,0]).astype(int),0,width-1);yy=np.clip(np.rint(samples[:,1]).astype(int),0,height-1)
                # Some source images contain a 1--2 px black rim at the photo
                # boundary. Inspect a narrow inward strip, not its last pixel.
                inward = 1 if border == 0 else -1
                strip=[]
                for distance in (0,1,2,3):
                    xxx=xx.copy();yyy=yy.copy()
                    if axis==0:xxx=np.clip(xxx+inward*distance,0,width-1)
                    else:yyy=np.clip(yyy+inward*distance,0,height-1)
                    strip.append(gray[yyy,xxx])
                if (np.max(strip,axis=0)>16).mean()>.7:frame=(aa,bb);break
        edges.append((a,b,frame));frame_count+=frame is not None
    if not frame_count:return obj['points'],dict(applied=False,reason='not_frame_clipped')
    # Use this branch where visible panels touch and background contours do not
    # separate instances. Clean black-separated instances retain their outline.
    x0,y0,x1,y1=p.bounds;pad=int(size*.15)
    x0,y0=max(0,int(x0)-pad),max(0,int(y0)-pad);x1,y1=min(width,int(x1)+pad+1),min(height,int(y1)+pad+1)
    if (gray[y0:y1,x0:x1]<=8).mean()>.12:return obj['points'],dict(applied=False,reason='background_separated')
    lines=[];details=[]
    for a,b,frame in edges:
        length=np.linalg.norm(b-a)
        if frame is not None:
            aa,bb=frame;u=bb-aa;u/=max(np.linalg.norm(u),1e-6);lines.append((aa,u));details.append(dict(frame=True))
        elif length<max(12.,size*.15):
            lines.append((a,(b-a)/max(length,1e-6)));details.append(dict(short=True))
        else:
            a,u,detail=search_side(gray,a,b,size);lines.append((a,u));details.append(detail)
    result=[]
    for i in range(len(lines)):
        a,u=lines[i-1];b,v=lines[i];matrix=np.stack([u,-v],axis=1)
        if abs(np.linalg.det(matrix))<.03:return obj['points'],dict(applied=False,reason='parallel',sides=details)
        result.append(a+u*np.linalg.solve(matrix,b-a)[0])
    q=Polygon(result)
    if not q.is_valid or not .7<q.area/p.area<1.25:return obj['points'],dict(applied=False,reason='invalid_shape',sides=details)
    q=q.intersection(box(0,0,width,height))
    if q.geom_type!='Polygon' or q.is_empty:return obj['points'],dict(applied=False,reason='invalid_clip')
    inter=q.intersection(p).area
    if inter/(q.area+p.area-inter)<.65:return obj['points'],dict(applied=False,reason='excess_change',sides=details)
    return np.round(np.asarray(q.exterior.coords)[:-1],3).tolist(),dict(applied=True,sides=details)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--image',type=Path,required=True);ap.add_argument('--boxes',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
    image=cv2.imread(str(args.image))
    if image is None:raise FileNotFoundError(args.image)
    objects=json.loads(args.boxes.read_text());out=[]
    for obj in objects:
        points,_=refine_shape(image,obj);out.append(dict(obj,points=points))
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(out,ensure_ascii=False))
