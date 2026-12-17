"""Image-grid-supported SAM2 replacement of oversized axis-aligned polygons.

Unlike conservative union refinement, this branch can remove the extra corner
regions of an upright detector box around a tilted panel. No GT or image IDs
enter eligibility, prompting, mask selection or geometry acceptance.
"""
import cv2
import numpy as np
from shapely.geometry import Polygon

from localization_shape_sam import polygon_from_mask,is_frame,line_intersection,clip_points
from shape_refine import search_side
from tiou import to_poly


def angular_distance(a,b):
    return abs((np.asarray(a)-b+45.)%90.-45.)


def grid_hint(image,points=None):
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    if points is not None:
        p=to_poly(points);a,b,c,d=p.bounds
        a,b=max(0,int(a)),max(0,int(b));c,d=min(image.shape[1],int(c)+1),min(image.shape[0],int(d)+1)
        gray=gray[b:d,a:c];origin=np.array([a,b]);mask=np.zeros(gray.shape,np.uint8)
        cv2.fillPoly(mask,[np.rint(np.asarray(points)-origin).astype(np.int32)],1)
        mask=cv2.erode(mask,np.ones((5,5),np.uint8))
    else:mask=None
    scale=min(1.,512/max(gray.shape))
    if scale<1:
        gray=cv2.resize(gray,None,fx=scale,fy=scale)
        if mask is not None:mask=cv2.resize(mask,(gray.shape[1],gray.shape[0]),interpolation=cv2.INTER_NEAREST)
    if min(gray.shape)<5:return None
    lines=cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(gray)[0]
    if lines is None:return None
    lines=lines.reshape(-1,4);vectors=lines[:,2:]-lines[:,:2];length=np.linalg.norm(vectors,axis=1)
    good=length>=max(6.,max(gray.shape)*.025)
    if mask is not None:
        center=(lines[:,:2]+lines[:,2:])/2;xx,yy=np.rint(center).astype(int).T
        good&=mask[np.clip(yy,0,mask.shape[0]-1),np.clip(xx,0,mask.shape[1]-1)]>0
    if good.sum()<4:return None
    angles=np.degrees(np.arctan2(vectors[good,1],vectors[good,0]))%90;weights=length[good]
    centers=np.arange(0,90,2.5);scores=np.array([weights[angular_distance(angles,angle)<8].sum() for angle in centers]);peak=centers[int(scores.argmax())]
    use=angular_distance(angles,peak)<8
    z=np.sum(weights[use]*np.exp(angles[use]*4j*np.pi/180));angle=float(np.angle(z)*180/(4*np.pi)%90)
    return dict(angle=angle,confidence=float(weights[use].sum()/weights.sum()),lines=int(good.sum()))


def eligible(image,obj,global_hint=None):
    p=to_poly(obj['points']);width,height=p.bounds[2]-p.bounds[0],p.bounds[3]-p.bounds[1]
    if p.area<48**2 or p.area/(width*height)<.94:return None
    if global_hint is not None and (global_hint['confidence']<.5 or min(global_hint['angle'],90-global_hint['angle'])<12):return None
    hint=grid_hint(image,obj['points'])
    if hint is None or hint['confidence']<.5 or min(hint['angle'],90-hint['angle'])<12:return None
    return dict(hint,box_fill=float(p.area/(width*height)),size=float(np.sqrt(p.area)))


def fit_mask_frame(image,points,hint,fit_side=None):
    """Fit supported mask sides to white panel frames, keeping camera-cut sides.

    Bevels with no grid-aligned support are omitted. The retained number of
    physical/camera sides is variable; no four-corner target is requested.
    """
    height,width=image.shape[:2];p=to_poly(points);size=np.sqrt(p.area);pp=np.asarray(p.exterior.coords)[:-1].copy()
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY).astype(np.float32)
    supports=[]
    for a,b in zip(pp,np.roll(pp,-1,axis=0)):
        vector=b-a;length=np.linalg.norm(vector)
        if length<1:continue
        camera=is_frame(a,b,width,height,max(3.,min(8.,size*.04)))
        angle=np.degrees(np.arctan2(vector[1],vector[0]))%90
        if camera is None and (length<size*.15 or angular_distance(angle,hint['angle'])>10):continue
        supports.append(dict(a=a,b=b,camera=camera))
    if len(supports)<3:return points,dict(applied=False,reason='insufficient_sides')
    # Merge adjacent collinear runs, including runs wrapping around the contour.
    for _ in range(len(supports)):
        changed=False
        for i in range(len(supports)):
            if len(supports)<=3:break
            j=(i+1)%len(supports);a,b=supports[i],supports[j]
            u=a['b']-a['a'];v=b['b']-b['a'];cosine=u@v/(np.linalg.norm(u)*np.linalg.norm(v))
            if cosine>np.cos(np.deg2rad(10)) and a['camera']==b['camera']:
                supports[i]=dict(a=a['a'],b=b['b'],camera=a['camera']);supports.pop(j);changed=True;break
        if not changed:break
    lines=[];details=[]
    for edge in supports:
        a,b=edge['a'],edge['b']
        if edge['camera'] is not None:
            axis,bound=edge['camera'];a=a.copy();b=b.copy();a[axis]=bound;b[axis]=bound
            u=b-a;u/=max(np.linalg.norm(u),1e-6);detail=dict(camera=True)
        else:a,u,detail=(fit_side or search_side)(gray,a,b,size,maximum_band=16.)
        lines.append((a,u));details.append(detail)
    corners=[line_intersection(*lines[i-1],*lines[i]) for i in range(len(lines))]
    if any(c is None for c in corners):return points,dict(applied=False,reason='parallel',sides=details)
    q=Polygon(corners)
    if not q.is_valid or not .8<q.area/p.area<1.5:return points,dict(applied=False,reason='invalid',sides=details)
    if q.hausdorff_distance(p)>max(12.,size*.2):return points,dict(applied=False,reason='excess_change',sides=details)
    result=clip_points(np.round(np.asarray(q.exterior.coords)[:-1],3).tolist(),width,height)
    return result,dict(applied=True,sides=details)


def auto_points(image,obj,peers):
    p=to_poly(obj['points']);height,width=image.shape[:2];a,b,c,d=p.bounds
    a,b=max(0,int(a)),max(0,int(b));c,d=min(width,int(c)+1),min(height,int(d)+1)
    patch=image[b:d,a:c];gray=patch.max(2)
    region=np.zeros(gray.shape,np.uint8);cv2.fillPoly(region,[np.rint(np.asarray(obj['points'])-[a,b]).astype(np.int32)],1)
    region&=((gray>20)&(patch.min(2)<235)).astype(np.uint8)
    center=np.array(p.centroid.coords[0]);negative=[]
    for peer in peers:
        q=to_poly(peer['points']);point=np.array(q.centroid.coords[0])
        if np.linalg.norm(point-center)<2:continue
        negative.append(point)
        core=np.asarray(q.exterior.coords)[:-1];core=(core-point)*.35+point
        cv2.fillPoly(region,[np.rint(core-[a,b]).astype(np.int32)],0)
    distance=cv2.distanceTransform(region,cv2.DIST_L2,5)
    yy,xx=np.indices(region.shape);prior=np.exp(-((xx+a-center[0])**2+(yy+b-center[1])**2)/(2*(np.sqrt(p.area)*.4)**2))
    merit=distance*prior
    if merit.max()>0:
        y,x=np.unravel_index(merit.argmax(),merit.shape);positive=np.array([x+a,y+b],float)
    else:positive=center
    return positive,negative


def prepare_crop(image,obj,peers,context):
    height,width=image.shape[:2];x0,y0,x1,y1=obj.get('box',to_poly(obj['points']).bounds)
    side=max(x1-x0,y1-y0)*context
    a,b=max(0,int((x0+x1-side)/2)),max(0,int((y0+y1-side)/2));c,d=min(width,int((x0+x1+side)/2)+1),min(height,int((y0+y1+side)/2)+1)
    crop=cv2.cvtColor(image[b:d,a:c],cv2.COLOR_BGR2RGB);scale=max(1.,min(4.,512/max(crop.shape[:2])))
    crop=cv2.resize(crop,None,fx=scale,fy=scale,interpolation=cv2.INTER_LINEAR)
    positive,negative=auto_points(image,obj,peers)
    negative=[point for point in negative if a<point[0]<c and b<point[1]<d]
    coords=np.array([positive]+negative);labels=np.array([1]+[0]*len(negative),np.int32)
    return dict(crop=crop,origin=np.array([a,b]),scale=scale,box=(np.array([x0,y0,x1,y1])-[a,b,a,b])*scale,
                coords=(coords-[a,b])*scale,labels=labels,seed=positive)


def candidate_quality(points,obj,peers,hint,image_shape,confidence,bbox_floor=.6):
    p,q=to_poly(obj['points']),to_poly(points)
    if q is None:return None
    ratio=q.area/p.area;overlap=p.intersection(q).area/q.area
    bbox=p.envelope.intersection(q.envelope).area/p.envelope.union(q.envelope).area
    if not .2<ratio<.95 or overlap<.65 or bbox<bbox_floor or confidence<.3:return None
    height,width=image_shape[:2];pp=np.asarray(q.exterior.coords)[:-1];lengths=[];errors=[]
    for a,b in zip(pp,np.roll(pp,-1,axis=0)):
        length=np.linalg.norm(b-a)
        if length<np.sqrt(q.area)*.18 or is_frame(a,b,width,height,max(3.,min(8.,np.sqrt(q.area)*.04))):continue
        angle=np.degrees(np.arctan2(*(b-a)[::-1]))%90
        lengths.append(length);errors.append(float(angular_distance(angle,hint['angle'])))
    if not lengths:return None
    alignment=float(np.average(np.array(errors)<10,weights=lengths));error=float(np.average(np.minimum(errors,30),weights=lengths))
    if alignment<.65:return None
    center=np.array(p.centroid.coords[0])
    for peer in peers:
        r=to_poly(peer['points'])
        if np.linalg.norm(np.array(r.centroid.coords[0])-center)<2:continue
        if q.contains(r.centroid):return None
    merit=float(confidence)-.08*(1-bbox)-.1*error/45-.02*abs(np.log(ratio))
    return dict(merit=merit,area_ratio=float(ratio),bbox_iou=float(bbox),alignment=alignment,angle_error=error,model_score=float(confidence))


def infer_candidates(predictor,image,objects,indexes,hints,contexts=(1.6,2.2)):
    """Return candidate records; model scores/image geometry select masks, not GT."""
    records={i:[] for i in indexes};height,width=image.shape[:2]
    for context in contexts:
        for start in range(0,len(indexes),4):
            batch=indexes[start:start+4];prepared=[prepare_crop(image,objects[i],objects,context) for i in batch]
            predictor.set_image_batch([p['crop'] for p in prepared])
            for mode in ('box','auto'):
                extra=dict(point_coords_batch=[p['coords'] for p in prepared],point_labels_batch=[p['labels'] for p in prepared]) if mode=='auto' else {}
                masks,scores,_=predictor.predict_batch(box_batch=[p['box'] for p in prepared],multimask_output=True,**extra)
                for i,setup,mm,ss in zip(batch,prepared,masks,scores):
                    mm=np.asarray(mm,bool).reshape(-1,*setup['crop'].shape[:2]);ss=np.asarray(ss).reshape(-1)
                    for j,(mask,score) in enumerate(zip(mm,ss)):
                        raw=polygon_from_mask(mask,setup['origin'],setup['scale'],width,height,setup['seed'],False)
                        if raw is None:continue
                        quality=candidate_quality(raw,objects[i],objects,hints[i],image.shape,float(score))
                        if quality is None:continue
                        straight=polygon_from_mask(mask,setup['origin'],setup['scale'],width,height,setup['seed'],True)
                        records[i].append(dict(context=context,prompt=mode,mask=j,points=raw,straight=straight or raw,quality=quality))
    return records


def recover_rotated(image,objects,predictor=None,method='frame'):
    """Recover tilted panels from oversized upright boxes, using no labels/GT.

    A predictor can be reused across images. Objects and all source fields are
    retained; only accepted polygon points are replaced.
    """
    if method not in ('points','straight','frame'):
        raise ValueError(f'Unknown rotation recovery method: {method}')
    scene=grid_hint(image)
    hints={i:h for i,obj in enumerate(objects) if (h:=eligible(image,obj,scene)) is not None} if scene is not None else {}
    result=[dict(obj) for obj in objects]
    if not hints:return result
    import torch
    if predictor is None:
        from localization_refine import sam_model
        predictor=sam_model('sam2')
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        records=infer_candidates(predictor,image,objects,list(hints),hints)
    for i,choices in records.items():
        if not choices:continue
        best=max(choices,key=lambda r:r['quality']['merit'])
        points=fit_mask_frame(image,best['points'],hints[i])[0] if method=='frame' else best[method]
        result[i]['points']=points
        if result[i].get('shape_type')=='rectangle':result[i]['shape_type']='polygon'
    return result
