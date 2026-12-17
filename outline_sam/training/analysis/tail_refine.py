"""Recover image-supported clipped, dark and narrow panels, without GT."""
import cv2
import numpy as np

from rotation_refine import angular_distance,grid_hint,candidate_quality,fit_mask_frame,prepare_crop
from localization_shape_sam import is_frame,clip_points,polygon_from_mask
from tiou import to_poly


def mismatch(points,hint,width,height):
    p=to_poly(points);pp=np.asarray(p.exterior.coords)[:-1];lengths=[];bad=[]
    for a,b in zip(pp,np.roll(pp,-1,axis=0)):
        length=np.linalg.norm(b-a)
        if length<max(6.,np.sqrt(p.area)*.15) or is_frame(a,b,width,height,3.):continue
        angle=np.degrees(np.arctan2(*(b-a)[::-1]))%90
        lengths.append(length);bad.append(angular_distance(angle,hint['angle'])>12)
    return float(np.average(bad,weights=lengths)) if lengths else 0.


def suspect(image,obj,modality,scene):
    height,width=image.shape[:2];p=to_poly(obj['points']);x0,y0,x1,y1=obj.get('box',p.bounds)
    bw,bh=x1-x0,y1-y0
    if min(bw,bh)<=0:return None
    camera=min(x0,y0,width-x1,height-y1)<=2
    if scene is not None and scene['confidence']>=.5 and min(scene['angle'],90-scene['angle'])>=12 and p.area>=32**2:
        hint=grid_hint(image,obj['points'])
        if hint and hint['confidence']>=.5 and min(hint['angle'],90-hint['angle'])>=12:
            disagreement=mismatch(obj['points'],hint,width,height)
            if disagreement>=.35:return dict(mode='tilted',hint=hint,disagreement=disagreement,bbox_floor=.35 if camera else .6)
    if modality!='IR' or obj.get('conf',0)<.25:return None
    if camera and 4<=min(bw,bh)<=8 and max(bw,bh)>=4*min(bw,bh):
        return dict(mode='thin')
    if camera and min(bw,bh)>=16 and p.area/(bw*bh)<.6 and scene is not None and min(scene['angle'],90-scene['angle'])<=5:
        patch=image[max(0,int(y0)):min(height,int(y1)+1),max(0,int(x0)):min(width,int(x1)+1)].max(2)
        median=float(np.median(patch));upper=float(np.percentile(patch,99))
        if 2<median<=8 and upper<=32:return dict(mode='dark',median=median,upper=upper)
    return None


def quality(image,obj,peers,route,points,confidence):
    p,q=to_poly(obj['points']),to_poly(points)
    if q is None:return None
    if route['mode']=='tilted':
        result=candidate_quality(points,obj,peers,route['hint'],image.shape,confidence,bbox_floor=route['bbox_floor'])
        if result is None or confidence<.5:return None
        return result
    x0,y0,x1,y1=obj.get('box',p.bounds);reference=to_poly([[x0,y0],[x1,y1]])
    ratio=q.area/reference.area;overlap=q.intersection(reference).area/q.area
    if overlap<.85 or confidence<.9:return None
    if route['mode']=='dark':
        if not .7<ratio<1.15 or q.intersection(p).area/p.area<.85:return None
    else:
        if not .4<q.area/p.area<.95:return None
        if q.envelope.intersection(p.envelope).area/q.envelope.union(p.envelope).area<.7:return None
    for peer in peers:
        r=to_poly(peer['points'])
        if np.linalg.norm(np.array(r.centroid.coords[0])-np.array(p.centroid.coords[0]))<2:continue
        if q.contains(r.centroid):return None
    return dict(merit=float(confidence)-.03*abs(np.log(ratio)),model_score=float(confidence),area_ratio=float(ratio))


def boundary_side(gray,a,b,size,center,maximum_band=16.):
    vector=b-a;length=np.linalg.norm(vector);u=vector/length;n=np.array([-u[1],u[0]])
    if n@(center-(a+b)/2)>0:n=-n
    band=min(float(maximum_band),12.,size*.2);ts=np.linspace(.12,.88,48)
    def score(d0,d1):
        offsets=d0[:,None]*(1-ts)+d1[:,None]*ts
        xy=a+ts[None,:,None]*length*u+offsets[:,:,None]*n
        def sample(d):
            q=xy+d*n
            return cv2.remap(gray,q[:,:,0].astype(np.float32),q[:,:,1].astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
        evidence=(sample(-1.25)-sample(1.25)).mean(1)/255
        return evidence-.02*(abs(d0)+abs(d1))/(2*band),evidence
    grid=np.arange(-band,band+.1,1.5);d0,d1=np.meshgrid(grid,grid);d0,d1=d0.ravel(),d1.ravel();coarse,_=score(d0,d1);best=coarse.argmax()
    fine=np.arange(-1.5,1.51,.25);x,y=np.meshgrid(fine+d0[best],fine+d1[best]);x,y=x.ravel(),y.ravel();scores,evidence=score(x,y);i=scores.argmax();_,original=score(np.array([0.]),np.array([0.]))
    if evidence[i]<.12 or evidence[i]-original[0]<.025:return a,u,dict(changed=False,evidence=float(evidence[i]))
    ends=np.array([a+n*x[i],b+n*y[i]]);direction=ends[1]-ends[0];direction/=np.linalg.norm(direction)
    if abs(direction@u)<.95:return a,u,dict(changed=False,reason='angle')
    return ends[0],direction,dict(changed=True,evidence=float(evidence[i]),offsets=[float(x[i]),float(y[i])])


def fit_boundary(image,points,hint):
    center=np.array(to_poly(points).centroid.coords[0])
    def fit(gray,a,b,size,maximum_band=16.):return boundary_side(gray,a,b,size,center,maximum_band)
    return fit_mask_frame(image,points,hint,fit_side=fit)


def propose_from_records(image,obj,peers,route,records,method='frame'):
    accepted=[]
    for record in records:
        confidence=record.get('score',record.get('quality',{}).get('model_score',0.))
        score=quality(image,obj,peers,route,record['points'],confidence)
        if score is not None:accepted.append(dict(record,selection_quality=score))
    if not accepted:return obj['points'],dict(applied=False,reason='no_accepted_mask')
    best=max(accepted,key=lambda r:r['selection_quality']['merit'])
    if method=='dark_box' and route['mode']=='dark':
        x0,y0,x1,y1=obj['box'];points=[[x0,y0],[x1,y0],[x1,y1],[x0,y1]];fit=dict(original_detector_box=True)
    elif method=='boundary' and route['mode']=='tilted':points,fit=fit_boundary(image,best['points'],route['hint'])
    elif method=='frame' and route['mode']=='tilted':points,fit=fit_mask_frame(image,best['points'],route['hint'])
    else:
        points=(best.get('straight') or best['points']) if method=='straight' else best['points']
        fit=None
    return clip_points(points,image.shape[1],image.shape[0]),dict(applied=True,mode=route['mode'],context=best['context'],prompt=best['prompt'],mask=best['mask'],quality=best['selection_quality'],frame_fit=fit)


def infer_records(predictor,image,objects,indexes):
    records={i:[] for i in indexes};height,width=image.shape[:2]
    for context in (1.6,2.2):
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
                        straight=polygon_from_mask(mask,setup['origin'],setup['scale'],width,height,setup['seed'],True)
                        records[i].append(dict(context=context,prompt=mode,mask=j,score=float(score),points=raw,straight=straight))
    return records


def rescue(image,objects,modality,methods,predictor=None):
    scene=grid_hint(image);routes={i:r for i,obj in enumerate(objects) if (r:=suspect(image,obj,modality,scene)) is not None and methods.get(r['mode'],'off')!='off'}
    result=[dict(obj) for obj in objects]
    if not routes:return result
    import torch
    if predictor is None:
        from localization_refine import sam_model
        predictor=sam_model('sam2')
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        records=infer_records(predictor,image,objects,list(routes))
    for i,route in routes.items():
        points,detail=propose_from_records(image,objects[i],objects,route,records[i],methods[route['mode']])
        if detail['applied']:result[i]['points']=points
    return result
