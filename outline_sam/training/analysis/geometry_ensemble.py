"""GT-free candidate geometry and observable quality features for selection."""
import cv2
import numpy as np
from shapely.geometry import box as frame_box

from sam_auto_fusion import edge_properties
from tail_refine import fit_boundary
from tiou import to_poly

KINDS=('fine_boundary','sam2','sam3','sam3_boundary','sam3_buffer05','sam3_buffer10','sam3_blend')
FEATURES=['ir','log_area','aspect','scene_angle','scene_confidence','old_angle','new_angle','angle_gain',
          'old_edge','new_edge','edge_gain','area_ratio','overlap','center_shift','old_vertices','new_vertices',
          'old_fill','new_fill','quality','removed_fraction','added_fraction','removed_bright','removed_gray',
          'added_gray','old_gray','old_gray_std','old_bright_fraction','frame_distance','peer_overlap_gain']+list(KINDS)


def clipped_polygon(p,width,height):
    q=p.intersection(frame_box(0,0,width,height))
    if q.geom_type!='Polygon' or not q.is_valid or q.area<16:return None
    return np.round(np.asarray(q.exterior.coords)[:-1],3).tolist()


def feature(image,gray,obj,candidate,kind,quality,hint,peers):
    p,q=to_poly(obj['points']),to_poly(candidate);size=np.sqrt(p.area);h,w=image.shape[:2]
    old=edge_properties(image,obj['points'],hint);new=edge_properties(image,candidate,hint)
    a,b,c,d=p.union(q).bounds;a,b=max(0,int(a)-1),max(0,int(b)-1);c,d=min(w,int(c)+2),min(h,int(d)+2)
    pm=np.zeros((d-b,c-a),np.uint8);qm=pm.copy()
    for poly,mask in [(p,pm),(q,qm)]:cv2.fillPoly(mask,[np.rint(np.asarray(poly.exterior.coords)-[a,b]).astype(np.int32)],1)
    region=gray[b:d,a:c];removed=(pm>0)&(qm==0);added=(qm>0)&(pm==0);pixels=region[pm>0]
    removed_values=region[removed];added_values=region[added]
    x0,y0,x1,y1=p.bounds
    overlap_gain=sum(max(0.,q.intersection(peer).area-p.intersection(peer).area) for peer in peers)/q.area
    values=[float(obj.get('_modality')=='IR'),np.log1p(p.area),max(x1-x0,y1-y0)/max(min(x1-x0,y1-y0),1.),
            min(hint['angle'],90-hint['angle']),hint['confidence'],old['angle_error'],new['angle_error'],old['angle_error']-new['angle_error'],
            old['edge_evidence'],new['edge_evidence'],new['edge_evidence']-old['edge_evidence'],q.area/p.area,p.intersection(q).area/p.union(q).area,
            p.centroid.distance(q.centroid)/size,len(obj['points']),len(candidate),p.area/p.envelope.area,q.area/q.envelope.area,quality,
            removed.sum()/max(pm.sum(),1),added.sum()/max(pm.sum(),1),float((removed_values>=235).mean()) if len(removed_values) else 0.,
            float(removed_values.mean()/255) if len(removed_values) else 0.,float(added_values.mean()/255) if len(added_values) else 0.,
            float(pixels.mean()/255),float(pixels.std()/255),float((pixels>=235).mean()),max(0.,min(x0,y0,w-x1,h-y1))/size,overlap_gain]
    return list(map(float,values))+[float(kind==name) for name in KINDS]


def alternatives(image,objects,records,independent,fine_objects,hint,modality):
    h,w=image.shape[:2];gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY);polys=[to_poly(o['points']) for o in objects]
    rows=[]
    for i,(obj,p) in enumerate(zip(objects,polys)):
        if p.area<64:continue
        candidates=[]
        if fine_objects and len(fine_objects)==len(objects) and fine_objects[i]['points']!=obj['points']:
            candidates.append(('fine_boundary',fine_objects[i]['points'],0.))
        eligible=[]
        for r in records:
            if r['index']!=i:continue
            q=to_poly(r['points'])
            if q is None:continue
            overlap=p.intersection(q).area/p.union(q).area
            if .70<=q.area/p.area<=1.30 and overlap>=.70:
                candidates.append(('sam3',r['points'],r['quality']));eligible.append(r)
        if eligible:
            best=max(eligible,key=lambda r:r['quality']);q=to_poly(best['points'])
            if hint['confidence']>=.5:
                points,fit=fit_boundary(image,best['points'],hint)
                if fit.get('applied'):candidates.append(('sam3_boundary',points,best['quality']))
            for amount,kind in [(.5,'sam3_buffer05'),(1.,'sam3_buffer10')]:
                points=clipped_polygon(q.buffer(amount,join_style=2),w,h)
                if points:candidates.append((kind,points,best['quality']))
            # A halfway raster-distance blend retains supported frame area
            # where direct SAM contracts. It uses only two predicted masks.
            a,b,c,d=p.union(q).bounds;a,b=max(0,int(a)-2),max(0,int(b)-2);c,d=min(w,int(c)+3),min(h,int(d)+3)
            pp=np.zeros((d-b,c-a),np.uint8);qq=pp.copy()
            for poly,mask in [(p,pp),(q,qq)]:cv2.fillPoly(mask,[np.rint(np.asarray(poly.exterior.coords)-[a,b]).astype(np.int32)],1)
            def signed(mask):return cv2.distanceTransform(mask,cv2.DIST_L2,5)-cv2.distanceTransform(1-mask,cv2.DIST_L2,5)
            blended=((signed(pp)+signed(qq))>=0).astype(np.uint8);contours=cv2.findContours(blended,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
            if contours:
                hull=cv2.convexHull(max(contours,key=cv2.contourArea));simple=cv2.approxPolyDP(hull,max(.5,cv2.arcLength(hull,True)*.003),True)
                candidates.append(('sam3_blend',(simple[:,0,:]+[a,b]+.5).tolist(),best['quality']))
        overlaps=[(p.intersection(to_poly(r['points'])).area/p.union(to_poly(r['points'])).area,r) for r in independent]
        if overlaps:
            overlap,r=max(overlaps,key=lambda item:item[0])
            if overlap>=.7:candidates.append(('sam2',r['points'],r['quality']))
        seen=set()
        for kind,points,quality in candidates:
            q=to_poly(points)
            if q is None or not q.is_valid or not .70<=q.area/p.area<=1.30 or p.intersection(q).area/p.union(q).area<.70:continue
            signature=tuple(map(tuple,np.round(points,3)))
            if signature in seen:continue
            seen.add(signature)
            f=feature(image,gray,dict(obj,_modality=modality),points,kind,quality,hint,[peer for j,peer in enumerate(polys) if j!=i and peer.intersects(q.envelope)])
            rows.append(dict(index=i,kind=kind,points=points,features=f,quality=quality))
    return rows
