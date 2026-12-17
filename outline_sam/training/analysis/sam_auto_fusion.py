"""Independent SAM proposals can replace bad fragments or fill uncovered panels.

No image IDs, GT, labels or reason text participate in decisions. Existing
geometry is retained unless an explicit competition rule accepts a proposal.
"""
from pathlib import Path

import cv2
import numpy as np
from shapely.ops import unary_union

from sam2_auto import ROOT,OUT as SAM_OUT,read,masks
from sam2_auto_eval import automatic_indexes
from localization_shape_sam import polygon_from_mask,clip_points
from rotation_refine import grid_hint,angular_distance
from localization_shape_sam import is_frame
from tail_refine import fit_boundary,mismatch
from tiou import to_poly

OUT=ROOT/'outputs/localization_fusion_20261202'
VARIANTS={'EO':'default32','IR':'dense64_crop1'}
POLICIES={
    'conservative':dict(global_overlap=.25,global_coverage=.90,append_quality=.95,append_cover=.10,merge=False,boundary=False),
    'balanced':dict(global_overlap=.15,global_coverage=.90,append_quality=.90,append_cover=.10,merge=True,boundary=False),
    'boundary':dict(global_overlap=.15,global_coverage=.90,append_quality=.90,append_cover=.10,merge=True,boundary=True),
    'angular':dict(global_overlap=.15,global_coverage=.90,append_quality=.90,append_cover=.10,merge=True,boundary=True,reorient=True),
    'fine':dict(global_overlap=.15,global_coverage=.90,append_quality=.90,append_cover=.10,merge=True,boundary=True,reorient=True,fine=True),
}


def edge_properties(image,points,hint):
    height,width=image.shape[:2];p=to_poly(points);pp=np.asarray(p.exterior.coords)[:-1];center=np.array(p.centroid.coords[0]);size=np.sqrt(p.area)
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY).astype(np.float32);lengths=[];errors=[];evidence=[]
    for a,b in zip(pp,np.roll(pp,-1,axis=0)):
        v=b-a;length=np.linalg.norm(v)
        if length<max(6.,size*.15) or is_frame(a,b,width,height,2.):continue
        u=v/length;n=np.array([-u[1],u[0]])
        if n@(center-(a+b)/2)>0:n=-n
        errors.append(float(angular_distance(np.degrees(np.arctan2(v[1],v[0]))%90,hint['angle'])));lengths.append(length)
        ts=np.linspace(.15,.85,32);xy=a+ts[:,None]*v
        def sample(offset):
            q=xy+offset*n
            return cv2.remap(gray,q[:,0].astype(np.float32)[None],q[:,1].astype(np.float32)[None],cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
        evidence.append(float((sample(-1.5)-sample(1.5)).mean()/255.))
    return dict(angle_error=float(np.average(errors,weights=lengths)) if lengths else 45.,
                edge_evidence=float(np.average(evidence,weights=lengths)) if lengths else 0.)


def risk(image,objects):
    height,width=image.shape[:2];polys=[to_poly(o['points']) for o in objects]
    areas=[p.area for p in polys];median=float(np.median(areas)) if areas else 0.
    total=sum(areas);union=unary_union(polys);excess=total/max(union.area,1.)-1 if polys else 0.
    cover=np.zeros((height,width),np.uint8)
    for obj in objects:cv2.fillPoly(cover,[np.rint(obj['points']).astype(np.int32)],1)
    foreground=image.max(2)>8;unclaimed=(foreground&(cv2.dilate(cover,np.ones((3,3),np.uint8))==0)).astype(np.uint8)
    _,_,stats,_=cv2.connectedComponentsWithStats(unclaimed,connectivity=8)
    components=[dict(box=[int(x),int(y),int(x+w),int(y+h)],area=int(area)) for x,y,w,h,area in stats[1:]
                if area>=max(64.,median*.35) and min(w,h)>=4]
    reasons=[]
    if excess>=.08:reasons.append('overlapping_fragments')
    if components:reasons.append('uncovered_foreground')
    if not objects and foreground.sum()>=64:reasons.append('empty_detector')
    # Gentle perspective/rotation can have little overlap, so overlap alone
    # misses it. Image evidence, not a case list, routes those scenes as well.
    scene=grid_hint(image);small_indexes=[]
    if scene and scene['confidence']>=.6 and .75<=min(scene['angle'],90-scene['angle'])<=12.:
        for i,(obj,p) in enumerate(zip(objects,polys)):
            if p.area<32**2:continue
            edge=edge_properties(image,obj['points'],scene)
            if edge['angle_error']>=.7 and edge['edge_evidence']<.20:small_indexes.append(i)
    if small_indexes:reasons.append('small_angle_edges')
    return dict(eligible=bool(reasons),reasons=reasons,overlap_excess=float(excess),median_area=median,
                unclaimed_fraction=float(unclaimed.sum()/max(foreground.sum(),1)),components=components,
                count=len(objects),foreground_pixels=int(foreground.sum()),scene_grid=scene,small_angle_indexes=small_indexes)


def cache_path(split,key):
    mod,stem=key.split('/');variant=VARIANTS[mod]
    existing=SAM_OUT/'raw'/variant/split/f'{mod}_{stem}.json'
    return existing if existing.exists() else OUT/'sam_cache'/variant/split/f'{mod}_{stem}.json'


def needs_sam(features):
    return any(reason!='small_angle_edges' for reason in features['reasons'])


def fine_geometry(image,objects,features,log):
    hint=features.get('scene_grid') or grid_hint(image)
    if not hint or hint['confidence']<.6 or not .75<=min(hint['angle'],90-hint['angle'])<=12.:return objects,log
    result=[dict(o) for o in objects];polys=[to_poly(o['points']) for o in objects]
    for i,(obj,p) in enumerate(zip(objects,polys)):
        if p.area<32**2:continue
        before=edge_properties(image,obj['points'],hint)
        if before['angle_error']<.7 or before['edge_evidence']>=.20:continue
        points,detail=fit_boundary(image,obj['points'],hint)
        if not detail.get('applied'):continue
        q=to_poly(points);after=edge_properties(image,points,hint)
        if not .8<=q.area/p.area<=1.2 or p.intersection(q).area/p.union(q).area<.80:continue
        if after['angle_error']>3. or after['edge_evidence']<.18 or after['edge_evidence']-before['edge_evidence']<.08:continue
        # Reject a side that crosses into a neighbouring module. Perspective
        # is allowed; independent opposite edges need not be parallel.
        if any(q.intersection(peer).area-p.intersection(peer).area>.02*q.area for j,peer in enumerate(polys) if j!=i):continue
        result[i]=dict(obj,points=points,bbox=list(q.bounds),geometry_source='image_boundary_fit',needs_recrop=True)
        log['actions'].append(dict(action='fine_boundary',index=i,before=before,after=after,fit=detail))
    return result,log


def candidates(image,source,boundary=False):
    data=read(source);items=list(masks(source));chosen=automatic_indexes(items,'rect_quality')
    height,width=image.shape[:2];hint=grid_hint(image);result=[]
    for i in chosen:
        record,mask=items[i];a,b,c,d=record['crop_bounds']
        yy,xx=np.where(mask);seed=np.array([float(xx.mean()+a),float(yy.mean()+b)])
        points=polygon_from_mask(mask,np.array([a,b]),1.,width,height,seed,False)
        if points is None:continue
        if boundary and hint and hint['confidence']>=.5:
            proposed,fit=fit_boundary(image,points,hint)
            if fit.get('applied'):points=proposed
        p=to_poly(points)
        if p is None or not p.is_valid:continue
        result.append(dict(points=clip_points(points,width,height),quality=record['predicted_iou'],stability=record['stability_score'],
                           index=i,features=record['features'],cache=str(source.relative_to(ROOT)),variant=VARIANTS[data['image'].split('/')[0]]))
    return result


def automatic_object(candidate,action,removed):
    p=to_poly(candidate['points'])
    return dict(label='solar_panel',conf=0.,points=candidate['points'],box=list(p.bounds),bbox=list(p.bounds),
                source='independent_sam2',sam_quality=candidate['quality'],sam_stability=candidate['stability'],
                sam_variant=candidate['variant'],sam_mask_index=candidate['index'],sam_cache=candidate['cache'],
                needs_classification=True,classification_status='unclassified',fusion_action=action,replaces_indexes=removed)


def fuse(image,objects,proposals,policy='balanced',risk_features=None):
    cfg=POLICIES[policy];height,width=image.shape[:2];features=risk_features or risk(image,objects)
    old=[to_poly(o['points']) for o in objects];new=[to_poly(o['points']) for o in proposals]
    log=dict(policy=policy,risk=features,actions=[],before=len(objects))
    if not features['eligible']:
        log['after']=len(objects);return [dict(o) for o in objects],log
    if not proposals:
        log['after']=len(objects)
        return fine_geometry(image,objects,features,log) if cfg.get('fine') else ([dict(o) for o in objects],log)
    source_union=unary_union(old);proposal_union=unary_union(new)
    foreground=image.max(2)>8;mask=np.zeros((height,width),np.uint8)
    for p in proposals:cv2.fillPoly(mask,[np.rint(p['points']).astype(np.int32)],1)
    fg_coverage=float((foreground&(mask>0)).sum()/max(foreground.sum(),1))
    log['proposal_foreground_coverage']=fg_coverage
    # A severe, overlapping and inconsistently scaled detector output may need
    # replacing as a set. A coherent partition of small valid panels has near-
    # zero overlap and cannot enter this route, even if SAM merges the group.
    hint=(features.get('scene_grid') or grid_hint(image)) if features['overlap_excess']>=cfg['global_overlap'] or cfg.get('reorient') else None
    old_misalignment=float(np.average([mismatch(o['points'],hint,width,height) for o in objects],weights=[max(p.area,1.)**.5 for p in old])) if hint and objects else 0.
    new_misalignment=float(np.average([mismatch(o['points'],hint,width,height) for o in proposals],weights=[max(p.area,1.)**.5 for p in new])) if hint else 1.
    log['old_grid_misalignment']=old_misalignment;log['sam_grid_misalignment']=new_misalignment;log['scene_grid']=hint
    global_ok=(features['overlap_excess']>=cfg['global_overlap'] and len(objects)>=2*len(proposals)
               and fg_coverage>=cfg['global_coverage'] and min(p['quality'] for p in proposals)>=.85
               and sum(p.area for p in new)/max(proposal_union.area,1.)<=1.08
               and hint and hint['confidence']>=.5 and old_misalignment>=.35 and new_misalignment<=.15)
    if global_ok:
        output=[automatic_object(p,'replace_fragmented_image',list(range(len(objects)))) for p in proposals]
        log['actions']=[dict(action='replace_fragmented_image',removed=list(range(len(objects))),added=len(output))];log['after']=len(output)
        return output,log
    typical=features['median_area'];removed=set();additions=[];accepted=[];reoriented={}
    # Compete complete SAM masks against undersized pieces only when the local
    # size reference supports one module. Normal-size adjacent modules stay.
    if cfg['merge'] and typical>0:
        for i,(candidate,q) in enumerate(zip(proposals,new)):
            if candidate['quality']<.90 or not .65<=q.area/typical<=1.40:continue
            indexes=[j for j,p in enumerate(old) if j not in removed and p.intersection(q).area/p.area>=.75]
            if not 2<=len(indexes)<=4 or max(old[j].area for j in indexes)>.70*typical:continue
            cover=unary_union([old[j] for j in indexes]).intersection(q).area/q.area
            if cover<.70 or sum(old[j].area for j in indexes)/q.area>1.35:continue
            if any(q.intersection(p).area/q.area>.05 for j,p in enumerate(old) if j not in indexes and j not in removed):continue
            removed.update(indexes);accepted.append(i);additions.append(automatic_object(candidate,'merge_fragments',indexes))
            log['actions'].append(dict(action='merge_fragments',proposal=i,removed=indexes))
    # Small-angle boxes were excluded by the older >=12degree route. A unique
    # SAM match may replace geometry only if both grid alignment and measured
    # physical-edge contrast improve. A SAM partial/glare mask cannot win just
    # by having a high model quality score.
    if cfg.get('reorient') and hint and hint['confidence']>=.6:
        scores=np.array([[p.intersection(q).area/p.union(q).area for q in new] for p in old]) if old and new else np.empty((len(old),len(new)))
        for i,(candidate,q) in enumerate(zip(proposals,new)):
            if i in accepted or candidate['quality']<.95 or not len(old):continue
            j=int(scores[:,i].argmax());p=old[j]
            if j in removed or j in reoriented or int(scores[j].argmax())!=i or scores[j,i]<.65 or not .70<=q.area/p.area<=1.25:continue
            before=edge_properties(image,objects[j]['points'],hint);after=edge_properties(image,candidate['points'],hint)
            angle_ok=(before['angle_error']>=2.5 and after['angle_error']<=2.5 and before['angle_error']-after['angle_error']>=2.
                      and after['edge_evidence']>=.08 and after['edge_evidence']-before['edge_evidence']>=.025)
            fine_ok=(cfg.get('fine') and j in features.get('small_angle_indexes',[]) and scores[j,i]>=.80
                     and .80<=q.area/p.area<=1.20 and after['angle_error']<=3.
                     and after['edge_evidence']>=.18 and after['edge_evidence']-before['edge_evidence']>=.08)
            if not (angle_ok or fine_ok):continue
            reoriented[j]=dict(objects[j],points=candidate['points'],bbox=list(q.bounds),geometry_source='independent_sam2',
                                geometry_sam_quality=candidate['quality'],geometry_sam_cache=candidate['cache'],geometry_sam_mask_index=candidate['index'],needs_recrop=True)
            accepted.append(i);log['actions'].append(dict(action='reorient',proposal=i,index=j,before=before,after=after))
    retained=[to_poly(reoriented[j]['points']) if j in reoriented else p for j,p in enumerate(old) if j not in removed]
    covered=unary_union(retained+[new[i] for i in accepted])
    for i,(candidate,q) in enumerate(zip(proposals,new)):
        if i in accepted or candidate['quality']<cfg['append_quality']:continue
        if typical and not .35<=q.area/typical<=1.60:continue
        if q.intersection(covered).area/q.area>cfg['append_cover']:continue
        if any(q.intersection(p).area/p.area>.15 for p in retained):continue
        if candidate['features']['foreground_fraction']<.98 or candidate['features']['largest_component_fraction']<.85:continue
        additions.append(automatic_object(candidate,'complete_uncovered',[]));accepted.append(i);covered=covered.union(q)
        log['actions'].append(dict(action='complete_uncovered',proposal=i,removed=[]))
    output=[reoriented.get(j,dict(o)) for j,o in enumerate(objects) if j not in removed]+additions
    assert all(to_poly(o['points']) is not None and to_poly(o['points']).is_valid for o in output)
    log['after']=len(output);log['removed']=sorted(removed)
    return fine_geometry(image,output,features,log) if cfg.get('fine') else (output,log)
