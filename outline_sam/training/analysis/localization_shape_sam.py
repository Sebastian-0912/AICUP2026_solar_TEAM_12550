"""Mask-first refinement for image-clipped panels, without a fixed vertex count.

All prompts, component selection and polygon conversion use predictions/image
pixels only. Existing annotations are read exclusively by the evaluation step.
"""
import argparse
import collections
import json
from pathlib import Path
import time

import cv2
import numpy as np
from shapely.geometry import Polygon, Point, box as rectangle

import localization_refine as lr
from tiou import to_poly

ROOT = Path(__file__).resolve().parents[1]
PREVIOUS = ROOT/'outputs/localization_refine_20261201'
ROUND2 = ROOT/'outputs/localization_round2_20261201'
OUT = ROOT/'outputs/localization_shape_20261201'


def read(path):
    return json.loads(path.read_text())


def clipped(obj, width, height):
    x0, y0, x1, y1 = obj['box']
    return min(x0, y0, width-x1, height-y1) <= 2


def clip_points(points,width,height):
    """Intersect the visible polygon with the photo, retaining new corners."""
    p=to_poly(points)
    if p.bounds[0]>=0 and p.bounds[1]>=0 and p.bounds[2]<=width and p.bounds[3]<=height:
        return points
    q=p.intersection(rectangle(0,0,width,height))
    if q.geom_type!='Polygon' or q.area<1:
        raise ValueError('Predicted panel has no valid visible polygon in the photo')
    return np.round(np.asarray(q.exterior.coords)[:-1],3).tolist()


def is_frame(a, b, width, height, tolerance):
    for axis, bound in ((0, 0.), (0, float(width)), (1, 0.), (1, float(height))):
        if max(abs(a[axis]-bound), abs(b[axis]-bound)) <= tolerance:
            return axis, bound
    return None


def line_intersection(a, u, b, v):
    mat = np.stack((u, -v), axis=1)
    if abs(np.linalg.det(mat)) < 1e-6:
        return None
    return a+u*np.linalg.solve(mat, b-a)[0]


def polygon_from_mask(mask, origin, scale, width, height, seed, straight=False):
    """Convex mask outline; optionally intersect supported straight segments.

    Short SAM corner bevels may be removed, but image-frame edges are protected.
    There is no requested/maximum number of sides and no detector-box clipping.
    """
    binary = mask.astype(np.uint8)
    num, labels, stats, centers = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if num <= 1:
        return None
    seed_local = (np.asarray(seed)-origin)*scale
    x, y = np.rint(seed_local).astype(int)
    k = labels[np.clip(y, 0, binary.shape[0]-1), np.clip(x, 0, binary.shape[1]-1)]
    if not k:
        distances = np.linalg.norm(centers[1:]-seed_local, axis=1)
        k = 1+int(np.argmin(distances))
    region = (labels == k).astype(np.uint8)
    contours = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    if not contours:
        return None
    hull = cv2.convexHull(max(contours, key=cv2.contourArea))
    size = np.sqrt(cv2.contourArea(hull))/scale
    if size < 3:
        return None
    pts = cv2.approxPolyDP(hull, max(.5, size*.008)*scale, True).reshape(-1, 2)/scale+origin+.5/scale
    # A foreground pixel adjoining the actual photo edge spans that boundary.
    # Crop edges in the photo interior never become clipping constraints.
    tolerance = max(1., 1.5/scale)
    for axis, bound in ((0, 0.), (0, float(width)), (1, 0.), (1, float(height))):
        distances = abs(pts[:, axis]-bound)
        snap_band = max(tolerance, size*.04) if distances.min() <= tolerance else tolerance
        pts[distances <= snap_band, axis] = bound
    original = Polygon(pts)
    if not original.is_valid:
        return None
    if straight:
        # Merge successive nearly collinear hull segments before removing corner
        # bevels. Photo-frame constraints cannot merge into physical panel sides.
        for _ in range(len(pts)):
            changed = False
            if len(pts) <= 3:
                break
            for i in range(len(pts)):
                a,b,c = pts[i-1],pts[i],pts[(i+1)%len(pts)]
                u,v = b-a,c-b
                if np.linalg.norm(u)<1e-6 or np.linalg.norm(v)<1e-6:
                    pts=np.delete(pts,i,axis=0);changed=True;break
                cosine = u@v/(np.linalg.norm(u)*np.linalg.norm(v))
                first,second = is_frame(a,b,width,height,tolerance),is_frame(b,c,width,height,tolerance)
                if cosine > np.cos(np.deg2rad(15)) and first == second:
                    pts=np.delete(pts,i,axis=0);changed=True;break
            if not changed:
                break
        # Remove only short non-frame bevels, intersecting their adjacent sides.
        # Each edit must stay near the segmentation hull and preserve its area.
        for _ in range(len(pts)):
            if len(pts) <= 3:
                break
            vectors = np.roll(pts, -1, axis=0)-pts
            lengths = np.linalg.norm(vectors, axis=1)
            changed = False
            for i in np.argsort(lengths):
                j = (i+1) % len(pts)
                if lengths[i] > size*.23:
                    break
                if is_frame(pts[i], pts[j], width, height, tolerance):
                    continue
                before, after = (i-1) % len(pts), (i+2) % len(pts)
                hit = line_intersection(pts[before], pts[i]-pts[before], pts[j], pts[after]-pts[j])
                if hit is None or min(np.linalg.norm(hit-pts[i]), np.linalg.norm(hit-pts[j])) > size*.10:
                    continue
                new_pts = np.array([hit if index == i else p for index, p in enumerate(pts) if index != j])
                poly = Polygon(new_pts)
                if not poly.is_valid or not .98 < poly.area/original.area < 1.12:
                    continue
                if poly.hausdorff_distance(original) > size*.10:
                    continue
                pts = new_pts
                changed = True
                break
            if not changed:
                break
    poly = Polygon(pts).intersection(rectangle(0, 0, width, height))
    if poly.geom_type != 'Polygon' or poly.area < 8:
        return None
    return np.round(np.asarray(poly.exterior.coords)[:-1], 3).tolist()


def prompts(obj, peers, origin, scale, crop_bounds):
    poly = to_poly(obj['points']);center = np.array(poly.centroid.coords[0])
    coords = [center];labels = [1]
    # Safe interior points follow the major axis, never annotated corners.
    vertices = np.asarray(poly.exterior.coords)[:-1]-center
    _, vectors = np.linalg.eigh(vertices.T@vertices)
    direction = vectors[:, -1]
    extent = np.ptp(vertices@direction)
    inner = poly.buffer(-max(1., np.sqrt(poly.area)*.12))
    for offset in (-.2, .2):
        candidate = center+direction*extent*offset
        if not inner.is_empty and inner.contains(Point(candidate)):
            coords.append(candidate);labels.append(1)
    crop = rectangle(*crop_bounds)
    for peer in peers:
        q = to_poly(peer['points'])
        if q is poly or not q.intersects(crop):
            continue
        candidate = np.asarray(q.centroid.coords[0])
        if np.linalg.norm(candidate-center) < 2 or poly.buffer(2).contains(Point(candidate)):
            continue
        if crop.contains(Point(candidate)):
            coords.append(candidate);labels.append(0)
    return (np.asarray(coords)-origin)*scale, np.asarray(labels, np.int32)


def select_mask(masks, scores, obj, origin, scale):
    old = to_poly(obj['points']);seed = np.array(old.centroid.coords[0])
    reference = np.zeros(masks.shape[-2:], np.uint8)
    pp = np.rint((np.asarray(obj['points'])-origin)*scale).astype(np.int32)
    cv2.fillPoly(reference, [pp], 1)
    best = None
    for index, (mask, confidence) in enumerate(zip(masks, scores)):
        area = mask.sum();overlap = (mask & (reference > 0)).sum()
        ratio = area/max(reference.sum(), 1)
        if not .40 < ratio < 1.65 or overlap/max(area, 1) < .65:
            continue
        x, y = np.rint((seed-origin)*scale).astype(int)
        if not mask[np.clip(y, 0, mask.shape[0]-1), np.clip(x, 0, mask.shape[1]-1)]:
            continue
        # Primary score is the foundation model's own mask-quality prediction.
        merit = float(confidence)-.03*abs(np.log(ratio))
        if best is None or merit > best[0]:
            best = (merit, index)
    return None if best is None else best[1]


def component_polygons(image, objects):
    """Recover complete isolated pixel masks, retaining every supported side.

    This image-only control also supplies exact native-pixel boundaries when
    source images already separate instances by black background.
    """
    gray=image.max(2);height,width=gray.shape
    # Eight-connected foreground matches the cached mask-control protocol.
    _,labels,stats,_=cv2.connectedComponentsWithStats((gray>8).astype(np.uint8),connectivity=8)
    result=[]
    for obj in objects:
        old=to_poly(obj['points']);cx,cy=np.rint(old.centroid.coords[0]).astype(int)
        index=labels[np.clip(cy,0,height-1),np.clip(cx,0,width-1)]
        if not index or not .55*old.area<stats[index,cv2.CC_STAT_AREA]<1.5*old.area:
            result.append((None,None));continue
        x,y,w,h=stats[index,:4];mask=(labels[y:y+h,x:x+w]==index).astype(np.uint8)
        contours=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0]
        if not contours:
            result.append((None,None));continue
        contour=max(contours,key=cv2.contourArea).reshape(-1,2)+[x,y]
        hull=cv2.convexHull(contour.astype(np.float32));perimeter=cv2.arcLength(hull,True)
        seed=cv2.approxPolyDP(hull,.004*perimeter,True).reshape(-1,2).astype(float)
        raw=seed.tolist();fitted=None
        if len(seed)>=3:
            starts=seed;vectors=np.roll(seed,-1,axis=0)-seed;lengths=np.linalg.norm(vectors,axis=1)
            tangents=vectors/np.maximum(lengths[:,None],1e-6)
            rel=contour[:,None,:]-starts[None,:,:]
            along=(rel*tangents[None,:,:]).sum(2)
            cross=np.abs(rel[:,:,0]*tangents[None,:,1]-rel[:,:,1]*tangents[None,:,0])
            assignment=np.argmin(cross+np.maximum(-along,0)+np.maximum(along-lengths[None,:],0),axis=1)
            lines=[]
            for side,(a,u,length) in enumerate(zip(starts,tangents,lengths)):
                good=(assignment==side)&(along[:,side]>.12*length)&(along[:,side]<.88*length)&(cross[:,side]<3.)
                support=contour[good]
                if len(support)<max(4,int(length*.25)):
                    lines=[];break
                vx,vy,xx,yy=cv2.fitLine(support.astype(np.float32),cv2.DIST_HUBER,0,.001,.001).reshape(-1)
                direction=np.array([vx,vy],float)
                if abs(direction@u)<.97:
                    lines=[];break
                lines.append((np.array([xx,yy],float),direction))
            if lines:
                corners=[line_intersection(*lines[i-1],*lines[i]) for i in range(len(lines))]
                if all(c is not None for c in corners):
                    poly=Polygon(corners)
                    if poly.is_valid and .95<poly.area/Polygon(seed).area<1.05:
                        poly=poly.intersection(rectangle(0,0,width,height))
                        if poly.geom_type=='Polygon':fitted=np.round(np.asarray(poly.exterior.coords)[:-1],3).tolist()
        result.append((raw,fitted))
    return result


def run(args):
    import torch
    torch.set_num_threads(4)
    model = lr.sam_model(args.model)
    baseline = read(ROUND2/'predictions/gate_selected_all.json')
    protocol = read(PREVIOUS/'protocol.json')
    sizes = read(OUT/'image_sizes.json')
    if args.scope == 'case':
        keys = ['EO/train_0760']
    else:
        keys = protocol['screen'] if args.scope == 'screen' else sorted(baseline)
        if args.partition != 'all':
            keys = [k for k in keys if (protocol['groups'][k.split('/')[1]] in lr.CALIBRATION) == (args.partition == 'calibration')]
        keys = [k for k in keys if any(clipped(o, *sizes[k]) for o in baseline[k])]
    name = f'{args.model}_{args.context:g}_{args.scope}_{args.partition}'
    cache_path = OUT/'masks'/name
    meta_path = cache_path/'metadata.json'
    metadata = read(meta_path) if meta_path.exists() else {}
    started = time.time();done = 0
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        for ix, key in enumerate(keys):
            width, height = sizes[key]
            indexes = [i for i, o in enumerate(baseline[key]) if clipped(o, width, height)]
            if args.scope == 'case':
                indexes = [18]
            if all(f'{key}/{i}/{mode}' in metadata for i in indexes for mode in ('box', 'points')):
                continue
            mod, stem = key.split('/')
            rgb = cv2.cvtColor(cv2.imread(str(ROOT/'data/train'/mod/'image'/f'{stem}.jpg')), cv2.COLOR_BGR2RGB)
            prepared = []
            for index in indexes:
                obj = baseline[key][index];x0,y0,x1,y1 = obj['box']
                side = max(x1-x0,y1-y0)*args.context
                a,b = max(0,int((x0+x1-side)/2)), max(0,int((y0+y1-side)/2))
                c,d = min(width,int((x0+x1+side)/2)+1), min(height,int((y0+y1+side)/2)+1)
                crop = rgb[b:d,a:c];scale = max(1., min(4., 512/max(crop.shape[:2])))
                crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
                origin = np.array([a,b]);box = (np.asarray(obj['box'])-[a,b,a,b])*scale
                coords,labels = prompts(obj,baseline[key],origin,scale,(a,b,c,d))
                prepared.append((index,obj,crop,origin,scale,box,coords,labels))
            batch_size = 2 if args.model == 'sam3' else 4
            for batch_start in range(0,len(prepared),batch_size):
                batch = prepared[batch_start:batch_start+batch_size]
                model.set_image_batch([row[2] for row in batch])
                for mode in ('box','points'):
                    extra = dict(point_coords_batch=[r[6] for r in batch], point_labels_batch=[r[7] for r in batch]) if mode == 'points' else {}
                    masks,scores,_ = model.predict_batch(box_batch=[r[5] for r in batch],multimask_output=True,**extra)
                    for row, mm, ss in zip(batch,masks,scores):
                        index,obj,crop,origin,scale,_,_,_ = row
                        mm = np.asarray(mm, bool).reshape(-1,*crop.shape[:2]);ss = np.asarray(ss).reshape(-1)
                        selected = select_mask(mm,ss,obj,origin,scale)
                        record = dict(origin=origin.tolist(),scale=scale,scores=ss.tolist(),selected=selected)
                        if selected is not None:
                            filename = f'{mod}_{stem}_{index}_{mode}.png'
                            cache_path.mkdir(parents=True,exist_ok=True)
                            cv2.imwrite(str(cache_path/filename),mm[selected].astype(np.uint8)*255)
                            record['file'] = filename
                        metadata[f'{key}/{index}/{mode}'] = record
            done += len(indexes)
            if (ix+1)%5 == 0 or args.scope == 'case':
                lr.write(meta_path,metadata)
                print(name,ix+1,'/',len(keys),'objects',done,'seconds',round(time.time()-started,1),flush=True)
    lr.write(meta_path,metadata)
    convert(name)


def convert(name):
    baseline = read(ROUND2/'predictions/gate_selected_all.json');sizes = read(OUT/'image_sizes.json')
    cache = OUT/'masks'/name;metadata = read(cache/'metadata.json')
    variants = {f'{mode}_{kind}': {} for mode in ('box','points') for kind in ('mask','straight','ridge')}
    images = {}
    for object_key, record in metadata.items():
        mod,stem,number,mode = object_key.split('/');key = f'{mod}/{stem}';index = int(number)
        for kind in ('mask','straight','ridge'):
            variant = variants[f'{mode}_{kind}']
            if key not in variant:
                variant[key] = [dict(o) for o in baseline[key]]
            if record['selected'] is None:
                continue
            mask = cv2.imread(str(cache/record['file']),0)>0
            obj = baseline[key][index];width,height = sizes[key]
            points = polygon_from_mask(mask,np.asarray(record['origin']),record['scale'],width,height,to_poly(obj['points']).centroid.coords[0],kind!='mask')
            if points is not None and kind == 'ridge' and mod == 'EO':
                from shape_refine import refine_shape
                if key not in images:
                    images[key] = cv2.imread(str(ROOT/'data/train'/mod/'image'/f'{stem}.jpg'))
                points,_ = refine_shape(images[key],dict(obj,points=points))
            if points is not None:
                variant[key][index] = dict(obj,points=points)
    lr.OUT = OUT
    for file in ('protocol.json','gt.json'):
        if not (OUT/file).exists():
            lr.write(OUT/file,read(PREVIOUS/file))
    for variant,predictions in variants.items():
        tag = name+'_'+variant
        lr.write(OUT/'predictions'/f'{tag}.json',predictions)
        lr.evaluate(tag,predictions,sorted(predictions))


def controls(scope):
    """Image-only comparisons and automatic frame-line support features."""
    from shape_refine import refine_shape
    base=read(ROUND2/'predictions/gate_selected_all.json');sizes=read(OUT/'image_sizes.json')
    protocol=read(PREVIOUS/'protocol.json')
    keys=protocol['screen'] if scope=='screen' else sorted(base)
    keys=[k for k in keys if any(clipped(o,*sizes[k]) for o in base[k])]
    names=['component_variable','component_variable_fit','ridge_control']
    predictions={m:{} for m in names};features={};started=time.time()
    for ix,key in enumerate(keys):
        mod,stem=key.split('/');image=cv2.imread(str(ROOT/'data/train'/mod/'image'/f'{stem}.jpg'))
        indexes=[i for i,o in enumerate(base[key]) if clipped(o,*sizes[key])]
        fits=component_polygons(image,[base[key][i] for i in indexes]);peers=[to_poly(o['points']) for o in base[key]]
        for m in names:predictions[m][key]=[dict(o) for o in base[key]]
        for i,(raw,fitted) in zip(indexes,fits):
            obj=base[key][i];old=peers[i];feature=dict(size=float(np.sqrt(old.area)),vertices=len(obj['points']))
            for name,points in zip(names[:2],(raw,fitted)):
                if points is None:continue
                poly=to_poly(points)
                if poly is not None and poly.intersection(old).area/poly.union(old).area>.7 and all(j==i or poly.intersection(q).area<.08*min(poly.area,q.area) for j,q in enumerate(peers)):
                    predictions[name][key][i]=dict(obj,points=points)
            if mod=='EO':
                points,info=refine_shape(image,obj)
                feature['ridge']=info
                if info['applied']:predictions['ridge_control'][key][i]=dict(obj,points=points)
            features[f'{key}/{i}']=feature
        if (ix+1)%50==0:print('controls',ix+1,'/',len(keys),'seconds',round(time.time()-started,1),flush=True)
    lr.OUT=OUT;lr.write(OUT/f'features_{scope}.json',features)
    lr.evaluate('shape_current_'+scope,{k:base[k] for k in keys},keys)
    for name,pred in predictions.items():
        tag=name+'_'+scope;lr.write(OUT/'predictions'/f'{tag}.json',pred);lr.evaluate(tag,pred,keys)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model',choices=['sam2','sam3'],default='sam2')
    ap.add_argument('--scope',choices=['case','screen','all'],default='case')
    ap.add_argument('--partition',choices=['all','calibration','validation'],default='all')
    ap.add_argument('--context',type=float,default=1.6)
    ap.add_argument('--convert')
    ap.add_argument('--controls',choices=['screen','all'])
    args = ap.parse_args()
    if args.controls:controls(args.controls)
    elif args.convert:convert(args.convert)
    else:run(args)
