"""Separate polygon-GT evaluation of saved automatic fusion predictions."""
import argparse
import collections
import json

import numpy as np

from sam2_auto import ROOT,read,write,protocol,sha
from sam_auto_fusion import OUT,POLICIES
from localization_fusion import previous
from train_geometry_eval import match
from tiou import to_poly

THRESHOLDS=(.5,.9,.95,.99)


def metrics(gt,objects):
    pairs=match([to_poly(o['points']) for o in gt],[to_poly(o['points']) for o in objects])
    scores={i:v for i,_,v,_ in pairs}
    return dict(ng=len(gt),np=len(objects),iou=sum(v[2] for v in pairs),dice=sum(v[3] for v in pairs),
                tp={str(t):sum(v[2]>=t for v in pairs) for t in THRESHOLDS},
                per_gt=[scores.get(i,0.) for i in range(len(gt))])


def summary(rows):
    ng=sum(r['ng'] for r in rows);n=sum(r['np'] for r in rows)
    result=dict(images=len(rows),n_gt=ng,n_pred=n,iou=sum(r['iou'] for r in rows)/max(ng,1),dice=sum(r['dice'] for r in rows)/max(ng,1))
    for t in THRESHOLDS:
        tp=sum(r['tp'][str(t)] for r in rows);s=str(round(100*t))
        result.update({f'tp_{s}':tp,f'fp_{s}':n-tp,f'fn_{s}':ng-tp,f'f1_{s}':2*tp/max(ng+n,1)})
    return result


def transform_gt(objects,matrix):
    matrix=np.asarray(matrix)
    return [dict(o,points=(np.c_[np.asarray(o['points']),np.ones(len(o['points']))]@matrix.T).tolist()) for o in objects]


def main(args):
    proto=protocol();gtall=read(ROOT/'outputs/localization_refine_20261201/gt.json');current=previous('train');allrows={};totals={}
    for scope in ('clean','missing','fragmented','train'):
        rows={}
        paths=sorted((OUT/'applied'/scope).glob('*.json'))
        for path in paths:
            row=read(path);key=row['image'];gt=gtall[key]
            if scope=='fragmented':
                stress=read(OUT/'stress'/path.name);gt=transform_gt(gt,stress['matrix']);old=stress['fragmented']
            elif scope=='missing':
                dropped=set(row['extra']['dropped_indexes']);old=[o for i,o in enumerate(current[key]) if i not in dropped]
            else:old=current[key]
            values={'previous':metrics(gt,old)}
            values.update({p:metrics(gt,v['objects']) for p,v in row['results'].items()})
            if all(p in values for p in POLICIES):rows[key]=values
        allrows[scope]=rows;totals[scope]={}
        for partition in ('all','calibration','validation'):
            chosen=[v for key,v in rows.items() if partition=='all' or
                    (key in proto['train'] and partition==('calibration' if proto['groups'][key.split('/')[1]] in proto['calibration_groups'] else 'validation'))]
            totals[scope][partition]={method:summary([v[method] for v in chosen]) for method in ('previous',*POLICIES)} if chosen else {}
    write(OUT/'metrics/diagnostic.json',totals);write(OUT/'metrics/per_image.json',allrows)
    if args.freeze:
        assert len(allrows['clean'])==48 and len(allrows['missing'])==48 and len(allrows['fragmented'])==24
        base=totals['clean']['calibration']['previous'];eligible=[]
        for policy in POLICIES:
            clean=totals['clean']['calibration'][policy]
            if clean['f1_50']+1e-12>=base['f1_50'] and clean['iou']+1e-12>=base['iou']:
                stress=[totals[s]['calibration'][policy] for s in ('missing','fragmented')]
                eligible.append((sum(r['f1_50'] for r in stress),sum(r['iou'] for r in stress),list(POLICIES).index(policy),policy))
        assert eligible,'No policy meets clean calibration non-regression'
        selected=max(eligible)[-1]
        selection=dict(selected=selected,policy=POLICIES[selected],source_sha256=sha(ROOT/'analysis/sam_auto_fusion.py'),
                       criterion='Clean calibration F1@.5 and IoU must not regress; maximize summed missing/fragmented calibration F1@.5, then IoU. Equal scores prefer later policy with small-angle checks.',
                       calibration_groups=proto['calibration_groups'],validation_used_for_selection=False,
                       warning='Train-fit diagnostic; test screenshots informed algorithm design. No independent test accuracy claim.')
        frozen=OUT/'selection_frozen.json'
        if frozen.exists():assert read(frozen)==selection,'Frozen selection must not be silently changed'
        else:write(frozen,selection)
        print('selected',selected,flush=True)
    print(json.dumps(totals,ensure_ascii=False),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--freeze',action='store_true');main(ap.parse_args())
