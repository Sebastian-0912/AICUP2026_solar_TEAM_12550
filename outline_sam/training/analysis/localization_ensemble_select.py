"""Site-cross-fitted geometry selector; GT appears only in training/evaluation."""
import argparse
import collections
import csv
import json
import sys

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

from sam2_auto import ROOT,read,write,sha
from localization_ensemble_generate import OUT
from geometry_ensemble import FEATURES
from tiou import to_poly
from train_geometry_eval import match
from localization_fusion_eval import metrics,summary
from sam_auto_fusion import OUT as FUSION

CALIBRATION={'G02','G07','G10'}
PARAMETERS={'hgb7':dict(max_leaf_nodes=7,min_samples_leaf=30),'hgb15':dict(max_leaf_nodes=15,min_samples_leaf=30)}
THRESHOLDS=(0.,.001,.003,.005,.01,.02)


def select(objects,candidates,scores,threshold):
    chosen={}
    for candidate,score in zip(candidates,scores):
        if score<=threshold:continue
        f=candidate['features']
        if f[FEATURES.index('removed_fraction')]>.1 and f[FEATURES.index('removed_bright')]>.6:continue
        index=candidate['index']
        if index not in chosen or score>chosen[index][0]:chosen[index]=(float(score),candidate)
    result=[dict(o) for o in objects]
    for index,(score,candidate) in chosen.items():
        result[index].update(points=candidate['points'],bbox=list(to_poly(candidate['points']).bounds),geometry_source='learned_model_selection',
                             geometry_candidate_kind=candidate['kind'],geometry_predicted_gain=score,needs_recrop=True)
    return result,[dict(index=i,predicted_gain=v[0],kind=v[1]['kind']) for i,v in chosen.items()]


def train(args):
    groups={r['frame_id']:r['group'] for r in csv.DictReader((ROOT/'data/supplement/train_groups.csv').open())}
    gtall=read(ROOT/'outputs/localization_refine_20261201/gt.json');rows={};x=[];y=[];g=[];weights=[];positions={}
    for path in sorted((OUT/'candidates/train').glob('*.json')):
        row=read(path);key=row['image'];rows[key]=row;gt=gtall[key];polys=[to_poly(o['points']) for o in row['objects']]
        assert row['source_sha256']==sha(ROOT/'analysis/geometry_ensemble.py')
        assignment={pi:(gi,iou) for gi,pi,iou,_ in match([to_poly(o['points']) for o in gt],polys)}
        counts=collections.Counter(c['index'] for c in row['candidates']);positions[key]=[]
        for c in row['candidates']:
            if c['index'] not in assignment:positions[key].append(None);continue
            gi,old_iou=assignment[c['index']];a,b=to_poly(gt[gi]['points']),to_poly(c['points']);new_iou=a.intersection(b).area/a.union(b).area
            positions[key].append(len(x));x.append(c['features']);y.append(new_iou-old_iou);g.append(groups[key.split('/')[1]]);weights.append(1./counts[c['index']])
    expected={key for key,r in read(FUSION/'scan_train.json').items() if r['eligible']}
    assert set(rows)==expected,('Train candidate set incomplete',len(rows),len(expected))
    x=np.asarray(x,np.float32);y=np.asarray(y);g=np.asarray(g);weights=np.asarray(weights)
    assert x.shape[1]==len(FEATURES) and len(set(g))>=6
    write(OUT/'training_dataset_summary.json',dict(images=len(rows),alternatives=len(x),groups=dict(collections.Counter(g)),
          feature_names=FEATURES,positive=int((y>0).sum()),negative=int((y<0).sum())))
    oof={};models={};fold_records=[]
    for name,parameters in PARAMETERS.items():
        pred=np.zeros(len(x));splits=[]
        for fold,(train_ix,val_ix) in enumerate(GroupKFold(3).split(x,y,g)):
            model=HistGradientBoostingRegressor(**parameters,max_iter=180,learning_rate=.05,l2_regularization=1.,early_stopping=False,random_state=20261202)
            model.fit(x[train_ix],y[train_ix],sample_weight=weights[train_ix]);pred[val_ix]=model.predict(x[val_ix]);splits.append(dict(fold=fold,train_groups=sorted(set(g[train_ix])),validation_groups=sorted(set(g[val_ix]))))
        oof[name]=pred;fold_records.append(dict(model=name,folds=splits))
    base={key:metrics(gtall[key],row['objects']) for key,row in rows.items()};calib=[k for k in rows if groups[k.split('/')[1]] in CALIBRATION]
    base_cal=summary([base[k] for k in calib]);comparisons=[];best=(0.,0.,'off',0.)
    for name,pred in oof.items():
        for threshold in THRESHOLDS:
            scores=[]
            for key in calib:
                row=rows[key];values=[float(pred[p]) if p is not None else -1. for p in positions[key]]
                output,_=select(row['objects'],row['candidates'],values,threshold);scores.append(metrics(gtall[key],output))
            aggregate=summary(scores);comparisons.append(dict(model=name,threshold=threshold,metrics=aggregate))
            if aggregate['f1_50']+1e-12<base_cal['f1_50']:continue
            gain=aggregate['iou']-base_cal['iou']
            if (gain,aggregate['f1_90'],name,threshold)>best:best=(gain,aggregate['f1_90'],name,threshold)
    chosen=best[2];threshold=best[3]
    selection=dict(model=chosen,threshold=threshold,calibration_groups=sorted(CALIBRATION),criterion='Site OOF calibration mean IoU under nondecreasing F1@.5; F1@.9 breaks ties',
                   features=FEATURES,source_sha256=sha(ROOT/'analysis/geometry_ensemble.py'),selector_source_sha256=sha(ROOT/'analysis/localization_ensemble_select.py'),
                   note='Each OOF candidate prediction excludes its entire site. Parameter/threshold choice uses G02/G07/G10. Upstream detector/refiners saw train; not an independent end-to-end benchmark.')
    write(OUT/'selector_selection.json',selection);write(OUT/'calibration_comparisons.json',dict(baseline=base_cal,comparisons=comparisons,folds=fold_records))
    if chosen!='off':
        model=HistGradientBoostingRegressor(**PARAMETERS[chosen],max_iter=180,learning_rate=.05,l2_regularization=1.,early_stopping=False,random_state=20261202)
        model.fit(x,y,sample_weight=weights);joblib.dump(model,OUT/'selector.joblib')
    totals={};outputs={};traces={};perimage={}
    for key,row in rows.items():
        values=[float(oof[chosen][p]) if p is not None else -1. for p in positions[key]] if chosen!='off' else [-1.]*len(row['candidates'])
        result,trace=select(row['objects'],row['candidates'],values,threshold);outputs[key]=result;traces[key]=trace
        perimage[key]=dict(previous=base[key],ensemble=metrics(gtall[key],result))
    for partition in ('all','calibration','validation'):
        keys=[key for key in rows if partition=='all' or partition==('calibration' if groups[key.split('/')[1]] in CALIBRATION else 'validation')]
        totals[partition]={method:summary([perimage[key][method] for key in keys]) for method in ('previous','ensemble')}
    write(OUT/'predictions/train_oof_routed.json',outputs);write(OUT/'traces_train_oof.json',traces);write(OUT/'metrics/routed_oof.json',totals);write(OUT/'metrics/routed_oof_per_image.json',perimage)
    print(json.dumps(dict(selection=selection,metrics=totals),ensure_ascii=False),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);train(ap.parse_args())
