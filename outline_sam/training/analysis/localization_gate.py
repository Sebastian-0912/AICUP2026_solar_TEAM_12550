"""Choose an automatic method per modality and predicted panel size.

Only G02/G07/G10 calibration labels select the rules. Input features at
inference are modality and sqrt(predicted polygon area), never GT size.
"""
import argparse
import csv
import json

import numpy as np
import shapely

import localization_refine as lr
from localization_round2 import OUT,PREVIOUS,baseline,setup,read
from tiou import to_poly

EDGES=(32.,64.,128.)
MINIMUM=50


def bucket(modality,points):
    size=np.sqrt(to_poly(points).area)
    return modality+'/'+str(int(np.searchsorted(EDGES,size,side='right')))


def fit():
    setup();b=baseline();gt=read(OUT/'gt.json');protocol=read(OUT/'protocol.json')
    names=['edges_alpha0.0_all']
    names += [f'edges{suffix}_alpha{alpha}_all' for suffix in ('','_position','_position_long') for alpha in (.25,.5,1.)]
    names += [f'component_{xy}_{out}_all' for xy in (0.,.5) for out in (0.,.25,.5)]
    # Freeze the candidate list before looking at validation results.
    for name in names:assert (OUT/'predictions'/f'{name}.json').exists(),name
    links={}
    with (OUT/'metrics/edges_alpha0.0_all_per_gt.csv').open() as fh:
        for r in csv.DictReader(fh):
            if r['split']=='calibration' and int(r['pred'])>=0:links[(r['image'],int(r['pred']))]=int(r['gt'])
    rows=[dict(image=k,obj=i,gt=links[(k,i)],bucket=bucket(k[:2],o['points']),group=protocol['groups'][k.split('/')[1]])
          for k,objs in b.items() for i,o in enumerate(objs) if (k,i) in links]
    gs=np.array([to_poly(gt[r['image']][r['gt']]['points']) for r in rows],object)
    ga=shapely.area(gs);scores=[]
    for name in names:
        preds=read(OUT/'predictions'/f'{name}.json')
        ps=np.array([to_poly(preds[r['image']][r['obj']]['points']) for r in rows],object)
        overlap=shapely.area(shapely.intersection(gs,ps))
        scores.append(overlap/(ga+shapely.area(ps)-overlap))
    scores=np.array(scores);labels=np.array([r['bucket'] for r in rows]);choices={};details={}
    for mod in ('EO','IR'):
        for i in range(4):
            key=f'{mod}/{i}';mask=labels==key;n=int(mask.sum())
            means=scores[:,mask].mean(1) if n else np.zeros(len(names))
            chosen=int(means.argmax()) if n>=MINIMUM and max(means)-means[0]>.0001 else 0
            choices[key]=names[chosen]
            details[key]=dict(n_calibration_objects=n,groups=sorted({r['group'] for r in rows if r['bucket']==key}),
                baseline_iou=float(means[0]),chosen_iou=float(means[chosen]),scores=dict(zip(names,means.tolist())))
    manifest=dict(choices=choices,details=details,candidates=names,size_edges=list(EDGES),minimum=MINIMUM,
        rule='Modality + sqrt(predicted polygon area); choose max calibration IoU, minimum50 linked predictions, improvement>0.0001; otherwise unchanged. No validation labels choose rules.')
    lr.write(OUT/'gate_selection.json',manifest)
    result={};cache={name:read(OUT/'predictions'/f'{name}.json') for name in set(choices.values())}
    for key,objects in b.items():result[key]=[cache[choices[bucket(key[:2],obj['points'])]][key][i] for i,obj in enumerate(objects)]
    lr.write(OUT/'predictions/gate_selected_all.json',result);lr.evaluate('gate_selected_all',result,sorted(result))
    print('Automatic rules',json.dumps(choices),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('command',choices=['fit']);ap.parse_args();fit()
