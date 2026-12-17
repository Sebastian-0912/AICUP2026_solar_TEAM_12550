"""Learn local edge offsets with three site-disjoint out-of-fold models.

The tiny network sees native-resolution strips around predicted polygon sides,
not a resized whole-panel crop. Fixed 8 epochs; no checkpoint or threshold is
chosen using the fold being predicted. GT is used for training targets only.
"""
import argparse
import csv
import json
from pathlib import Path
import random
import time

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset,DataLoader,WeightedRandomSampler

import localization_refine as lr
from localization_corner import quad,align
from localization_round2 import PREVIOUS,OUT,ROOT,baseline,setup,read
from tiou import to_poly

DIR=OUT/'edges'
FOLDS=[{'G01','G05','G10','G11','G12'},{'G03','G04','G06','G08','G09'},{'G02','G07'}]
HEIGHT=32
WIDTH=65
ALPHAS=(0.,.25,.5,1.)


def frame(points,side):
    a=points[side];b=points[(side+1)%4];u=b-a
    length=np.linalg.norm(u);u=u/max(length,1e-6)
    n=np.array([-u[1],u[0]])
    if (points.mean(0)-(a+b)/2)@n>0:n=-n
    return a,u,n,length


def prepare():
    setup();DIR.mkdir(parents=True,exist_ok=True);b=baseline();gt=read(OUT/'gt.json');protocol=read(OUT/'protocol.json')
    links={}
    with (PREVIOUS/'metrics/sam_sam2_full_all_unionfree3_per_gt.csv').open() as fh:
        for r in csv.DictReader(fh):
            if int(r['pred'])>=0:links[(r['image'],int(r['pred']))]=(int(r['gt']),float(r['iou']))
    count=sum(map(len,b.values()))*4
    cache=np.lib.format.open_memmap(DIR/'profiles.npy',mode='w+',dtype=np.uint8,shape=(count,3,HEIGHT,WIDTH))
    targets=np.zeros((count,2),np.float32);valid=np.zeros(count,bool);metadata=[]
    edge=0;start=time.time()
    for ix,(key,objects) in enumerate(sorted(b.items())):
        mod,stem=key.split('/');im=cv2.imread(str(ROOT/'data/train'/mod/'image'/f'{stem}.jpg'))
        im=cv2.cvtColor(im,cv2.COLOR_BGR2RGB)
        for pi,obj in enumerate(objects):
            q=quad(obj['points']).astype(float);p=to_poly(obj['points']);qp=to_poly(q)
            safe=q.shape==(4,2) and qp is not None and .85<qp.area/p.area<1.2
            lengths=np.linalg.norm(np.roll(q,-1,axis=0)-q,axis=1)
            band=float(np.clip(min(lengths)*.07,2.,12.))
            row=dict(image=key,obj=pi,quad=q.tolist(),band=band,group=protocol['groups'][stem],safe=bool(safe))
            metadata.append(row)
            target=None
            if (key,pi) in links:
                gi,iou=links[(key,pi)];g=np.array(gt[key][gi]['points'],float)
                if safe and len(g)==4 and iou>=.8:target=align(g,q)
            ts=np.linspace(.05,.95,HEIGHT)
            ds=np.linspace(-band,band,WIDTH)
            for side in range(4):
                a,u,n,length=frame(q,side)
                xy=a+ts[:,None,None]*length*u+ds[None,:,None]*n
                strip=cv2.remap(im,xy[:,:,0].astype(np.float32),xy[:,:,1].astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
                cache[edge]=strip.transpose(2,0,1)
                if target is not None:
                    ga=target[side];gv=target[(side+1)%4]-ga
                    gn=np.array([-gv[1],gv[0]]);gn/=max(np.linalg.norm(gn),1e-6)
                    if abs(n@gn)>.9:
                        delta=np.array([(ga-(a+t*length*u))@gn/(n@gn)/band for t in (.05,.95)])
                        if max(abs(delta))<=1.25:targets[edge]=delta;valid[edge]=True
                edge+=1
        if (ix+1)%200==0:print('edge prepare',ix+1,'/',len(b),'seconds',round(time.time()-start,1),flush=True)
    cache.flush();np.save(DIR/'targets.npy',targets);np.save(DIR/'valid.npy',valid);lr.write(DIR/'objects.json',metadata)
    lr.write(DIR/'protocol.json',dict(folds=[sorted(f) for f in FOLDS],epochs=8,seed=20261202,alphas=ALPHAS,
        note='All predictions use site-disjoint refiner models. Official detector trained on all sites. Alpha is chosen using only G02/G07/G10 out-of-fold calibration scores.'))
    print('Prepared',edge,'edge strips; valid targets',int(valid.sum()),flush=True)


class Strips(Dataset):
    def __init__(self,indices,augment=False,position=False):
        self.indices=np.array(indices);self.augment=augment;self.cache=None
        self.targets=np.load(DIR/'targets.npy');self.position=position
        self.features=np.load(DIR/'features.npy') if position else None
    def __len__(self):return len(self.indices)
    def __getitem__(self,i):
        if self.cache is None:self.cache=np.load(DIR/'profiles.npy',mmap_mode='r')
        ix=self.indices[i];a=np.array(self.cache[ix],np.float32)/255;y=self.targets[ix].copy()
        if self.augment:
            if not self.position and random.random()<.5:a=a[:,::-1].copy();y=y[::-1].copy()
            a=np.clip(a*random.uniform(.7,1.3)+random.uniform(-.04,.04),0,1)
        features=self.features[ix].copy() if self.position else np.zeros(6,np.float32)
        return torch.from_numpy(a),torch.from_numpy(y),torch.from_numpy(features),int(ix)


def make_features():
    if (DIR/'features.npy').exists():return
    features=[]
    for row in read(DIR/'objects.json'):
        q=np.array(row['quad'],float)
        for side in range(4):
            a,_,normal,_=frame(q,side)
            features.append([row['band']/12,*normal,*(a%1),float(row['image'].startswith('IR'))])
    np.save(DIR/'features.npy',np.array(features,np.float32))


class Net(nn.Module):
    def __init__(self,position=False):
        super().__init__()
        self.position=position
        layers=[];channels=8
        for cout in (16,32,48):
            layers += [nn.Conv2d(channels,cout,3,stride=2,padding=1),nn.GroupNorm(8,cout),nn.SiLU()]
            channels=cout
        self.conv=nn.Sequential(*layers)
        self.head=nn.Sequential(nn.Identity(),nn.Linear(48*4*9+(6 if position else 0),128),nn.SiLU(),nn.Linear(128,2))
        nn.init.zeros_(self.head[-1].weight);nn.init.zeros_(self.head[-1].bias)
        yy,xx=torch.meshgrid(torch.linspace(-1,1,HEIGHT),torch.linspace(-1,1,WIDTH),indexing='ij')
        self.register_buffer('coords',torch.stack([yy,xx])[None])
    def forward(self,x,features=None):
        mean=x.mean((2,3),keepdim=True);std=x.std((2,3),keepdim=True).clamp_min(.05)
        z=torch.cat([x,(x-mean)/std,self.coords.expand(len(x),-1,-1,-1)],1)
        z=self.conv(z).flatten(1)
        if self.position:z=torch.cat([z,features],1)
        return self.head(z).tanh()*1.5


def run_dir(args):return DIR if args.variant=='plain' else DIR/args.variant


def run_prefix(args):return 'edges' if args.variant=='plain' else 'edges_'+args.variant


def train(args):
    torch.set_num_threads(4);objects=read(DIR/'objects.json');valid=np.load(DIR/'valid.npy');start=time.time()
    position=args.variant!='plain';folder=run_dir(args);folder.mkdir(exist_ok=True)
    lr.write(folder/('run_protocol_all.json' if args.folds=='all' else 'run_protocol.json'),dict(folds=[sorted(f) for f in FOLDS],epochs=args.epochs,variant=args.variant,
        shift_augmentation=.25 if position else 0,features='band, outward normal xy, seed fractional xy, modality' if position else 'image strips only',
        seed=20261202,checkpoint_rule='Fixed final epoch; no held-out checkpoint selection'))
    if position:make_features()
    groups=np.array([o['group'] for o in objects for _ in range(4)])
    for fold in args.folds.split(','):
        fold=int(fold) if fold!='all' else 'all';seed=20261202+(fold if fold!='all' else 3)
        torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
        heldout=FOLDS[fold] if fold!='all' else set();indices=np.flatnonzero(valid&~np.isin(groups,list(heldout)))
        unique,counts=np.unique(groups[indices],return_counts=True);frequency=dict(zip(unique,counts))
        weights=np.array([1/frequency[g] for g in groups[indices]],float)
        sampler=WeightedRandomSampler(torch.from_numpy(weights),num_samples=len(indices),replacement=True)
        loader=DataLoader(Strips(indices,True,position),batch_size=512,sampler=sampler,num_workers=4,pin_memory=True,persistent_workers=True)
        model=Net(position).cuda();opt=torch.optim.AdamW(model.parameters(),lr=4e-4,weight_decay=1e-3)
        history=[]
        for epoch in range(args.epochs):
            model.train();total=0.;count=0
            for x,y,features,_ in loader:
                x,y,features=x.cuda(non_blocking=True),y.cuda(non_blocking=True),features.cuda(non_blocking=True);opt.zero_grad(set_to_none=True)
                if position:
                    # Translate the virtual seed line; preserve its global pixel phase.
                    shift=torch.empty(len(x),device='cuda').uniform_(-.25,.25)
                    grid=model.coords[:,[1,0]].permute(0,2,3,1).expand(len(x),-1,-1,-1).clone()
                    grid[:,:,:,0]+=shift[:,None,None]
                    x=nn.functional.grid_sample(x,grid,align_corners=True,padding_mode='border')
                    y=y-shift[:,None]
                    features[:,3:5]=(features[:,3:5]+features[:,1:3]*features[:,0:1]*12*shift[:,None])%1
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    prediction=model(x,features);loss=nn.functional.smooth_l1_loss(prediction.float(),y,beta=.1)
                loss.backward();nn.utils.clip_grad_norm_(model.parameters(),2.);opt.step()
                total+=float(loss.detach())*len(x);count+=len(x)
            row=dict(fold=fold,epoch=epoch+1,fit_loss=total/count,elapsed=time.time()-start)
            history.append(row);lr.write(folder/f'fold{fold}_history.json',history);print(json.dumps(row),flush=True)
        torch.save(dict(model=model.state_dict(),heldout=sorted(heldout),fit_groups=sorted(str(g) for g in set(groups)-heldout),epochs=args.epochs,variant=args.variant),folder/f'fold{fold}.pt')
        if fold=='all':continue
        model.eval();indices=np.flatnonzero(np.isin(groups,list(heldout)))
        loader=DataLoader(Strips(indices,position=position),batch_size=1024,num_workers=4,pin_memory=True)
        delta=np.full((len(groups),2),np.nan,np.float32)
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
            for x,_,features,ids in loader:delta[ids.numpy()]=model(x.cuda(),features.cuda()).float().cpu().numpy()
        np.save(folder/f'fold{fold}_delta.npy',delta)
        print('Finished out-of-fold inference',fold,'edges',len(indices),flush=True)


def adjusted_quad(q,delta,band,alpha):
    lines=[]
    for side in range(4):
        a,u,n,length=frame(q,side)
        ends=np.array([a+t*length*u+n*band*alpha*d for t,d in zip((.05,.95),delta[side])])
        v=ends[1]-ends[0];v/=max(np.linalg.norm(v),1e-6);lines.append((ends[0],v))
    result=[]
    for i in range(4):
        a,u=lines[i-1];b,v=lines[i];mat=np.stack([u,-v],axis=1)
        if abs(np.linalg.det(mat))<.15:return None
        result.append(a+u*np.linalg.solve(mat,b-a)[0])
    return np.asarray(result)


def predict(args):
    setup();objects=read(DIR/'objects.json');b=baseline()
    groups=np.array([o['group'] for o in objects for _ in range(4)])
    delta=np.zeros((len(groups),2),np.float32)
    for i,heldout in enumerate(FOLDS):
        d=np.load(run_dir(args)/f'fold{i}_delta.npy');mask=np.isin(groups,list(heldout))
        assert np.isfinite(d[mask]).all();delta[mask]=d[mask]
    delta=delta.reshape(-1,4,2)
    for alpha in ALPHAS:
        preds={k:[dict(o) for o in v] for k,v in b.items()}
        for row,d in zip(objects,delta):
            if alpha==0 or not row['safe']:continue
            key=row['image'];i=row['obj'];obj=b[key][i];q=np.array(row['quad'],float)
            refined=adjusted_quad(q,d,row['band'],alpha)
            if refined is None:continue
            # Map the original polygon, preserving detector-clipped extra corners.
            H=cv2.getPerspectiveTransform(q.astype(np.float32),refined.astype(np.float32))
            points=cv2.perspectiveTransform(np.array(obj['points'],np.float32)[None],H)[0]
            poly=to_poly(points);old=to_poly(obj['points'])
            if poly is None or not poly.is_valid or not .85<poly.area/old.area<1.15:continue
            preds[key][i]=dict(obj,points=np.round(points.astype(float),3).tolist())
        name=f'{run_prefix(args)}_alpha{alpha}_all';lr.write(OUT/'predictions'/f'{name}.json',preds);lr.evaluate(name,preds,sorted(preds))


def select(args):
    """Predeclared: select strength separately per modality on calibration only."""
    setup();names=[f'{run_prefix(args)}_alpha{a}_all' for a in ALPHAS]
    metrics={name:read(OUT/'metrics'/f'{name}.json') for name in names}
    choices={mod:max(names,key=lambda name:metrics[name]['calibration/'+mod]['iou']) for mod in ('EO','IR')}
    lr.write(run_dir(args)/'selection.json',dict(choices=choices,rule='Maximize out-of-fold calibration IoU separately for EO/IR; no validation scores used.'))
    predictions={name:read(OUT/'predictions'/f'{name}.json') for name in set(choices.values())}
    result={key:predictions[choices[key[:2]]][key] for key in baseline()}
    name=run_prefix(args)+'_selected_all';lr.write(OUT/'predictions'/f'{name}.json',result);lr.evaluate(name,result,sorted(result))
    print('Calibration-selected strengths',choices,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('command',choices=['prepare','train','predict','select'])
    ap.add_argument('--epochs',type=int,default=8);ap.add_argument('--folds',default='0,1,2')
    ap.add_argument('--variant',choices=['plain','position','position_long'],default='plain');args=ap.parse_args()
    DIR.mkdir(parents=True,exist_ok=True);cv2.setNumThreads(2)
    {'prepare':prepare,'train':lambda:train(args),'predict':lambda:predict(args),'select':lambda:select(args)}[args.command]()
