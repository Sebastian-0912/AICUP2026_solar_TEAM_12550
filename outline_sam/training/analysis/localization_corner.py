"""Small residual corner refiner; fit G02/G07, tune G10, evaluate remaining sites.

The official detector is frozen and has seen all train sites. This tests whether
a learned refinement transfers across sites, not an independent detector score.
All predictions preserve existing object count and labels. No test data used.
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
from torch.utils.data import Dataset,DataLoader
from torchvision.models import resnet18,ResNet18_Weights

from localization_refine import OUT,ROOT,base,protocol,quad_extrapolate,write,evaluate
from tiou import to_poly

SIZE=128
FIT={'G02','G07'}
TUNE={'G10'}
DIR=OUT/'corner'


def quad(points):
    p=quad_extrapolate(points).astype(np.float32)
    if len(p)!=4:p=cv2.boxPoints(cv2.minAreaRect(np.array(points,np.float32)))
    center=p.mean(0);p=p[np.argsort(np.arctan2(p[:,1]-center[1],p[:,0]-center[0]))]
    p=np.roll(p,-int(np.argmin(p.sum(1))),axis=0)
    return p


def align(g,p):
    choices=[np.roll(q,i,axis=0) for q in (g,g[::-1]) for i in range(4)]
    return min(choices,key=lambda q:float(np.square(q-p).sum()))


def prepare():
    DIR.mkdir(parents=True,exist_ok=True)
    b=base();gt=json.loads((OUT/'gt.json').read_text());groups=protocol()['groups']
    links={}
    with open(ROOT/'outputs/train_geometry/per_gt.csv') as fh:
        for r in csv.DictReader(fh):
            pi=int(r['polygon_cleanup_pred_index'])
            if pi>=0:links[(r['image'],pi)]=(int(r['gt_index']),float(r['polygon_cleanup_iou']))
    total=sum(map(len,b.values()))
    crops=np.lib.format.open_memmap(DIR/'crops.npy',mode='w+',dtype=np.uint8,shape=(total,SIZE,SIZE,4))
    rows=[]
    for ix,(key,objs) in enumerate(sorted(b.items())):
        mod,stem=key.split('/');im=cv2.imread(str(ROOT/'data/train'/mod/'image'/f'{stem}.jpg'))
        im=cv2.cvtColor(im,cv2.COLOR_BGR2RGB)
        for pi,obj in enumerate(objs):
            q=quad(obj['points']);x0,y0,x1,y1=obj['box'];side=max(x1-x0,y1-y0)*1.5
            origin=np.array([(x0+x1-side)/2,(y0+y1-side)/2]);scale=SIZE/side
            warp=np.float32([[scale,0,-origin[0]*scale],[0,scale,-origin[1]*scale]])
            rgb=cv2.warpAffine(im,warp,(SIZE,SIZE),flags=cv2.INTER_LINEAR)
            mask=np.zeros((SIZE,SIZE),np.uint8)
            pts=(np.array(obj['points'])-origin)*scale
            cv2.fillPoly(mask,[np.round(pts*256).astype(np.int32)],255,lineType=cv2.LINE_AA,shift=8)
            row=dict(image=key,obj=pi,group=groups[stem],quad=q.tolist(),origin=origin.tolist(),side=side,
                     coords=((q-origin)/side).reshape(-1).tolist(),modality=int(mod=='IR'),target=[0.]*8,valid=False)
            if (key,pi) in links:
                gi,iou=links[(key,pi)];gp=np.array(gt[key][gi]['points'],np.float32)
                if len(gp)==4 and iou>=.8:
                    target=(align(gp,q)-q)/side
                    if np.max(np.abs(target))<=.08:row.update(target=target.reshape(-1).tolist(),valid=True)
            crops[len(rows),:,:,:3]=rgb;crops[len(rows),:,:,3]=mask;rows.append(row)
        if (ix+1)%300==0:print('corner prepare',ix+1,flush=True)
    crops.flush();write(DIR/'rows.json',rows)
    print('prepared',len(rows),'fit',sum(r['valid'] and r['group'] in FIT for r in rows),'tune',sum(r['valid'] and r['group'] in TUNE for r in rows),flush=True)


class Crops(Dataset):
    def __init__(self,rows,indices,augment=False):
        self.rows=rows;self.indices=indices;self.augment=augment;self.data=None
    def __len__(self):return len(self.indices)
    def __getitem__(self,i):
        if self.data is None:self.data=np.load(DIR/'crops.npy',mmap_mode='r')
        ix=self.indices[i];row=self.rows[ix]
        a=np.array(self.data[ix],dtype=np.float32).transpose(2,0,1)/255
        if self.augment:
            a[:3]=np.clip(a[:3]*np.random.uniform(.85,1.15)+np.random.uniform(-.04,.04),0,1)
        a[:3]=(a[:3]-np.array([.485,.456,.406],np.float32)[:,None,None])/np.array([.229,.224,.225],np.float32)[:,None,None]
        coord=np.array(row['coords']+[row['modality']],np.float32)
        return torch.from_numpy(a),torch.from_numpy(coord),torch.tensor(row['target'],dtype=torch.float32),ix


class Refiner(nn.Module):
    def __init__(self,pretrained=False):
        super().__init__()
        net=resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        old=net.conv1
        net.conv1=nn.Conv2d(4,64,7,stride=2,padding=3,bias=False)
        with torch.no_grad():net.conv1.weight.zero_();net.conv1.weight[:,:3].copy_(old.weight)
        net.fc=nn.Identity();self.backbone=net
        self.head=nn.Sequential(nn.Linear(521,128),nn.ReLU(),nn.Linear(128,8))
        nn.init.zeros_(self.head[-1].weight);nn.init.zeros_(self.head[-1].bias)
    def forward(self,x,coords):
        return self.head(torch.cat([self.backbone(x),coords],1)).tanh()*.08


def train(args):
    torch.manual_seed(20261201);np.random.seed(20261201);random.seed(20261201)
    torch.set_num_threads(4);torch.backends.cudnn.benchmark=True
    rows=json.loads((DIR/'rows.json').read_text())
    fit=[i for i,r in enumerate(rows) if r['valid'] and r['group'] in FIT]
    tune=[i for i,r in enumerate(rows) if r['valid'] and r['group'] in TUNE]
    assert not (FIT&TUNE)
    model=Refiner(pretrained=True).cuda()
    opt=torch.optim.AdamW([dict(params=model.backbone.parameters(),lr=1e-4),dict(params=model.head.parameters(),lr=4e-4)],weight_decay=1e-4)
    loader=DataLoader(Crops(rows,fit,True),batch_size=128,shuffle=True,num_workers=4,pin_memory=True,persistent_workers=True)
    tuner=DataLoader(Crops(rows,tune),batch_size=256,num_workers=2,pin_memory=True,persistent_workers=True)
    history=[];start=time.time();best=float('inf')
    for epoch in range(args.epochs):
        model.train();total=0.;count=0
        for x,c,y,_ in loader:
            x,c,y=x.cuda(non_blocking=True),c.cuda(non_blocking=True),y.cuda(non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                pred=model(x,c);loss=nn.functional.smooth_l1_loss(pred.float()*100,y*100,beta=.5)
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),2.);opt.step()
            total+=float(loss)*len(x);count+=len(x)
        model.eval();val=0.;vn=0
        with torch.no_grad():
            for x,c,y,_ in tuner:
                with torch.autocast('cuda',dtype=torch.bfloat16):pred=model(x.cuda(),c.cuda())
                val+=float(torch.abs(pred.float().cpu()-y).sum());vn+=y.numel()
        record=dict(epoch=epoch+1,fit_loss=total/count,tune_coordinate_mae=val/vn,elapsed=time.time()-start)
        history.append(record);print(json.dumps(record),flush=True)
        if val/vn<best:
            best=val/vn
            torch.save(dict(model=model.state_dict(),epoch=epoch+1,fit_groups=sorted(FIT),tune_groups=sorted(TUNE),history=history),DIR/'model.pt')
        write(DIR/'history.json',history)
    predict(args)


def predict(args):
    torch.set_num_threads(4)
    rows=json.loads((DIR/'rows.json').read_text());b=base()
    model=Refiner().cuda();model.load_state_dict(torch.load(DIR/'model.pt',map_location='cpu',weights_only=True)['model']);model.eval()
    loader=DataLoader(Crops(rows,list(range(len(rows)))),batch_size=256,num_workers=4,pin_memory=True)
    delta=np.zeros((len(rows),8),np.float32)
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        for x,c,_,ix in loader:delta[ix.numpy()]=model(x.cuda(),c.cuda()).float().cpu().numpy()
    np.save(DIR/'deltas.npy',delta)
    for alpha in (0.,.25,.5,1.):
        p={k:[dict(o) for o in v] for k,v in b.items()}
        for i,row in enumerate(rows):
            key,j=row['image'],row['obj'];obj=b[key][j];pts=np.array(obj['points'],np.float32)
            q=np.array(row['quad'],np.float32)
            unit=np.array([[0,0],[1,0],[1,1],[0,1]],np.float32)
            mat=cv2.getPerspectiveTransform(q,unit)
            uv=cv2.perspectiveTransform(pts[None],mat)[0];u=uv[:,0:1];v=uv[:,1:2]
            d=delta[i].reshape(4,2)*row['side']*alpha
            shift=(1-u)*(1-v)*d[0]+u*(1-v)*d[1]+u*v*d[2]+(1-u)*v*d[3]
            candidate=pts+shift
            new=to_poly(candidate.tolist());old=to_poly(obj['points'])
            if new is not None and new.geom_type=='Polygon' and .75<new.area/old.area<1.25:
                p[key][j]=dict(obj,points=np.round(candidate,3).tolist())
        name=f'corner_alpha{alpha}_all';write(OUT/'predictions'/f'{name}.json',p);evaluate(name,p,sorted(p))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('command',choices=['prepare','train','predict']);ap.add_argument('--epochs',type=int,default=12)
    args=ap.parse_args()
    if args.command=='prepare':prepare()
    elif args.command=='train':train(args)
    else:predict(args)
