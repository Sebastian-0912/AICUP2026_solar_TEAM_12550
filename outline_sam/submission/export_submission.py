"""Export fixed final polygons; complete pending classes with saved models and Qwen reasons.

No training, localization inference, polygon edits or test GT access. Existing
class decisions outside the explicit needs_classification set are preserved.
This incremental completion is distinct from the historical four-score v16.
"""
from pathlib import Path
import argparse
from contextlib import nullcontext
import sys, json, collections, csv, copy, datetime
ROOT=next(p for p in Path(__file__).resolve().parents if (p/'baseline/pipeline.py').is_file())
sys.path.insert(0,str(ROOT/'analysis'))
from localization import common as runtime
runtime.install_inference_guard()
import cv2,numpy as np,torch,torchvision
from torch import nn
import crack_cls,crack_crops,hs_cls
HERE=Path(__file__).resolve().parent

cv2.setNumThreads(1);torch.set_num_threads(2);torch.manual_seed(0)


def rectangle(obj):
 a=np.asarray(obj['points'],float);return [float(a[:,0].min()),float(a[:,1].min()),float(a[:,0].max()),float(a[:,1].max())]


def thermal_crop(gray,box):
 # Match the existing hs_crops crop procedure, retaining very thin real photo
 # fragments by an enclosing pixel ROI instead of silently omitting them.
 x0,y0,x1,y1=[int(round(v)) for v in box];c=gray[max(y0,0):max(y1,1),max(x0,0):max(x1,1)];tiny=min(c.shape[:2],default=0)<3
 if not c.size:
  a,b,cx,d=box;c=gray[max(0,int(np.floor(b))):min(gray.shape[0],int(np.ceil(d))),max(0,int(np.floor(a))):min(gray.shape[1],int(np.ceil(cx)))];tiny=True
 if not c.size:raise ValueError('No visible crop')
 if c.shape[1]>c.shape[0]:c=cv2.rotate(c,cv2.ROTATE_90_CLOCKWISE)
 return cv2.resize(c,(96,96),interpolation=cv2.INTER_AREA),tiny


def classify(data, device):
 eo=torchvision.models.resnet18(weights=None);eo.fc=nn.Linear(eo.fc.in_features,1);eo.load_state_dict(torch.load(ROOT/'outputs/crack_cls/resnet18_foldall.pt',map_location='cpu',weights_only=True));eo=eo.to(device).eval()
 # hs_all.pt already contains the complete backbone. No ImageNet download is needed.
 ir=hs_cls.Net(weights=None);ir.load_state_dict(torch.load(ROOT/'outputs/hs_cls/hs_all.pt',map_location='cpu',weights_only=True));ir=ir.to(device).eval()
 rng=np.random.default_rng(0);jobs={'EO':[],'IR':[]};payload={'EO':[],'IR':[]};image_hashes={}
 for key,objects in sorted(data.items()):
  pending=[i for i,o in enumerate(objects) if o.get('needs_classification') or o.get('label') not in ('solar_panel','crack','hotspot')]
  if not pending:continue
  m,s=key.split('/');path=ROOT/f'data/test/{m}/image/{s}.jpg';image=cv2.imread(str(path));image_hashes[key]=runtime.digest(path)
  if m=='EO':
   image=cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
   for i in pending:
    c=crack_crops.crop(image,rectangle(objects[i]),160)
    if c is None:raise ValueError('Empty EO crop')
    x=(c.astype(np.float32)/255-crack_cls.MEAN)/crack_cls.STD;payload[m].append(x.transpose(2,0,1));jobs[m].append((key,i,False))
  else:
   gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY);crops=[thermal_crop(gray,rectangle(o)) for o in objects]
   for i in pending:
    peers=[j for j in range(len(objects)) if j!=i and not crops[j][1]]
    if len(peers)>30:peers=list(rng.choice(peers,30,replace=False))
    nb=np.median(np.stack([crops[j][0] for j in peers]),axis=0).astype(np.uint8) if peers else crops[i][0];payload[m].append(hs_cls.features(crops[i][0],nb));jobs[m].append((key,i,crops[i][1]))
 scores={}
 precision=torch.autocast('cuda',dtype=torch.bfloat16) if device=='cuda' else nullcontext()
 with torch.inference_mode(),precision:
  for m in ('EO','IR'):
   out=[]
   for st in range(0,len(jobs[m]),64):
    batch=payload[m][st:st+64]
    if m=='EO':z=eo(torch.from_numpy(np.stack(batch)).to(device)).squeeze(1)
    else:z=ir(torch.from_numpy(np.stack([x for x,s in batch])).to(device),torch.from_numpy(np.stack([s for x,s in batch])).to(device))
    out.extend(torch.sigmoid(z.float()).cpu().tolist())
   scores[m]=out
 records=[]
 for m in ('EO','IR'):
  threshold=.75 if m=='EO' else .95
  for (key,i,tiny),score in zip(jobs[m],scores[m]):
   obj=data[key][i];before=obj.get('label');label=('crack' if m=='EO' else 'hotspot') if score>=threshold else 'solar_panel'
   obj['label']=label;obj['classification_status']='saved_classifier_completed';obj['needs_classification']=False
   records.append(dict(image=key,index=i,label_before=before,label=label,score=score,threshold=threshold,tiny_crop=tiny,model='resnet18_foldall' if m=='EO' else 'hs_all'))
 del eo,ir;torch.cuda.empty_cache()
 return records,image_hashes


def main():
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--source',type=Path,default=ROOT/'reference/geometry.json')
 parser.add_argument('--out',type=Path,default=ROOT/'outputs/submission')
 parser.add_argument('--device',choices=['cuda','cpu'],default='cuda')
 args=parser.parse_args()
 SOURCE=args.source.resolve(strict=True)
 folder=args.out.resolve()
 if not folder.is_relative_to(ROOT/'outputs') or folder.exists():
  parser.error('請在本套件 outputs/ 下指定尚未存在的新目錄')
 if args.device=='cuda' and not torch.cuda.is_available():
  parser.error('CUDA 無法使用，請改用 --device cpu')
 OUTPUT=folder/'submission.json'
 folder.mkdir(parents=True)

 source=runtime.read_json(SOURCE);data=copy.deepcopy(source);source_hash=runtime.digest(SOURCE)
 records,images=classify(data,args.device);runtime.write_json(folder/'classification_completion.json',dict(source_sha256=source_hash,image_sha256=images,records=records,policy='Pending/new/repartitioned instances only; crack >=.75 (existing v4 panel-add threshold), hotspot >=.95 (existing high-confidence ResNet threshold). This incremental completion is not a reconstruction of v16 four-branch classification; no new validation score claimed.'))
 print('Completed classes',len(records),collections.Counter(r['label'] for r in records),flush=True)
 sys.path.insert(0,str(ROOT/'baseline/reason'));import common as reason_common;import reasoner
 assert Path(reason_common.__file__).resolve()==ROOT/'baseline/reason/common.py'
 objects={f'test/{k.split("/")[0]}/image/{k.split("/")[1]}.jpg':v for k,v in data.items()};jobs=[];candidates=runtime.read_json(HERE/'reason_candidates.json')
 for k,obs in sorted(objects.items()):
  m=reason_common.mod_of(k);w,h=(1920,1080) if m=='EO' else (640,512);pk=reason_common.paired_key(k);pw,ph=(640,512) if m=='EO' else (1920,1080)
  for obj in obs:obj['box']=rectangle(obj)
 # Build all boxes before describing paired-image context.
 for k,obs in objects.items():
  for i,obj in enumerate(obs):
   if obj['label'] in ('hotspot','crack') and not (isinstance(obj.get('reason'),str) and obj['reason'].strip()):
    m=reason_common.mod_of(k);w,h=(1920,1080) if m=='EO' else (640,512);pw,ph=(640,512) if m=='EO' else (1920,1080);prompt=reason_common.describe(obj,obs,w,h,m,objects.get(reason_common.paired_key(k)),pw,ph);jobs.append((k,i,prompt,obj['label']))
 print('Reason jobs',len(jobs),flush=True);tok,model=reasoner.load(str(ROOT/'baseline/weights/qwen_reason'),device=args.device);reasons=reasoner.predict(tok,model,[j[2] for j in jobs],[j[3] for j in jobs],candidates,mode='snap',bs=16);reason_records=[]
 for (k,i,prompt,label),sentence in zip(jobs,reasons):
  if not sentence.strip() or len(sentence)>500:raise ValueError('Invalid model reason')
  objects[k][i]['reason']=sentence;reason_records.append(dict(image=k,index=i,label=label,prompt=prompt,reason=sentence))
 runtime.write_json(folder/'reason_predictions.json',dict(model='baseline/weights/qwen_reason',mode='snap',records=reason_records))
 result={}
 for k,obs in objects.items():
  result[k]=[]
  for o in obs:
   z=dict(label=o['label'],points=o['points'])
   if z['label'] in ('hotspot','crack'):z['reason']=o['reason'];assert z['reason'].strip()
   result[k].append(z)
 with (ROOT/'data/evaluation_kit/test_images.csv').open() as f:expected={r['filename'] for r in csv.DictReader(f)}
 assert set(result)==expected and len(result)==1392
 assert all([o['points'] for o in result[f'test/{k.split("/")[0]}/image/{k.split("/")[1]}.jpg']]==[o['points'] for o in obs] for k,obs in source.items())
 assert all(data[k][i]['label']==o['label'] for k,obs in source.items() for i,o in enumerate(obs) if not o.get('needs_classification') and o.get('label') in ('solar_panel','hotspot','crack'))
 assert runtime.digest(SOURCE)==source_hash
 with OUTPUT.open('x',encoding='utf-8') as f:json.dump(result,f,ensure_ascii=False,allow_nan=False,separators=(',',':'))
 weights=[ROOT/'outputs/crack_cls/resnet18_foldall.pt',ROOT/'outputs/hs_cls/hs_all.pt',ROOT/'baseline/weights/qwen_reason/model.safetensors'];manifest=dict(created_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),version='v42',device=args.device,source=str(SOURCE),source_sha256=source_hash,submission=str(OUTPUT.relative_to(ROOT)),submission_sha256=runtime.digest(OUTPUT),images=len(result),objects=sum(map(len,result.values())),labels=dict(collections.Counter(o['label'] for v in result.values() for o in v)),geometry_exactly_matches_final=True,existing_nonpending_labels_preserved=True,completed_classifications=len(records),tiny_crop_classifications=sum(z['tiny_crop'] for z in records),reason_model_predictions=len(reasons),weights_sha256={str(p.relative_to(ROOT)):runtime.digest(p) for p in weights},sources_sha256={str(p.relative_to(ROOT)):runtime.digest(p) for p in [Path(__file__),ROOT/'analysis/crack_cls.py',ROOT/'analysis/hs_cls.py',ROOT/'analysis/crack_crops.py',ROOT/'baseline/reason/common.py',ROOT/'baseline/reason/reasoner.py']},candidate_sha256=runtime.digest(HERE/'reason_candidates.json'),test_score=None,limitations=['Incremental completion of pending class labels only; not a reconstruction of historical v16 or its four-score hotspot pipeline.','The >=.95 hotspot threshold is inherited from an existing conservative rule; its application to newly segmented and false-colour crops has no new independent validation.','Very thin photo fragments have limited defect information; tiny_crop is recorded in classification evidence.','Test has no GT and no measured new full-task or leaderboard score.'])
 runtime.write_json(OUTPUT.with_suffix('.manifest.json'),manifest);print(json.dumps({k:manifest[k] for k in ['submission','submission_sha256','images','objects','labels','completed_classifications','reason_model_predictions']},ensure_ascii=False),flush=True)
if __name__=='__main__':main()
