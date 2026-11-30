#!/usr/bin/env python3
"""ResNet18 image-only baseline on frozen pneumonia manifest; best validation AUROC checkpoint."""
import argparse, json, random
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from sklearn.metrics import roc_auc_score, average_precision_score
ROOT=Path('/nfs/turbo/si-acastel/mimic-project')
class CXRs(Dataset):
 def __init__(self,df,transform): self.df=df.reset_index(drop=True);self.transform=transform
 def __len__(self):return len(self.df)
 def __getitem__(self,i):
  row=self.df.iloc[i]
  with Image.open(row.image_path) as im: x=self.transform(im.convert('RGB'))
  return x,torch.tensor(float(row.pneumonia_label),dtype=torch.float32)
def main():
 p=argparse.ArgumentParser();p.add_argument('--epochs',type=int,default=8);p.add_argument('--batch-size',type=int,default=32);p.add_argument('--workers',type=int,default=4);p.add_argument('--lr',type=float,default=1e-4);p.add_argument('--pretrained',action='store_true',help='Requires pretrained weights already cached or network access');p.add_argument('--limit',type=int,default=0,help='Optional debugging rows per split');args=p.parse_args()
 random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.cuda.manual_seed_all(42)
 torch.backends.cudnn.benchmark=True
 device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
 if device.type!='cuda': raise RuntimeError('No CUDA GPU detected. Submit this script to a GPU compute node via Slurm.')
 df=pd.read_parquet(ROOT/'Capstone/data/pneumonia_diagnosis_manifest.parquet')
 assert df.study_id.is_unique and df.groupby('subject_id').split.nunique().max()==1
 assert set(df.split)=={'train','val','test'}
 train=df[df.split=='train'].copy();val=df[df.split=='val'].copy()
 if args.limit:train=train.head(args.limit);val=val.head(args.limit)
 for name,part in [('train',train),('val',val)]:
  if part.pneumonia_label.nunique()!=2:raise ValueError(f'{name} has only one class')
  print(name,len(part),'positive',int(part.pneumonia_label.sum()),flush=True)
 tf=transforms.Compose([transforms.Resize((224,224)),transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
 loaders={name:DataLoader(CXRs(part,tf),batch_size=args.batch_size,shuffle=(name=='train'),num_workers=args.workers,pin_memory=True) for name,part in [('train',train),('val',val)]}
 weights=models.ResNet18_Weights.DEFAULT if args.pretrained else None
 net=models.resnet18(weights=weights);net.fc=nn.Linear(net.fc.in_features,1);net=net.to(device)
 opt=torch.optim.AdamW(net.parameters(),lr=args.lr)
 pos=int(train.pneumonia_label.sum());neg=len(train)-pos
 criterion=nn.BCEWithLogitsLoss(pos_weight=torch.tensor([neg/max(pos,1)],device=device))
 out=ROOT/'Capstone/results/resnet_pneumonia';out.mkdir(parents=True,exist_ok=True)
 best=-1
 for epoch in range(1,args.epochs+1):
  net.train();loss_sum=0
  for x,y in loaders['train']:
   x=x.to(device,non_blocking=True);y=y.to(device,non_blocking=True)
   opt.zero_grad(set_to_none=True);logits=net(x).flatten();loss=criterion(logits,y);loss.backward();opt.step();loss_sum+=float(loss.item())*len(y)
  net.eval();ys=[];ps=[]
  with torch.no_grad():
   for x,y in loaders['val']:
    logits=net(x.to(device,non_blocking=True)).flatten();ps.extend(torch.sigmoid(logits).cpu().numpy().tolist());ys.extend(y.numpy().tolist())
  auc=roc_auc_score(ys,ps);ap=average_precision_score(ys,ps)
  metrics={'epoch':epoch,'train_loss':loss_sum/len(train),'val_auroc':auc,'val_auprc':ap}
  print(json.dumps(metrics),flush=True)
  with (out/'history.jsonl').open('a') as f:f.write(json.dumps(metrics)+'\n')
  if auc>best:
   best=auc;torch.save({'state_dict':net.state_dict(),'epoch':epoch,'val_auroc':auc,'pretrained':args.pretrained},out/'best.pt')
 print('Finished. Best validation AUROC:',best,flush=True)
if __name__=='__main__':main()
