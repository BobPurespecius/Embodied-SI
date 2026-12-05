import os, random, json, argparse, time
from pathlib import Path
import numpy as np, torch
import torch.nn.functional as F


from tokenizers import Tokenizer
from model import GPT, Config, Classifier
os.chdir(Path(__file__).resolve().parent); torch.set_num_threads(4); random.seed(2026); np.random.seed(2026); torch.manual_seed(2026)
p=argparse.ArgumentParser(); p.add_argument('--init',choices=['random','pretrained'],required=True); p.add_argument('--epochs',type=int,default=5); args=p.parse_args(); device='cuda' if torch.cuda.is_available() else 'cpu'
tok=Tokenizer.from_file('data/tokenizer.json'); raw=Path('data/sms.txt').read_text(encoding='utf8').splitlines(); unique={}; conflicts=set(); bad=0
for line in raw:
 parts=line.split('\t',1)
 if len(parts)!=2 or parts[0] not in ('ham','spam') or not parts[1].strip(): bad+=1; continue
 label,text=parts; norm=' '.join(text.split()); key=norm.casefold()
 if key in unique and unique[key][0]!=label: conflicts.add(key)
 else: unique[key]=(label,norm)
items=[(label,text) for k,(label,text) in unique.items() if k not in conflicts]; labels=[int(l=='spam') for l,t in items]
groups=[[i for i,y in enumerate(labels) if y==j] for j in (0,1)]; [random.Random(2026+j).shuffle(g) for j,g in enumerate(groups)]; tr=[]; va=[]; te=[]
for g in groups:
 n=len(g); a=int(n*.7); b=int(n*.85); tr.extend(g[:a]); va.extend(g[a:b]); te.extend(g[b:])
tr=np.array(tr); va=np.array(va); te=np.array(te)
encoded=[]; truncated=0
for l,t in items:
 ids=tok.encode(t).ids; truncated+=int(len(ids)>255); encoded.append(ids[:255]+[tok.token_to_id('[EOS]')])
counts=np.bincount([labels[i] for i in tr],minlength=2); weights=torch.tensor(len(tr)/(2*counts),device=device,dtype=torch.float32)
def batch(indices):
 seq=[encoded[i] for i in indices]; lens=torch.tensor([len(s) for s in seq],device=device); arr=torch.full((len(seq),int(lens.max())),tok.token_to_id('[PAD]'),dtype=torch.long,device=device)
 for j,s in enumerate(seq): arr[j,:len(s)]=torch.tensor(s,device=device)
 return arr,lens,torch.tensor([labels[i] for i in indices],device=device)
def stats(y,p):
 cm=[[0,0],[0,0]]
 for a,b in zip(y,p): cm[a][b]+=1
 def vals(k):
  tp=cm[k][k]; fp=cm[1-k][k]; fn=cm[k][1-k]; pr=tp/(tp+fp) if tp+fp else 0.; re=tp/(tp+fn) if tp+fn else 0.; f=2*pr*re/(pr+re) if pr+re else 0.; return pr,re,f
 ham=vals(0); spam=vals(1)
 return {'accuracy':(cm[0][0]+cm[1][1])/len(y),'macro_f1':(ham[2]+spam[2])/2,'spam_precision':spam[0],'spam_recall':spam[1],'spam_f1':spam[2],'confusion_matrix':cm}
def metrics(indices):
 model.eval(); pred=[]; truth=[]; loss=0
 with torch.inference_mode():
  for start in range(0,len(indices),16):
   x,l,y=batch(indices[start:start+16]); out=model(x,l); loss+=F.cross_entropy(out,y,reduction='sum').item(); pred.extend(out.argmax(-1).tolist()); truth.extend(y.tolist())
 return {'loss':loss/len(truth),**stats(truth,pred)}
base=GPT(Config())
if args.init=='pretrained':
 ck=torch.load('checkpoints/best.pt',map_location='cpu',weights_only=False); base.load_state_dict(ck['model'])
model=Classifier(base).to(device); opt=torch.optim.AdamW([{'params':model.base.parameters(),'lr':2e-5},{'params':model.classifier.parameters(),'lr':1e-4}],weight_decay=.01)
best=-1; history=[]
for epoch in range(args.epochs):
 model.train(); perm=np.random.RandomState(2026+epoch).permutation(tr); start_time=time.time(); running=0
 for start in range(0,len(perm),16):
  x,l,y=batch(perm[start:start+16]); opt.zero_grad(set_to_none=True)
  with torch.autocast(device_type='cuda',dtype=torch.bfloat16,enabled=device=='cuda'): loss=F.cross_entropy(model(x,l),y,weight=weights)
  loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.); opt.step(); running+=loss.item()
 v=metrics(va); row={'epoch':epoch+1,'train_loss_mean_batch':running/((len(perm)+15)//16),'val':v,'seconds':time.time()-start_time}; history.append(row); print(args.init,json.dumps(row),flush=True)
 if v['macro_f1']>best:
  best=v['macro_f1']; torch.save({'model':model.state_dict(),'config':vars(Config()),'epoch':epoch+1,'init':args.init},f'checkpoints/sms_{args.init}.pt')
ck=torch.load(f'checkpoints/sms_{args.init}.pt',map_location=device,weights_only=False); model.load_state_dict(ck['model']); res=metrics(te)
truth=[labels[i] for i in te]; baseline=stats(truth,[0]*len(truth))
out={'init':args.init,'history':history,'selected_epoch':ck['epoch'],'test':res,'majority_baseline':baseline,'data':{'raw_lines':len(raw),'bad':bad,'conflicting_groups':len(conflicts),'unique':len(items),'train':len(tr),'val':len(va),'test':len(te),'train_class_counts':counts.tolist(),'truncated':truncated},'matched_budget_epochs':args.epochs,'seed':2026}
Path(f'results/sms_{args.init}.json').write_text(json.dumps(out,indent=2),encoding='utf8'); print('RESULT',json.dumps(out),flush=True)
