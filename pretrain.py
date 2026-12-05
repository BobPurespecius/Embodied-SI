import os, json, math, time, random, argparse
from pathlib import Path
import numpy as np, torch
import torch.nn.functional as F
from model import Config,GPT
from tokenizers import Tokenizer
os.chdir(Path(__file__).resolve().parent); Path('results').mkdir(exist_ok=True); Path('checkpoints').mkdir(exist_ok=True)
p=argparse.ArgumentParser(); p.add_argument('--steps',type=int,default=3052); p.add_argument('--resume',action='store_true'); p.add_argument('--eval-only',action='store_true'); a=p.parse_args()
torch.manual_seed(2026); np.random.seed(2026); random.seed(2026); torch.set_num_threads(4)
device='cuda' if torch.cuda.is_available() else 'cpu'; c=Config(); model=GPT(c).to(device); tok=Tokenizer.from_file('data/tokenizer.json')
train=np.memmap('data/train.bin',dtype=np.uint16,mode='r'); val=np.memmap('data/val.bin',dtype=np.uint16,mode='r'); test=np.memmap('data/test.bin',dtype=np.uint16,mode='r')
opt=torch.optim.AdamW([{'params':[p for n,p in model.named_parameters() if p.ndim>=2], 'weight_decay':0.1},{'params':[p for n,p in model.named_parameters() if p.ndim<2], 'weight_decay':0}],lr=.0003,betas=(.9,.95))
step=0; best=1e9; stale=0
if a.resume or a.eval_only:
 ck=torch.load('checkpoints/last.pt',map_location=device,weights_only=False); model.load_state_dict(ck['model']); opt.load_state_dict(ck['optimizer']); step=ck['step']; best=ck['best']; torch.set_rng_state(ck['torch_rng'].cpu()); np.random.set_state(ck['numpy_rng']); random.setstate(ck['python_rng']);
 if device=='cuda' and ck.get('cuda_rng') is not None: torch.cuda.set_rng_state_all([state.cpu() for state in ck['cuda_rng']])
def evaluate(data,max_tokens=102400):
 model.eval(); total=0.; n=0; end=min(len(data)-257,max_tokens)
 with torch.inference_mode():
  for start in range(0,end,256*8):
   blocks=[np.array(data[k:k+257],dtype=np.int64) for k in range(start,min(start+256*8,end),256)]
   if not blocks: continue
   t=torch.tensor(np.stack(blocks),device=device); logits=model(t[:,:-1]); loss=F.cross_entropy(logits.reshape(-1,c.vocab),t[:,1:].reshape(-1),reduction='sum'); total+=loss.item(); n+=t.size(0)*256
 return total/n
def gen(prompt,seed=99):
 torch.manual_seed(seed); ids=tok.encode(prompt).ids[-c.ctx:]; model.eval()
 with torch.inference_mode():
  for _ in range(60):
   x=torch.tensor([ids[-c.ctx:]],device=device); logits=model(x)[0,-1]/.8; top,idx=logits.topk(40); nxt=idx[torch.multinomial(torch.softmax(top,dim=0),1)].item(); ids.append(nxt)
   if nxt==tok.token_to_id('[EOS]'): break
 return tok.decode(ids)
def save():
 state={'model':model.state_dict(),'optimizer':opt.state_dict(),'step':step,'seen_tokens':step*8*16*256,'best':best,'config':vars(c),'torch_rng':torch.get_rng_state(),'numpy_rng':np.random.get_state(),'python_rng':random.getstate(),'cuda_rng':torch.cuda.get_rng_state_all() if device=='cuda' else None}
 torch.save(state,'checkpoints/last.tmp'); os.replace('checkpoints/last.tmp','checkpoints/last.pt')
if step==0:
 initval=evaluate(val); examples=[gen(s) for s in ['Once upon a time','Lily found a little','The puppy wanted to']]; Path('results/initial.json').write_text(json.dumps({'val_nll':initval,'ppl':math.exp(initval),'samples':examples},indent=2),encoding='utf8'); print('INITIAL',initval,flush=True)
if not a.eval_only:
 model.train(); t0=time.time(); start_step=step
 while step<a.steps:
  lr=.0003*min(1,(step+1)/100)*(.1+.9*.5*(1+math.cos(math.pi*max(0,step-100)/max(1,3052-100))))
  for group in opt.param_groups: group['lr']=lr
  opt.zero_grad(set_to_none=True); total=0
  for _ in range(16):
   ix=np.random.randint(0,len(train)-257,size=8); arr=np.stack([np.array(train[i:i+257],dtype=np.int64) for i in ix]); data=torch.tensor(arr,device=device)
   with torch.autocast(device_type='cuda',dtype=torch.bfloat16,enabled=device=='cuda'):
    loss=F.cross_entropy(model(data[:,:-1]).reshape(-1,c.vocab),data[:,1:].reshape(-1))/16
   loss.backward(); total+=loss.item()
  torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step(); step+=1
  if step%10==0: print(json.dumps({'step':step,'seen_tokens':step*32768,'train_nll':total,'lr':lr,'elapsed_s':time.time()-t0,'tokens_per_s':(step-start_step)*32768/(time.time()-t0),'gpu_peak_bytes':torch.cuda.max_memory_allocated() if device=='cuda' else 0}),flush=True)
  if step%100==0 or step==a.steps or step==916:
   vl=evaluate(val); print('VAL',step,vl,flush=True)
   if vl < best - 0.001:
    best=vl; stale=0; torch.save({'model':model.state_dict(),'config':vars(c),'step':step,'val_nll':vl},'checkpoints/best.tmp'); os.replace('checkpoints/best.tmp','checkpoints/best.pt')
   else: stale+=1
   save(); model.train()
   if step==916:
    torch.save({'model':model.state_dict(),'config':vars(c),'step':step},'checkpoints/pretrain_30m.pt')
  if step%100==0 and (Path('STOP').exists() or stale>=5): print('graceful stop or val plateau',flush=True); break
selected=torch.load('checkpoints/best.pt',map_location=device,weights_only=False); model.load_state_dict(selected['model']); model.eval(); vl=evaluate(val); tl=evaluate(test); samples=[gen(s) for s in ['Once upon a time','Lily found a little','The puppy wanted to']]
Path('results/pretrain_eval.json').write_text(json.dumps({'step':step,'selected_step':selected['step'],'seen_tokens':step*32768,'val_nll':vl,'val_ppl':math.exp(vl),'test_nll':tl,'test_ppl':math.exp(tl),'fixed_test_tokens_max':102400,'samples':samples,'device':device},indent=2),encoding='utf8'); print('PRETRAIN_EVAL',tl,flush=True)
