import argparse,os,time,torch
from pathlib import Path
from tokenizers import Tokenizer
from model import GPT,Config,Classifier
os.chdir(Path(__file__).resolve().parent); p=argparse.ArgumentParser(); p.add_argument('task',choices=['story','sms']); p.add_argument('text'); p.add_argument('--init',choices=['pretrained','random'],default='pretrained'); p.add_argument('--max-new',type=int,default=60); a=p.parse_args(); assert a.text.strip(), 'Input cannot be empty'
torch.set_num_threads(4); t=Tokenizer.from_file('data/tokenizer.json'); ids=t.encode(a.text).ids
if a.task=='story':
 ck=torch.load('checkpoints/best.pt',map_location='cpu',weights_only=False); model=GPT(Config(**ck['config'])); model.load_state_dict(ck['model']); model.eval(); torch.manual_seed(99)
 with torch.inference_mode():
  for i in range(a.max_new):
   x=torch.tensor([ids[-model.c.ctx:]]); logits=model(x)[0,-1]/.8; top,idx=logits.topk(40); nxt=idx[torch.multinomial(torch.softmax(top,dim=0),1)].item(); ids.append(nxt)
   if nxt==t.token_to_id('[EOS]'): break
 print(t.decode(ids)); print('generated_tokens:',i+1)
else:
 ck=torch.load(f'checkpoints/sms_{a.init}.pt',map_location='cpu',weights_only=False); model=Classifier(GPT(Config(**ck['config']))); model.load_state_dict(ck['model']); model.eval(); trunc=len(ids)>255; ids=ids[:255]+[t.token_to_id('[EOS]')]; x=torch.tensor([ids]); l=torch.tensor([len(ids)]); start=time.perf_counter()
 with torch.inference_mode(): scores=model(x,l).softmax(-1)[0].tolist()
 print({'label':['ham','spam'][scores.index(max(scores))],'scores':scores,'truncated':trunc,'elapsed_ms':(time.perf_counter()-start)*1000,'note':'uncalibrated model scores'})
