import urllib.request,hashlib,json,os
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
os.chdir(Path(__file__).resolve().parent)
def stories(url,cap):
 with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'Mozilla/5.0'}),timeout=120) as r: data=r.read(cap)
 return [' '.join(p.split()) for p in data.decode('utf8',errors='ignore').split('<|endoftext|>')[:-1] if p.strip()]
def hash_(s): return hashlib.sha256(s.encode()).hexdigest()
base='https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-'
valid=stories(base+'valid.txt',3_000_000); blocked={hash_(s) for s in valid}; train=stories(base+'train.txt',100_000_000); seen=set(); out=[]; removed=0
for s in train:
 h=hash_(s)
 if h in blocked or h in seen: removed+=1; continue
 seen.add(h); out.append(s)
t=Tokenizer.from_file('data/tokenizer.json'); ids=[]
for s in out: ids.extend(t.encode(s).ids); ids.append(t.token_to_id('[EOS]'))
np.asarray(ids,dtype=np.uint16).tofile('data/train_expanded.bin')
Path('data/expanded_manifest.json').write_text(json.dumps({'source':base+'train.txt','bytes_cap':100000000,'stories':len(out),'removed':removed,'independent_tokens':len(ids),'excludes_all_validation_prefix_hashes':len(blocked),'tokenizer':'same as 30m phase'},indent=2)); print('DONE',len(out),len(ids),flush=True)
