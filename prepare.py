import os,urllib.request,hashlib,json,random,zipfile,io
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer,models,pre_tokenizers,decoders,trainers
ROOT=Path(__file__).resolve().parent; os.chdir(ROOT); Path('data').mkdir(exist_ok=True); random.seed(2026)
urls={'train':'https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt','valid':'https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt'}
def get_stories(url,cap):
 req=urllib.request.Request(url,headers={'User-Agent':'Mozilla/5.0'})
 with urllib.request.urlopen(req,timeout=120) as r:
  data=r.read(cap)
 parts=data.decode('utf-8',errors='ignore').split('<|endoftext|>')[:-1]
 return [' '.join(p.split()) for p in parts if p.strip()]
def unique(xs,seen):
 out=[]
 for x in xs:
  h=hashlib.sha256(x.encode()).hexdigest()
  if h not in seen: seen.add(h); out.append(x)
 return out
print('downloading bounded TinyStories prefix',flush=True)
seen=set(); train=unique(get_stories(urls['train'],20_000_000),seen); valid=unique(get_stories(urls['valid'],3_000_000),seen); random.shuffle(valid); val=valid[:len(valid)//2]; test=valid[len(valid)//2:]
assert min(map(len,[train,val,test]))>100
print('stories',len(train),len(val),len(test),flush=True)
tok=Tokenizer(models.BPE(unk_token='[UNK]')); tok.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False); tok.decoder=decoders.ByteLevel()
trainer=trainers.BpeTrainer(vocab_size=8192,special_tokens=['[PAD]','[BOS]','[EOS]','[UNK]'],initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),show_progress=False)
tok.train_from_iterator(iter(train[:30000]),trainer); tok.save('data/tokenizer.json'); assert tok.get_vocab_size()==8192
for s in ['Hi, $42!\nHello',' A cat.']:
 assert tok.decode(tok.encode(s).ids)==s
for split,stories in [('train',train),('val',val),('test',test)]:
 tokens=[]
 for text in stories: tokens.extend(tok.encode(text).ids); tokens.append(tok.token_to_id('[EOS]'))
 np.asarray(tokens,dtype=np.uint16).tofile('data/'+split+'.bin'); print(split,len(tokens),'tokens',flush=True)
with urllib.request.urlopen('https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip',timeout=120) as r: raw=r.read()
with zipfile.ZipFile(io.BytesIO(raw)) as z: sms=z.read('SMSSpamCollection').decode('utf-8')
Path('data/sms.txt').write_text(sms,encoding='utf-8')
meta={'source_urls':urls,'train_stories':len(train),'val_stories':len(val),'test_stories':len(test),'vocab':tok.get_vocab_size(),'special_ids':{x:tok.token_to_id(x) for x in ['[PAD]','[BOS]','[EOS]','[UNK]']},'sampling':'first bounded byte prefix of official source; whitespace normalized, hash dedup across splits; fixed seed 2026; split by story','sms_source':'https://archive.ics.uci.edu/dataset/228/sms+spam+collection','sms_zip_sha256':hashlib.sha256(raw).hexdigest(),'tokenizer_sample_stories':min(30000,len(train))}
Path('data/manifest.json').write_text(json.dumps(meta,indent=2),encoding='utf8'); print('DONE',flush=True)
