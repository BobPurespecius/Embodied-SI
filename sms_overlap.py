import os,re,random,json,hashlib
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
rows={}; conflicts=set()
for line in Path('data/sms.txt').read_text(encoding='utf8').splitlines():
 p=line.split('\t',1)
 if len(p)!=2 or p[0] not in ('ham','spam') or not p[1].strip(): continue
 label,text=p; text=' '.join(text.split()); key=text.casefold()
 if key in rows and rows[key][0]!=label: conflicts.add(key)
 else: rows[key]=(label,text)
items=[x for k,x in rows.items() if k not in conflicts]; labels=[int(l=='spam') for l,t in items]
groups=[[i for i,y in enumerate(labels) if y==j] for j in (0,1)]
for j,g in enumerate(groups): random.Random(2026+j).shuffle(g)
splits={'train':[],'val':[],'test':[]}
for g in groups:
 n=len(g); a=int(n*.7); b=int(n*.85); splits['train']+=g[:a]; splits['val']+=g[a:b]; splits['test']+=g[b:]
def template(t):
 t=t.casefold(); t=re.sub(r'https?://\S+|www\.\S+',' URL ',t); t=re.sub(r'\d+',' N ',t); t=re.sub(r'[^\w]+',' ',t); return ' '.join(t.split())
sets={s:{template(items[i][1]) for i in idx} for s,idx in splits.items()}; pairs={}
for a,b in [('train','val'),('train','test'),('val','test')]:
 shared=sets[a]&sets[b]; pairs[a+'_'+b]={'shared_normalized_templates':len(shared),'messages_'+a:sum(template(items[i][1]) in shared for i in splits[a]),'messages_'+b:sum(template(items[i][1]) in shared for i in splits[b])}
out={'method':'casefold; URLs to URL; digit runs to N; punctuation to spaces; collapse whitespace. Diagnostic only, not a guarantee of no semantic overlap. No SMS text exported.','split_seed':2026,'pairs':pairs}
Path('results/sms_template_overlap.json').write_text(json.dumps(out,indent=2),encoding='utf8'); print(json.dumps(out,indent=2))
