import torch, json, os
from model import GPT, Config
c=Config(); m=GPT(c); print('params',sum(p.numel() for p in m.parameters())); assert sum(p.numel() for p in m.parameters())==17030400
x=torch.randint(0,c.vocab,(2,12)); m.eval()
with torch.no_grad():
 a=m(x); x2=x.clone(); x2[:,6:]=torch.randint(0,c.vocab,(2,6)); b=m(x2); delta=(a[:,:6]-b[:,:6]).abs().max().item()
assert delta<1e-5
print('causal max delta',delta); print('shift example', {'source':[1,2,3,4], 'x':[1,2,3], 'target':[2,3,4]})
assert torch.isfinite(a).all(); torch.nn.functional.cross_entropy(m(x)[:,:-1].reshape(-1,c.vocab),x[:,1:].reshape(-1)).backward(); assert m.tok.weight.grad is not None
print('torch',torch.__version__,'cuda',torch.version.cuda,torch.cuda.is_available())
if torch.cuda.is_available():
 m.cuda(); z=torch.randint(0,c.vocab,(2,64),device='cuda'); loss=torch.nn.functional.cross_entropy(m(z).reshape(-1,c.vocab),z.reshape(-1)); loss.backward(); torch.cuda.synchronize(); print('GPU forward/backward OK',torch.cuda.get_device_name(0), 'bf16',torch.cuda.is_bf16_supported())
with open('smoke.json','w') as f: json.dump({'params':sum(p.numel() for p in m.parameters()),'causal_max_delta':delta,'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None},f,indent=2)
