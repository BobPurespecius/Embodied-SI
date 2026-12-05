import torch,io,json
from model import Config,GPT
c=Config(vocab=128,ctx=16,layers=2,dim=64,heads=4,dropout=0); torch.manual_seed(2026); m=GPT(c); opt=torch.optim.AdamW(m.parameters(),lr=.003); x=torch.randint(0,128,(4,16)); y=torch.roll(x,-1,1)
def step(model,optimizer):
 optimizer.zero_grad(); loss=torch.nn.functional.cross_entropy(model(x).reshape(-1,128),y.reshape(-1)); loss.backward(); optimizer.step(); return loss.item()
first=step(m,opt); buf=io.BytesIO(); torch.save({'m':m.state_dict(),'o':opt.state_dict(),'rng':torch.get_rng_state()},buf); buf.seek(0); ck=torch.load(buf,weights_only=False); n=GPT(c); o=torch.optim.AdamW(n.parameters(),lr=.003); n.load_state_dict(ck['m']); o.load_state_dict(ck['o']); n.eval(); m.eval(); d=(n(x)-m(x)).abs().max().item(); assert d==0
m.train(); n.train(); a=step(m,opt); b=step(n,o); delta=max((p-q).abs().max().item() for p,q in zip(m.parameters(),n.parameters())); assert delta==0
for i in range(40): last=step(m,opt)
assert last<first*.35, (first,last)
print(json.dumps({'reload_logits_max_delta':d,'resume_next_step_param_max_delta':delta,'overfit_initial_loss':first,'overfit_final_loss':last,'overfit_steps':42},indent=2)); open('verify.json','w').write(json.dumps({'reload_logits_max_delta':d,'resume_next_step_param_max_delta':delta,'overfit_initial_loss':first,'overfit_final_loss':last,'overfit_steps':42},indent=2))
