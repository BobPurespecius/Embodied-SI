import time,torch,json
from model import GPT,Config
c=Config(); model=GPT(c).cuda(); opt=torch.optim.AdamW(model.parameters(),lr=3e-4); torch.cuda.reset_peak_memory_stats(); t0=time.time()
for step in range(6):
 opt.zero_grad(set_to_none=True)
 for _ in range(16):
  x=torch.randint(0,c.vocab,(8,256),device='cuda'); y=torch.randint(0,c.vocab,(8,256),device='cuda')
  with torch.autocast('cuda',dtype=torch.bfloat16): loss=torch.nn.functional.cross_entropy(model(x).reshape(-1,c.vocab),y.reshape(-1))/16
  loss.backward()
 opt.step(); torch.cuda.synchronize(); print('step',step+1,'elapsed',time.time()-t0,flush=True)
elapsed=time.time()-t0
print(json.dumps({'steps':6,'elapsed_s':elapsed,'tokens_per_s_including_initialization':6*32768/elapsed,'peak_allocated':torch.cuda.max_memory_allocated(),'peak_reserved':torch.cuda.max_memory_reserved()}),flush=True)
