import torch, torch.nn as nn, torch.nn.functional as F
from dataclasses import dataclass, asdict
@dataclass
class Config:
    vocab:int=8192; ctx:int=256; layers:int=6; dim:int=384; heads:int=6; dropout:float=0.1
class Block(nn.Module):
    def __init__(self,c):
        super().__init__(); self.h=c.heads; self.d=c.dim//c.heads
        self.n1=nn.LayerNorm(c.dim); self.qkv=nn.Linear(c.dim,3*c.dim,bias=False); self.proj=nn.Linear(c.dim,c.dim); self.n2=nn.LayerNorm(c.dim)
        self.mlp=nn.Sequential(nn.Linear(c.dim,4*c.dim),nn.GELU(),nn.Linear(4*c.dim,c.dim)); self.drop=nn.Dropout(c.dropout); self.p=c.dropout
    def forward(self,x):
        b,t,d=x.shape; z=self.n1(x); q,k,v=self.qkv(z).chunk(3,dim=-1)
        q,k,v=(a.view(b,t,self.h,self.d).transpose(1,2) for a in (q,k,v))
        a=F.scaled_dot_product_attention(q,k,v,dropout_p=self.p if self.training else 0,is_causal=True)
        x=x+self.drop(self.proj(a.transpose(1,2).contiguous().view(b,t,d)))
        return x+self.drop(self.mlp(self.n2(x)))
class GPT(nn.Module):
    def __init__(self,c):
        super().__init__(); self.c=c; self.tok=nn.Embedding(c.vocab,c.dim); self.pos=nn.Embedding(c.ctx,c.dim); self.drop=nn.Dropout(c.dropout); self.blocks=nn.ModuleList(Block(c) for _ in range(c.layers)); self.ln=nn.LayerNorm(c.dim); self.head=nn.Linear(c.dim,c.vocab,bias=False); self.apply(self.init)
    def init(self,m):
        if isinstance(m,(nn.Linear,nn.Embedding)):
            nn.init.normal_(m.weight,mean=0,std=.02)
            if isinstance(m,nn.Linear) and m.bias is not None: nn.init.zeros_(m.bias)
    def features(self,x):
        assert x.ndim==2 and x.size(1)<=self.c.ctx
        h=self.drop(self.tok(x)+self.pos(torch.arange(x.size(1),device=x.device))[None,:,:])
        for b in self.blocks: h=b(h)
        return self.ln(h)
    def forward(self,x): return self.head(self.features(x))
class Classifier(nn.Module):
    def __init__(self,base):
        super().__init__(); self.base=base; self.base.head=nn.Identity(); self.classifier=nn.Linear(base.c.dim,2)
    def forward(self,x,lengths):
        h=self.base.features(x); return self.classifier(h[torch.arange(len(x),device=x.device),lengths-1])
