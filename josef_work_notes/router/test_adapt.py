"""Local real-label integration tests using a tiny synthetic final block; not scientific results."""
import tempfile,unittest
from pathlib import Path
import torch,pandas as pd
from torch import nn
import adapt as A
import train as T
class TinyBlock(nn.Module):
 def __init__(self):
  super().__init__();self.a=nn.Linear(768,8);self.b=nn.Linear(8,8);self.c=nn.Linear(8,8);self.d=nn.Linear(8,768)
 def forward(self,x,mask=None):return x+self.d(self.c(self.b(self.a(x)).tanh()).tanh())
class Tests(unittest.TestCase):
 def test_pool_and_lora(self):
  torch.manual_seed(0);b=TinyBlock().eval();x=torch.randn(2,5,768);w=torch.rand(2,5);w/=w.sum();cache=[((x,),{},w)];z=A.pool(b,cache);l=A.make_block(b,'lora_last_block');self.assertTrue(torch.allclose(z,A.pool(l,cache)));self.assertTrue(all(not p.requires_grad for n,p in l.named_parameters() if '.base.' in n));A.pool(l,cache).sum().backward();self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in l.parameters() if p.requires_grad))
 def test_real_label_cv_and_resume(self):
  torch.set_num_threads(1);torch.manual_seed(1);d,issues,_=T.load(None);ids=sorted(d.issue.unique())[:15];d=d[d.issue.isin(ids)].reset_index(drop=True);block=TinyBlock().eval().requires_grad_(False);cache={i:[((torch.randn(1,5,768),),{},torch.ones(1,5)/5)] for i in ids};A.EPOCHS=[1];A.SEEDS=[17]
  with tempfile.TemporaryDirectory() as td:
   p=Path(td);A.evaluate(d,issues,block,cache,p,'synthetic');assert (p/'COMPLETE').exists();pred=pd.read_csv(p/'predictions.csv');self.assertEqual(len(pred),15*27*3);self.assertEqual(pred.groupby('issue').fold.nunique().max(),1);A.evaluate(d,issues,block,cache,p,'synthetic')
   self.assertEqual(len(pd.read_csv(p/'predictions.csv')),len(pred))
if __name__=='__main__':unittest.main(verbosity=2)
