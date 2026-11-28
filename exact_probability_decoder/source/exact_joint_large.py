"""Numba in-place XOR-convolution exact P(syndrome,logical) for small surface codes.

Uses O(2^(m+1)) RAM per physical regime rather than one large temporary
index array per noise mechanism. Enforces a memory limit on the number of syndrome states. All results computed from
physical error event masks (no test labels/hardcoded outcome tables).
"""
from pathlib import Path
import time,os
import numpy as np
from numba import njit

@njit(cache=True)
def update(prob,mask,rate):
 if mask==0:return
 n=len(prob)
 msb=1<<(int(mask).bit_length()-1) if False else 0
 # Numba lacks arbitrary int.bit_length(), use shift loop:
 v=mask
 while v>0:
  msb=v;v&=v-1
 assert msb>0
 stride=msb<<1
 q=1.-rate
 for k in range(0,n,stride):
  for j in range(msb):
   i=k+j;t=i^mask
   a=prob[i];b=prob[t]
   prob[i]=q*a+rate*b
   prob[t]=rate*a+q*b


def compute(ch,out=None,bank_indices=range(4)):
 m=ch.code.m;nstate=1<<(m+1)
 if m>24:raise MemoryError('Exact joint exceeds the configured syndrome-state limit')
 masks=[]
 logical=set(map(int,ch.code.logical_x))
 for q,sup in enumerate(ch.code.column_checks):
  z=sum(1<<int(a) for a in sup)
  if q in logical:z|=1<<m
  masks.append(z)
 store=[]
 for k in bank_indices:
  t=time.monotonic()
  prob=np.zeros(nstate,np.float64);prob[0]=1.
  for q in range(ch.code.n):update(prob,masks[q],float(ch.singles[k][q]))
  for u,v in ch.banks[k]:update(prob,masks[u]^masks[v],float(ch.r))
  result=prob.reshape(2,1<<m).T
  if not abs(float(result.sum())-1)<1e-8:raise AssertionError('probabilities failed normalization')
  if out is not None:
   root=Path(out);root.mkdir(parents=True,exist_ok=True)
   path=root/f'd{ch.code.d}_bank{k}_{ch.digest[:12]}.npy'
   np.save(path,result.astype(np.float32))
   store.append(str(path))
  else:store.append(result.copy())
  print('EXACT BANK',ch.code.d,k,'time',round(time.monotonic()-t,2),'min/max',np.min(result),np.max(result),flush=True)
 return store

if __name__=='__main__':
 import argparse
 from surface import SurfaceCode
 from surface_run import SurfaceNoise
 a=argparse.ArgumentParser();a.add_argument('--d',type=int,default=5);a.add_argument('--p',type=float,default=.14);a.add_argument('--r',type=float,default=.13);a.add_argument('--out',required=True);a.add_argument('--banks',type=int,nargs='+',default=[0,1,2,3]);z=a.parse_args()
 c=SurfaceCode(z.d);ch=SurfaceNoise(c,z.p,z.r,swap_primary=True)
 compute(ch,z.out,z.banks)
