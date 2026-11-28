"""Full tile mixture prior: exact factor messages for a mixture of disjoint pair channels."""
import numpy as np, json, argparse, time
from scipy.optimize import minimize
from scipy.special import xlogy
from pathlib import Path
from local import W,checks,laws,banks_for,PI0,TEST,Decoder
from surface import SurfaceCode
from scalable import FastBP,forest_osd
from numba import njit

def solve(p,r,family,history,anchor=.455):
 pairs,rates,P,J,H=laws(p,r,family);ns=P.shape[1];banks=banks_for(family)
 states=((np.arange(1<<16)[:,None]>>np.arange(16))&1)
 phys=np.ones((4,len(states)));partner=np.full((4,16),-1,int);qpair=np.zeros((4,4));single=rates[:,:16].copy()
 for k,b in enumerate(banks):
  used=set();t=(p-r)/(1-2*r);pr=np.array([(1-r)*(1-t)**2+r*t*t,t*(1-t),t*(1-t),(1-r)*t*t+r*(1-t)**2]);qpair[k]=pr
  for i,j in b:
   partner[k,i]=j;partner[k,j]=i;used.update([i,j]);phys[k]*=pr[states[:,i]+2*states[:,j]]
  for i in set(range(16))-used:phys[k]*=np.where(states[:,i],p,1-p)
 assert np.allclose(phys.sum(1),1)
 # compress equal joint-probability vectors for exact entropy calculation
 _,ii,counts=np.unique(np.round(phys.T,16),axis=0,return_index=True,return_counts=True);phys=phys[:,ii];counts=counts.astype(float)
 A=P if history=='past' else np.ones((4,1));B=A[:,:,None]*phys[:,None,:];
 U=(P@(((np.arange(ns)[:,None]>>np.arange(H.shape[0]))&1).astype(float))).T
 x=PI0.copy();x[0]=anchor;x[1:]*=(1-anchor)/(1-PI0[0]);u0=U@PI0
 def div(w,kind):
  if kind=='kl':return float(np.sum(xlogy(w,np.maximum(w,1e-300)/PI0)))
  a=np.clip(U@w,1e-12,1-1e-12);b=np.clip(u0,1e-12,1-1e-12)
  return float(np.mean(xlogy(a,a/b)+xlogy(1-a,(1-a)/(1-b))))
 def opt(fun,kind,rad,jac=None):
  ans=minimize(fun,PI0.copy(),jac=jac,method='SLSQP',bounds=[(0,1)]*4,constraints=[{'type':'eq','fun':lambda w:w.sum()-1},{'type':'ineq','fun':lambda w:rad-div(w,kind)}],options={'maxiter':150,'ftol':1e-11})
  if not ans.success and (abs(ans.x.sum()-1)>1e-6 or div(ans.x,kind)>rad+1e-6):raise RuntimeError(str(ans))
  return np.maximum(ans.x,0)/np.maximum(ans.x,0).sum()
 sr=div(x,'sr');reach=opt(lambda w:-w[0],'sr',sr)[0];z=PI0.copy();z[0]=min(reach,1);z[1:]*=(1-z[0])/(1-PI0[0]);kl=div(z,'kl')
 def risk(w):
  q=np.einsum('k,kof->of',w,B)/np.maximum(w@A,1e-300)[:,None];return -np.einsum('kof,of,f->k',B,np.log(np.maximum(q,1e-300)),counts)/16
 base=np.array([risk(w)[k] for k,w in enumerate(np.eye(4))]);weights={'mechanism_fixed':np.eye(4)[1],'erm':PI0.copy()}
 for name,kind,rad,ex in [('kl','kl',.12,False),('kl_matched','kl',kl,False),('sr','sr',sr,False),('kl_excess','kl',kl,True),('sr_excess','sr',sr,True)]:
  b=base if ex else np.zeros(4);weights[name]=opt(lambda w:-w@(risk(w)-b),kind,rad,jac=lambda w:-(risk(w)-b))
 models={}
 for name,w in weights.items():
  q=A.T*w;q/=q.sum(1,keepdims=True);models[name]=q
 return pairs,partner,qpair,models,dict(U=U.tolist(),rank=int(np.linalg.matrix_rank(np.vstack([U,np.ones(4)]))),rare_common_gap=float(np.max(abs(U[:,0]-U[:,1]))),sr_radius=sr,kl_radius=kl,rare_reach=reach,weights={k:v.tolist() for k,v in weights.items()},local_group_entropy=base.tolist())

@njit(cache=True)
def tile_message(vmsg,tile,weights,partner,qpair,p):
 # Given incoming check messages, compute exact component likelihood and
 # physical bit posteriors, then marginalize latent tile regime.
 v=np.empty(16);a=np.empty(16);logw=np.empty(4);probs=np.zeros((4,16))
 for i in range(16):
  v[i]=max(-30.,min(30.,vmsg[tile[i]]));a[i]=1/(1+np.exp(v[i]))
 for k in range(4):
  l=np.log(max(weights[k],1e-300));pr=qpair[k]
  for i in range(16):
   j=partner[k,i]
   if j<i and j>=0:continue
   if j<0:
    m0=(1-a[i])*(1-p);m1=a[i]*p;z=m0+m1;probs[k,i]=m1/z;l+=np.log(z)
   else:
    m0=(1-a[i])*(1-a[j])*pr[0];m1=a[i]*(1-a[j])*pr[1];m2=(1-a[i])*a[j]*pr[2];m3=a[i]*a[j]*pr[3];z=m0+m1+m2+m3
    probs[k,i]=(m1+m3)/z;probs[k,j]=(m2+m3)/z;l+=np.log(z)
  logw[k]=l
 w=np.exp(logw-np.max(logw));w/=w.sum();out=np.zeros(16)
 for i in range(16):
  q=0.
  for k in range(4):q+=w[k]*probs[k,i]
  q=max(1e-14,min(1-1e-14,q));out[i]=np.log((1-q)/q)-v[i]
 return out

@njit(cache=True)
def bp(n,m,ec,ev,cp,ce,vp,ve,s,pri,tiles,weights,partner,qpair,p,iters):
 E=len(ec);q=np.zeros(E);rr=np.zeros(E);prior=pri.copy();post=prior.copy();hard=np.zeros(n,np.uint8);vmsg=np.zeros(n)
 for step in range(iters):
  for j in range(n):
   z=0.
   for i in range(vp[j],vp[j+1]):z+=rr[ve[i]]
   vmsg[j]=z
  for b in range(len(tiles)):
   a=tiles[b];ex=tile_message(vmsg,a,weights[b],partner,qpair,p)
   for u in range(16):prior[a[u]]=ex[u]
  for e in range(E):q[e]=prior[ev[e]]+vmsg[ev[e]]-rr[e]
  for a in range(m):
   for j in range(cp[a],cp[a+1]):
    ei=ce[j];sign=-1. if s[a] else 1.;mn=1e8
    for k in range(cp[a],cp[a+1]):
     ej=ce[k]
     if ej==ei:continue
     z=q[ej];sign*=(-1. if z<0 else 1.);mn=min(mn,abs(z))
    rr[ei]=.35*rr[ei]+.65*sign*mn*.78
  for j in range(n):
   z=prior[j]
   for i in range(vp[j],vp[j+1]):z+=rr[ve[i]]
   post[j]=z;hard[j]=z<0
  ok=True
  for a in range(m):
   parity=0
   for j in range(cp[a],cp[a+1]):parity^=hard[ev[ce[j]]]
   if parity!=s[a]:ok=False;break
  if ok:return hard,post,True
 return hard,post,False

def run(d,p,r,rt,family,history,n,seed,iters,output):
 start=time.monotonic();c=SurfaceCode(d);pairs,partner,qpair,models,meta=solve(p,r,family,history);_,target,_,_,_=laws(p,rt,family)
 tiles=np.array([[ (i+a)*d+j+b for a in range(W) for b in range(W)] for i in range(0,d-W+1,W) for j in range(0,d-W+1,W)],int);lookup={tuple(sorted(v)):i for i,v in enumerate(c.xchecks)};ci=np.array([[lookup[tuple(sorted(t[list(z)]))] for z in checks] for t in tiles]);base=Decoder(c,[],iters);fast=FastBP(c,np.full(c.n,p),iters);b=fast.bp;pri=fast.llr
 def dec(s,w):
  h,q,ok=bp(b.n,b.m,b.echeck,b.evar,b.cp,b.ce,b.vp,b.ve,s,pri,tiles,w,partner,qpair,p,iters)
  if not ok:h=forest_osd(h,q,s,fast.ends,b.m)
  return h
 dec(np.zeros(c.m,np.uint8),np.broadcast_to(PI0,(len(tiles),4)).copy());rng=np.random.default_rng(seed);failures={k:[] for k in ['BP_OSD0']+list(models)};mask=1<<np.arange(len(checks))
 for j in range(n):
  group=rng.choice(4,len(tiles),p=TEST);rr=target[group]
  def draw():
   h=(rng.random(rr.shape)<rr).astype(np.uint8);e=(rng.random(c.n)<p).astype(np.uint8);local=h[:,:W*W].copy()
   for z,(u,v) in enumerate(pairs):local[:,u]^=h[:,W*W+z];local[:,v]^=h[:,W*W+z]
   e[tiles]=local;return e,c.syndrome(e)
  _,past=draw();e,s=draw();y=int(c.logical_label(e));idx=past[ci]@mask if history=='past' else np.zeros(len(tiles),int)
  out=base.one(s,np.full(c.n,p));assert np.array_equal(c.syndrome(out),s);failures['BP_OSD0'].append(int(c.logical_label(out))!=y)
  for name,table in models.items():
   out=dec(s,table[idx]);assert np.array_equal(c.syndrome(out),s);failures[name].append(int(c.logical_label(out))!=y)
  if (j+1)%100==0:print(d,family,history,seed,j+1,round(time.monotonic()-start,1),flush=True)
 result=dict(d=d,p=p,r=r,rt=rt,family=family,history=history,seed=seed,n=n,iters=iters,tiles=len(tiles),metadata=meta,ler={k:float(np.mean(v)) for k,v in failures.items()},failures={k:list(map(int,v)) for k,v in failures.items()},seconds=time.monotonic()-start)
 output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(result,indent=2));print('RESULT',d,family,history,seed,result['ler'],flush=True)
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--d',type=int,required=True);a.add_argument('--p',type=float,default=.16);a.add_argument('--r',type=float,default=.15);a.add_argument('--rt',type=float,default=.159);a.add_argument('--family',default='full');a.add_argument('--history',default='past');a.add_argument('--n',type=int,default=100);a.add_argument('--seed',type=int,default=101);a.add_argument('--iters',type=int,default=12);a.add_argument('--out',type=Path,required=True);z=a.parse_args();run(z.d,z.p,z.r,z.rt,z.family,z.history,z.n,z.seed,z.iters,z.out)
