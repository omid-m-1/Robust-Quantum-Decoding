"""Correlated-mechanism constrained logical-MAP experts plus SR/KL robust gating.

Scalable *approximate* class energies from BP+OSD0 constrained to each
logical sector. No exact conditional syndrome table, no target labels/priors
in source training, and identical expert features for all objectives.
"""
import argparse,json,time,hashlib
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from scipy.special import expit,logsumexp,softmax
from surface import SurfaceCode
from surface_run import SurfaceNoise,Adv,geometry,PI0,TEST,environments
from bp_osd import BP_OSD0
from mechanism_bp import MechanismDecoder

class CandidateBank:
 def __init__(self,code,noise,iters=20):
  self.code=code;self.noise=noise
  self.klass=[MechanismDecoder(code,noise.banks[k],noise.singles[k],noise.r,iters,logical_constraint=True) for k in range(4)]
  self.base=BP_OSD0(code,noise.p,iterations=iters)
 def estimate(self,syndromes):
  ss=np.asarray(syndromes,np.uint8);N=len(ss)
  logenergies=np.zeros((N,4,2),np.float32)
  base=np.zeros(N,np.uint8)
  for i,s in enumerate(ss):
   bx,_,_=self.base.decode(s);base[i]=self.code.logical_label(bx)
   for k,dec in enumerate(self.klass):
    for bit in (0,1):
     e,energy,_=dec.decode(np.r_[s,bit].astype(np.uint8))
     logenergies[i,k,bit]=-energy
  return logenergies,base

def draw_samples(ch,bank,n,seed,pi=PI0,alpha=.95,rounds=14):
 rng=np.random.default_rng(seed)
 regimes=environments(rng,n,pi,alpha,rounds)
 faults=ch.sample(regimes.ravel(),rng)
 s=ch.code.syndrome(faults)
 y=ch.code.logical_label(faults)
 energies,base=bank.estimate(s)
 return dict(energy=energies.reshape(n,rounds,4,2),base=base.reshape(n,rounds),
             labels=y.reshape(n,rounds),groups=regimes)

def merge_samples(samples):
 return {name:np.concatenate([z[name] for z in samples],axis=0) for name in ('energy','base','labels','groups')}

def make_calibration(ch,bank,seed,n_per=200):
 # Four separate source-configuration validation sets, no target environments.
 chunks=[]
 for k in range(4):
  chunks.append(draw_samples(ch,bank,n_per,seed*400+71+k,np.eye(4)[k],alpha=0))
 return chunks

def calibrate(chunks,nqubits):
 # Source-only fit two nuisance temperatures: class confidence and emission likelihood.
 per_exp=[];Y=[];K=[];P=[]
 for k,z in enumerate(chunks):
  e=z['energy'].reshape(-1,4,2)
  per_exp.append(e);Y.append(z['labels'].reshape(-1));K.append(np.full(len(e),k));P.append(z['energy'].shape[1])
 E=np.concatenate(per_exp);y=np.concatenate(Y);g=np.concatenate(K)
 taus=np.array([.08,.12,.18,.25,.35,.5,.7,1.,1.5,2.])
 temp=[];baseline_ce=[]
 for k in range(4):
  delta=E[g==k,k,1]-E[g==k,k,0]
  prob=np.maximum(1e-8,np.minimum(1-1e-8,expit(delta[:,None]*taus[None,:])))
  ce=-(y[g==k,None]*np.log(prob)+(1-y[g==k,None])*np.log1p(-prob)).mean(axis=0)
  idx=np.argmin(ce);temp.append(float(taus[idx]));baseline_ce.append(float(ce[idx]))
 # Scaled max-logem gives physically informed but unnormalized approximation to P(s|k).
 # Fit discriminative calibration on independent source groups; source expert labels alone.
 scores=logsumexp(E,axis=2)/nqubits
 grids=[0.,.1,.3,.5,1.,2.,4.,8.,12.,20.,40.]
 val=[]
 for scale in grids:
  logits=scores*scale; logits=logits-logsumexp(logits,axis=1,keepdims=True)
  val.append(-np.mean(logits[np.arange(len(g)),g]))
 scale=grids[int(np.argmin(val))]
 return np.array(temp),float(scale),dict(source_class_temps=temp,source_calibration_ce=baseline_ce,source_emission_scale=scale,
                                        source_env_ce=float(min(val)),source_counts=np.bincount(g,minlength=4).tolist())

def transform(e,temps,scale,prior=PI0,alpha=.95):
 n,t,_,_=e.shape
 delta=e[:,:,:,1]-e[:,:,:,0]
 per_prob=expit(delta*temps[None,None,:]).astype(np.float32)
 emission=logsumexp(e,axis=3)/e.shape[2] # denominator 4? should be nqubits via scale prepared below
 # Correct scaling: fit scale on /nqubits; passed scale already corresponds to scores/nqubits
 # Store nqubits separately to avoid test dependence.
 return per_prob,emission

def features(samples,temps,scale,nqubits):
 E=samples['energy'].astype(np.float64)
 n,t=E.shape[:2]
 experts=expit((E[:,:,:,1]-E[:,:,:,0])*temps[None,None,:]).reshape(-1,4)
 em=(logsumexp(E,axis=3)/nqubits)*scale
 P=alpha_transition(PI0,.95)
 post=np.empty((n,t,4),np.float32)
 prior=np.broadcast_to(PI0,(n,4)).copy()
 for j in range(t):
  if j:prior=prior@P
  x=np.log(np.maximum(prior,1e-30))+em[:,j,:]
  x-=logsumexp(x,axis=1,keepdims=True)
  prior=np.exp(x);post[:,j,:]=prior
 return experts.astype(np.float32),np.log(np.maximum(post.reshape(-1,4),1e-12)).astype(np.float32),samples['labels'].reshape(-1),samples['groups'].reshape(-1),samples['base'].reshape(-1)

def alpha_transition(pi,alpha):return alpha*np.eye(4)+(1-alpha)*np.array(pi)[None,:]

def pred(theta,xpost,expert):
 logw=xpost+theta[None,:];logw-=logsumexp(logw,axis=1,keepdims=True)
 w=np.exp(logw);return np.sum(w*expert,axis=1)

class Gate(torch.nn.Module):
 def __init__(self):super().__init__();self.theta=torch.nn.Parameter(torch.zeros(4))
 def forward(self,post,ex):
  w=torch.softmax(post+self.theta[None,:],dim=1)
  return (w*ex).sum(1).clamp(1e-5,1-1e-5)

def train_gates(tr,val,adv,B,steps=100,seed=31):
 X=torch.from_numpy(tr[0]);P=torch.from_numpy(tr[1]);Y=torch.from_numpy(tr[2].astype(np.float32));G=tr[3]
 VX=torch.from_numpy(val[0]);VP=torch.from_numpy(val[1]);VY=torch.from_numpy(val[2].astype(np.float32));VG=val[3]
 tridx=[torch.from_numpy(np.flatnonzero(G==k)) for k in range(4)]
 vaidx=[torch.from_numpy(np.flatnonzero(VG==k)) for k in range(4)]
 assert min(len(x) for x in tridx)>20 and min(len(x) for x in vaidx)>10
 models={};traces={}
 for method in ('erm','kl','kl_matched','sr','adj','kl_excess','kl_matched_excess'):
  torch.manual_seed(seed+33)
  g=Gate();opt=torch.optim.Adam(g.parameters(),lr=.035)
  q=PI0.copy();best=float('inf');theta=None;trace=[]
  useB=method.endswith('_excess') or method in ('sr','adj')
  key=method[:-7] if method.endswith('_excess') else method
  for it in range(steps):
   prob=g(P,X);loss=F.binary_cross_entropy(prob,Y,reduction='none')
   risk=torch.stack([loss[ii].mean() for ii in tridx])
   if it%5==0:
    raw=risk.detach().numpy()-B if useB else risk.detach().numpy()
    q=adv.weights(raw,key)
   obj=torch.tensor(q,dtype=torch.float32)@risk
   opt.zero_grad();obj.backward();opt.step()
   if it%5==0 or it==steps-1:
    with torch.no_grad():
     vp=g(VP,VX);vloss=F.binary_cross_entropy(vp,VY,reduction='none')
     v_r=np.array([float(vloss[ii].mean()) for ii in vaidx])
     v_q=adv.weights(v_r-B if useB else v_r,key)
     sc=float(v_q@(v_r-B if useB else v_r))
     if sc<best:best=sc;theta=g.theta.detach().clone()
   if it%15==0:trace.append(dict(step=it,q=q.tolist(),risk=risk.detach().numpy().tolist()))
  models[method]=theta.numpy();traces[method]=dict(trace=trace,source_val_obj=best,theta=models[method].tolist())
 return models,traces

def experiment(d,seed,p,r,swap=True,train_episodes=230,val_episodes=120,test_episodes=300,calib_per=80,iters=20,steps=100,density=.20):
 t=time.monotonic();torch.set_num_threads(1)
 def tick(tag):
  print("STAGE",d,seed,tag,round(time.monotonic()-t,2),flush=True) if d>=15 else None
 code=SurfaceCode(d);ch=SurfaceNoise(code,p,r,density=density,swap_primary=swap)
 bank=CandidateBank(code,ch,iters=iters);tick("bank_ready")
 calibration=make_calibration(ch,bank,seed,n_per=calib_per)
 temps,scale,calib_report=calibrate(calibration,code.n);tick("calibration_complete")
 tr=merge_samples([draw_samples(ch,bank,train_episodes,seed*1000+13,PI0,.95)]+
   [draw_samples(ch,bank,20,seed*1000+110+k,np.eye(4)[k],0) for k in range(4)]);tick("train_source_generated")
 # Independent *source-only* per-regime validation; no deployment condition.
 vl=merge_samples([draw_samples(ch,bank,max(15,val_episodes//4),seed*1000+290+k,np.eye(4)[k],0) for k in range(4)]);tick("validation_source_generated")
 test=draw_samples(ch,bank,test_episodes,seed*1000+777,TEST,.98);tick("test_generated")
 # ensure rare group source validation enough. If not, add independent source-configuration val segments.
 def trans(z):return features(z,temps,scale,code.n)
 Xtr=trans(tr);Xvl=trans(vl);Xte=trans(test)
 n_tr=np.bincount(Xtr[3],minlength=4);n_vl=np.bincount(Xvl[3],minlength=4)
 if min(n_tr)<20 or min(n_vl)<10:raise RuntimeError('insufficient rare source training/validation samples')
 B=np.array(calib_report['source_calibration_ce'])
 U,Q=geometry(ch);adv=Adv(U,Q)
 models,traces=train_gates(Xtr,Xvl,adv,B,steps=steps,seed=seed);tick("gating_complete")
 test_results={}
 for m,theta in models.items():
  prob=pred(theta,Xte[1],Xte[0]);labels=Xte[2]
  test_results[m]=dict(ler=float(np.mean((prob>=.5)!=labels)),n=len(labels),flip_frac=float(np.mean(prob>=.5)))
 # other baselines from same exact sample streams
 labels=Xte[2];test_results['bp_osd0']=dict(ler=float(np.mean(Xte[4]!=labels)),n=len(labels))
 # choose class of lowest mechanism energy under source-mixture physical model (no target)
 E=test['energy'].reshape(-1,4,2)
 score=logsumexp(E+np.log(PI0)[None,:,None],axis=1)
 test_results['source_physical_MAP_mechanism']=dict(ler=float(np.mean(score[:,1]>score[:,0] !=labels)) if False else float(np.mean((score[:,1]>score[:,0])!=labels)),n=len(labels))
 t_out=dict(d=d,seed=seed,p=p,r=r,swap=swap,density=density,physical_digest=ch.digest,
  calibration=calib_report,train_group_counts=n_tr.tolist(),val_group_counts=n_vl.tolist(),
  n_test=len(labels),ranks=dict(single=int(np.linalg.matrix_rank(np.vstack([U,np.ones((1,4))]))),adj=int(np.linalg.matrix_rank(np.vstack([U,Q.reshape(-1,4),np.ones((1,4))])))),
  models=traces,results=test_results,time_sec=round(time.monotonic()-t,3))
 return t_out

def main():
 a=argparse.ArgumentParser();a.add_argument('--distances',nargs='+',type=int,default=[3,5]);a.add_argument('--seeds',nargs='+',type=int,default=[19,31]);a.add_argument('--p',type=float,default=.10);a.add_argument('--r',type=float,default=.09);a.add_argument('--swap',action='store_true');a.add_argument('--train-episodes',type=int,default=230);a.add_argument('--val-episodes',type=int,default=120);a.add_argument('--test-episodes',type=int,default=300);a.add_argument('--calib-per',type=int,default=80);a.add_argument('--iters',type=int,default=20);a.add_argument('--steps',type=int,default=100);a.add_argument('--workers',type=int,default=2);a.add_argument('--out',required=True)
 args=a.parse_args();pth=Path(args.out);pth.mkdir(parents=True,exist_ok=True)
 jobs=[(d,s,args.p,args.r,args.swap,args.train_episodes,args.val_episodes,args.test_episodes,args.calib_per,args.iters,args.steps) for d in args.distances for s in args.seeds]
 from concurrent.futures import ProcessPoolExecutor
 if args.workers==1:results=map(lambda z:experiment(*z),jobs)
 else:
  pool=ProcessPoolExecutor(max_workers=args.workers)
  results=pool.map(_worker,jobs)
 for job,r in zip(jobs,results):
  (pth/f'd{job[0]}_seed{job[1]}.json').write_text(json.dumps(r,indent=2))
  print('DONE',job[:2],{k:round(100*v['ler'],3) for k,v in r['results'].items()},'calib',r['calibration'],'seconds',r['time_sec'],flush=True)
 if args.workers!=1:pool.shutdown(wait=True)

def _worker(job):return experiment(*job)
if __name__=='__main__':main()
