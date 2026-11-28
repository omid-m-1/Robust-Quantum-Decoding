"""Stagewise, resumable physical-candidate generation and fair source-only robust training.

Each stage produces a deterministic file. For development screening the test results
are inspected openly; final validation should use untouched seeds and configurations.
"""
import argparse,json,time,hashlib
from pathlib import Path
import numpy as np
from surface import SurfaceCode
from surface_run import SurfaceNoise,geometry,Adv,PI0,TEST
from mechanism_gate import CandidateBank,draw_samples,calibrate,features,train_gates,pred


def save_data(p,z):
 p.parent.mkdir(parents=True,exist_ok=True)
 np.savez_compressed(p,energy=z['energy'],labels=z['labels'],groups=z['groups'],base=z['base'])

def load_data(p):
 with np.load(p) as f:return {k:f[k] for k in ('energy','labels','groups','base')}

def main():
 a=argparse.ArgumentParser();a.add_argument('--distance',type=int,required=True)
 a.add_argument('--seed',type=int,default=19);a.add_argument('--p',type=float,default=.08);a.add_argument('--r',type=float,default=.07)
 a.add_argument('--swap',action='store_true');a.add_argument('--density',type=float,default=.2)
 a.add_argument('--iters',type=int,default=12);a.add_argument('--calib-per',type=int,default=12)
 a.add_argument('--train-episodes',type=int,default=90);a.add_argument('--val-episodes',type=int,default=100)
 a.add_argument('--test-episodes',type=int,default=70);a.add_argument('--steps',type=int,default=45)
 a.add_argument('--part',choices=['calibration','train','validation','test','fit'],required=True)
 a.add_argument('--out',type=Path,required=True);args=a.parse_args()
 d=args.distance;seed=args.seed;root=args.out;root.mkdir(parents=True,exist_ok=True)
 c=SurfaceCode(d);noise=SurfaceNoise(c,args.p,args.r,swap_primary=args.swap,density=args.density)
 fname=root/('calibration.npz' if args.part=='calibration' else f'{args.part}.npz')
 if args.part=='fit':
  import torch
  torch.set_num_threads(1)
  cal=load_data(root/'calibration.npz')
  ch=[{k:cal[k][i] for k in cal} for i in range(4)]
  temps,scale,calinfo=calibrate(ch,c.n)
  tr=load_data(root/'train.npz');vl=load_data(root/'validation.npz');te=load_data(root/'test.npz')
  def ff(x):return features(x,temps,scale,c.n)
  Xt,Xv,Xte=ff(tr),ff(vl),ff(te)
  counts=[np.bincount(q[3],minlength=4) for q in (Xt,Xv)]
  print('FITTING',d,seed,'counts',counts,flush=True)
  if min(counts[0])<20 or min(counts[1])<10:raise RuntimeError('insufficient source environment examples')
  U,Q=geometry(noise);adv=Adv(U,Q)
  models,traces=train_gates(Xt,Xv,adv,np.array(calinfo['source_calibration_ce']),steps=args.steps,seed=seed)
  res=dict(d=d,seed=seed,p=args.p,r=args.r,swap=args.swap,density=args.density,physical_digest=noise.digest,
           source_count=counts[0].tolist(),validation_count=counts[1].tolist(),source_calibration=calinfo,
           rank_first=int(np.linalg.matrix_rank(np.vstack([U,np.ones((1,4))]))),
           rank_adj=int(np.linalg.matrix_rank(np.vstack([U,Q.reshape(-1,4),np.ones((1,4))]))),
           results={},models=traces,experiment_stage='exploratory')
  for method,theta in models.items():
   q=pred(theta,Xte[1],Xte[0]);res['results'][method]=float(np.mean((q>=.5)!=Xte[2]))
  res['results']['bp_osd0']=float(np.mean(Xte[4]!=Xte[2]))
  from scipy.special import logsumexp
  E=te['energy'].reshape(-1,4,2)
  score=logsumexp(E+np.log(PI0)[None,:,None],axis=1)
  res['results']['source_mechanism_MAP']=float(np.mean((score[:,1]>score[:,0])!=Xte[2]))
  res['test_decisions']=len(Xte[2]);res['train_decisions']=len(Xt[2])
  (root/'RESULT.json').write_text(json.dumps(res,indent=2))
  print('RESULT',d,seed,{k:round(v*100,3) for k,v in res['results'].items()},flush=True)
  return
 if fname.exists():
  print('REUSE',fname);return
 bank=CandidateBank(c,noise,iters=args.iters)
 t=time.monotonic()
 if args.part=='calibration':
  xs=[]
  for k in range(4):
   xs.append(draw_samples(noise,bank,args.calib_per,seed*400+71+k,np.eye(4)[k],0))
  merged={k:np.stack([x[k] for x in xs]) for k in xs[0]}
  save_data(fname,merged)
 elif args.part=='train':
  save_data(fname,draw_samples(noise,bank,args.train_episodes,seed*1000+13,PI0,.95))
 elif args.part=='validation':
  save_data(fname,draw_samples(noise,bank,args.val_episodes,seed*1000+29,PI0,.95))
 elif args.part=='test':
  save_data(fname,draw_samples(noise,bank,args.test_episodes,seed*1000+777,TEST,.98))
 print('SAVED',d,args.part,str(fname),'seconds',round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':main()
