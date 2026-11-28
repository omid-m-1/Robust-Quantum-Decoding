"""From-scratch, *exact source-physics* surface-code decoder for d3/d5.

Pure-Z rotated surface code; every training, validation and deployment label is
computed from fresh physical faults and stabilizers. Four source regimes,
source-only exact likelihoods P_k(syndrome,logical), source HMM inference,
identical 4-parameter gate for ERM/KL/KL-reach/SR/SR-excess/adjacent controls.
No target labels, target priors or test persistence in models or selection.

The topology is physically screened using a stated target-shift HYPOTHESIS.
This is development selection; new seeds are not independent noise topologies.
The selected physical configurations are provided as explicit input data.
"""
import argparse,json,time,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np,torch
from scipy.special import logsumexp,expit
from surface import SurfaceCode
from surface_run import environments,PI0,TEST,geometry
from screen_physical_banks import SpecChannel
from exact_physics import exact_joint,metrics
from graph_mwpm import GraphMWPM
from regret_fit import CorrectedAdv,train_all

METHODS=['erm','kl','kl_matched','sr_raw','adj_raw','kl_matched_regret','sr_regret','adj_regret','group_regret']

def simulate(ch,n,seed,pi=PI0,alpha=.95,rounds=14):
 rng=np.random.default_rng(seed)
 g=environments(rng,n,pi,alpha,rounds)
 e=ch.sample(g.reshape(-1),rng)
 s=ch.code.syndrome(e)
 y=ch.code.logical_label(e)
 return s.reshape(n,rounds,ch.code.m),y.reshape(n,rounds),g

def to_features(syn,labels,groups,tables,history=8):
 N,T,M=syn.shape;K=tables.shape[0]
 # Little-endian packed syndrome; safe because this implementation refuses d>5.
 codes=(syn.astype(np.int64)*(1<<np.arange(M,dtype=np.int64))[None,None,:]).sum(2)
 laws=tables.sum(2)
 probs=np.clip(tables[:,:,1]/np.maximum(laws,1e-300),1e-8,1-1e-8)
 experts=probs[:,codes].transpose(1,2,0).reshape(-1,K).astype(np.float32)
 emit=np.maximum(laws[:,codes].transpose(1,2,0),1e-300)
 trans=.95*np.eye(K)+.05*PI0[None,:]
 historylog=np.empty((N,T,K),np.float32)
 for j in range(T):
  start=max(0,j-history+1)
  posterior=np.broadcast_to(PI0,(N,K)).copy()
  for tau in range(start,j+1):
   if tau>start:posterior=posterior@trans
   posterior*=emit[:,tau]
   posterior/=np.maximum(posterior.sum(axis=1,keepdims=True),1e-300)
  historylog[:,j]=np.log(np.maximum(posterior,1e-30))
 return experts,historylog.reshape(-1,K),labels.reshape(-1),groups.reshape(-1),np.zeros(N*T,np.uint8)

def merge(lists):return tuple(np.concatenate([a[i] for a in lists],axis=0) for i in range(5))

def run_one(setting,seed,train_episodes,validation_episodes,test_episodes,steps,physics_r_targets):
 ts=time.monotonic();torch.set_num_threads(1)
 d,p,r=setting['d'],setting['p'],setting['r']
 code=SurfaceCode(d);noise=SpecChannel(code,setting['banks'],p,r)
 assert setting['physical_SHA256']==noise.digest,'Source physical topology unexpectedly changed'
 tables=exact_joint(noise)
 U,Q=geometry(noise);adv=CorrectedAdv(U,Q)
 # Exact conditional source entropy per regime, independent of any tests.
 denom=np.maximum(tables.sum(axis=2),1e-300)
 B=-np.sum(tables*np.log(np.maximum(tables/denom[:,:,None],1e-300)),axis=(1,2))
 # A fresh real Markov source mixture plus independent balanced source-only examples.
 samples=[to_features(*simulate(noise,train_episodes,seed*200+1,PI0,.95),tables)]
 for k in range(4):samples.append(to_features(*simulate(noise,max(80,train_episodes//6),seed*200+21+k,np.eye(4)[k],0),tables))
 tr=merge(samples)
 valid=merge([to_features(*simulate(noise,max(80,validation_episodes//4),seed*200+81+k,np.eye(4)[k],0),tables) for k in range(4)])
 models,traces=train_all(tr,valid,adv,B,steps=steps,seed=seed)
 matcher=GraphMWPM(code,p)
 out=dict(d=d,seed=seed,p_source=p,r_source=r,source_phys_sha256=noise.digest,
          source_exact_B=B.tolist(),headroom=metrics(noise),source_calibration='exact mechanism convolution',
          source_group_counts=np.bincount(tr[3],minlength=4).tolist(),source_val_counts=np.bincount(valid[3],minlength=4).tolist(),
          train_episodes=train_episodes,validation_episodes=validation_episodes,test_episodes=test_episodes,steps=steps,
          models={k:{'theta':v.tolist(),'source_val_obj':traces[k]['source_validation_obj']} for k,v in models.items()},
          deployment={},source_control={})
 for test_r in physics_r_targets:
  deployment=SpecChannel(code,setting['banks'],p,test_r)
  s,y,g=simulate(deployment,test_episodes,seed*200+137,TEST,.98)
  ft=to_features(s,y,g,tables)
  syndrome=s.reshape(-1,code.m)
  mw=matcher.predict(syndrome)
  y_true=y.reshape(-1)
  res={'n':len(y_true),'test_r':test_r,'true_mwpm':float(np.mean(mw!=y_true)),
       'test_phys_sha256':deployment.digest,'rare_group_count':int((g==0).sum())}
  from mechanism_gate import pred
  for method,theta in models.items():res[method]=float(np.mean((pred(theta,ft[1],ft[0])>=.5)!=y_true))
  out['deployment'][f'r_{test_r:.4f}']=res
 so,yo,go=simulate(noise,max(100,test_episodes//2),seed*200+199,PI0,.95)
 ff=to_features(so,yo,go,tables)
 from mechanism_gate import pred
 out['source_control']={k:float(np.mean((pred(theta,ff[1],ff[0])>=.5)!=ff[2])) for k,theta in models.items()}
 out['source_control']['true_mwpm']=float(np.mean(matcher.predict(so.reshape(-1,code.m))!=yo.reshape(-1)))
 out['seconds']=round(time.monotonic()-ts,2)
 return out

def _job(z):return run_one(*z)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config','--screen-json',dest='screen_json',required=True);ap.add_argument('--indices',nargs='+',type=int,default=[0]);ap.add_argument('--seeds',nargs='+',type=int,default=[13,29]);ap.add_argument('--train-episodes',type=int,default=2400);ap.add_argument('--validation-episodes',type=int,default=600);ap.add_argument('--test-episodes',type=int,default=1000);ap.add_argument('--steps',type=int,default=125);ap.add_argument('--test-r',nargs='+',type=float,default=[.13,.139]);ap.add_argument('--workers',type=int,default=3);ap.add_argument('--out',required=True)
 a=ap.parse_args();folder=Path(a.out);folder.mkdir(parents=True,exist_ok=True)
 source=json.loads(Path(a.screen_json).read_text())
 jobs=[]
 for group in source:
  variants=group.get('top',[group])
  if not variants:continue
  for idx in a.indices:
   if idx>=len(variants):continue
   setting={**variants[idx],**{k:group[k] for k in ['d','p','r']}}
   for seed in a.seeds:
    file=folder/f'd{setting["d"]}_rank{idx}_seed{seed}.json'
    if not file.exists():jobs.append((setting,seed,a.train_episodes,a.validation_episodes,a.test_episodes,a.steps,a.test_r,idx))
 if a.workers==1:out=map(lambda z:_job(z[:-1]),jobs)
 else:
  pool=ProcessPoolExecutor(max_workers=a.workers);out=pool.map(_job,[z[:-1] for z in jobs])
 try:
  for z,result in zip(jobs,out):
   file=folder/f'd{result["d"]}_rank{z[-1]}_seed{result["seed"]}.json'
   file.write_text(json.dumps(result,indent=2))
   print('DONE',result['d'],'rank',z[-1],'seed',result['seed'],'seconds',result['seconds'],{k:{m:round(100*v,3) for m,v in value.items() if m in ('true_mwpm','erm','kl','kl_matched','sr_raw','adj_raw','kl_matched_regret','sr_regret')} for k,value in result['deployment'].items()},flush=True)
 finally:
  if a.workers!=1:pool.shutdown(wait=True)
if __name__=='__main__':main()
