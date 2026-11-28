"""Source-only per-configuration optimal *model-regret* calibrated SR/KL training.

Variant distinguishes model-class optimized baseline from an invalid use of
approximate expert cross entropy as Bayes entropy. Reuses cached syndrome-valid
physical decoding features and identical test sequences for all objectives.
"""
import argparse,json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from scipy.special import expit,logsumexp
from scipy.optimize import minimize
from cached_gate import load_data
from mechanism_gate import calibrate,features,Gate,pred
from surface import SurfaceCode
from surface_run import SurfaceNoise,PI0,TEST,geometry,Adv,diver

def model_regret_baseline(feat,l2=0.0002):
 expert,post,y,g,_=feat
 n=len(y);out=[];optima=[]
 for k in range(4):
  ix=np.flatnonzero(g==k)
  e=expert[ix].astype(float);lp=post[ix].astype(float);labels=y[ix].astype(float)
  def fun(theta):
   z=lp+theta[None,:];z-=logsumexp(z,axis=1,keepdims=True)
   w=np.exp(z);pr=np.clip(np.sum(w*e,axis=1),1e-6,1-1e-6)
   risks=-(labels*np.log(pr)+(1-labels)*np.log1p(-pr))
   grad=(((pr-labels)/(pr*(1-pr)))[:,None]*w*(e-pr[:,None])).mean(0)
   return float(np.mean(risks)+l2*np.sum(theta*theta)),grad+2*l2*theta
  starts=[np.zeros(4),np.eye(4)[k]*4.,np.full(4,-1.)]
  sols=[minimize(fun,t,method='L-BFGS-B',jac=True,bounds=[(-8,8)]*4,options={'maxiter':140,'ftol':1e-10}) for t in starts]
  best=min(sols,key=lambda s:s.fun)
  theta=best.x;rr=float(fun(theta)[0]-l2*(theta@theta))
  assert rr <= fun(np.zeros(4))[0]+1e-5
  optima.append(theta.tolist());out.append(rr)
 return np.asarray(out),optima

class CorrectedAdv(Adv):
 def __init__(self,U,Q,rare_anchor=.455):
  super().__init__(U,Q,rare_anchor)
  # Actual maximum rare reach of the SR ambiguity set can EXCEED the
  # proportional anchor, so KL controls should match that *maximal* reach.
  for kind in ('sr','adj'):
   q=np.array([1.,0.,0.,0.]);old=self.radius[kind]
   con=[{'type':'eq','fun':lambda x:x.sum()-1},
        {'type':'ineq','fun':lambda x:old-diver(x,kind,U,Q)}]
   ans=minimize(lambda x:-x[0],PI0,bounds=[(0,1)]*4,constraints=con,
      method='SLSQP',options={'maxiter':150,'ftol':1e-10})
   self.radius[kind+'_max_rare']=float(ans.x[0])
  k=self.radius['sr_max_rare']
  # Minimum KL radius for achieving that rare prevalence by proportional redistribution.
  z=PI0.copy();z[0]=k;z[1:]*=(1-k)/(1-PI0[0])
  self.radius['kl_matched']=diver(z,'kl',U,Q)

def train_all(tr,va,adv,B,steps=130,seed=19,lr=.04):
 X=torch.as_tensor(tr[0]);P=torch.as_tensor(tr[1]);Y=torch.as_tensor(tr[2].astype(np.float32));g=tr[3]
 VX=torch.as_tensor(va[0]);VP=torch.as_tensor(va[1]);VY=torch.as_tensor(va[2].astype(np.float32));vg=va[3]
 ix=[torch.from_numpy(np.flatnonzero(g==k)) for k in range(4)]
 vi=[torch.from_numpy(np.flatnonzero(vg==k)) for k in range(4)]
 models={};records={}
 methods={'erm':('erm',False), 'kl':('kl',False),'kl_matched':('kl_matched',False),
   'sr_raw':('sr',False),'adj_raw':('adj',False),
   'kl_matched_regret':('kl_matched',True),'sr_regret':('sr',True),'adj_regret':('adj',True),
   'group_regret':('group',True)}
 for name,(type_,regret) in methods.items():
  torch.manual_seed(seed+77)
  model=Gate();opt=torch.optim.Adam(model.parameters(),lr=lr)
  best=float('inf');params=None;q=PI0.copy();trace=[]
  for it in range(steps):
   pred=model(P,X);ce=F.binary_cross_entropy(pred,Y,reduction='none')
   risks=torch.stack([ce[z].mean() for z in ix])
   if it%5==0:
    r=risks.detach().numpy()-(B if regret else 0)
    if type_=='group':
     q=np.zeros(4);q[int(np.argmax(r))]=1.
    else:q=adv.weights(r,type_)
   objective=torch.as_tensor(q,dtype=torch.float32)@risks
   opt.zero_grad();objective.backward();opt.step()
   if it%5==0 or it==steps-1:
    with torch.no_grad():
     val=model(VP,VX);vce=F.binary_cross_entropy(val,VY,reduction='none')
     vr=np.array([float(vce[ii].mean()) for ii in vi]);rr=vr-(B if regret else 0)
     vq=adv.weights(rr,type_) if type_!='group' else np.eye(4)[int(np.argmax(rr))]
     # Optimize the SAME method-specific SOURCE validation objective used for training.
     val_score=vq@rr
     if val_score<best:best=float(val_score);params=model.theta.detach().clone()
   if it%15==0:trace.append(dict(step=it,q=q.tolist(),R=risks.detach().numpy().tolist()))
  models[name]=params.numpy();records[name]=dict(theta=params.numpy().tolist(),source_validation_obj=best,trace=trace)
 return models,records

def main():
 a=argparse.ArgumentParser();a.add_argument('--dir',type=Path,required=True);a.add_argument('--d',type=int,required=True);a.add_argument('--seed',type=int,required=True)
 a.add_argument('--p',type=float,default=.08);a.add_argument('--r',type=float,default=.07);a.add_argument('--swap',action='store_true');a.add_argument('--steps',type=int,default=130)
 args=a.parse_args();torch.set_num_threads(1)
 c=SurfaceCode(args.d);ch=SurfaceNoise(c,args.p,args.r,swap_primary=args.swap)
 cal=load_data(args.dir/'calibration.npz');cc=[{k:cal[k][j] for k in cal} for j in range(4)]
 temps,scale,meta=calibrate(cc,c.n)
 tr=features(load_data(args.dir/'train.npz'),temps,scale,c.n)
 va=features(load_data(args.dir/'validation.npz'),temps,scale,c.n)
 test=features(load_data(args.dir/'test.npz'),temps,scale,c.n)
 B,thetas=model_regret_baseline(tr)
 U,Q=geometry(ch);adv=CorrectedAdv(U,Q)
 print('DISTANCE',args.d,'B_opt',B,'B_old',meta['source_calibration_ce'],'actual rare reach',adv.radius['sr_max_rare'],flush=True)
 models,records=train_all(tr,va,adv,B,args.steps,args.seed)
 outcomes={}
 for name,theta in models.items():outcomes[name]=float(np.mean((pred(theta,test[1],test[0])>=.5)!=test[2]))
 outcomes['BP_OSD0']=float(np.mean(test[4]!=test[2]))
 old=load_data(args.dir/'test.npz');e=old['energy'].reshape(-1,4,2)
 m=logsumexp(e+np.log(PI0)[None,:,None],axis=1)
 outcomes['source_mechanism_MAP']=float(np.mean((m[:,1]>m[:,0])!=test[2]))
 out=dict(d=args.d,seed=args.seed,p=args.p,r=args.r,source_model_optimum_CE=B.tolist(),old_approx_source_expert_CE=meta['source_calibration_ce'],
   kl_matched_actual_rare_reach=adv.radius['sr_max_rare'],methods=records,results=outcomes,test_decisions=len(test[2]))
 (args.dir/'REGRET_RESULT.json').write_text(json.dumps(out,indent=2))
 print('RESULT',args.d,{k:round(v*100,3) for k,v in outcomes.items()},flush=True)
if __name__=='__main__':main()
