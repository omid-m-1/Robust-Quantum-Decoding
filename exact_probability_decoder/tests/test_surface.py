"""Physics parity, syndrome validity, source-only robust geometry and scale tests."""
import sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'source'))
from surface import SurfaceCode
from surface_run import SurfaceNoise,geometry,PI0,environments,TEST
from mechanism_bp import MechanismCode,MechanismDecoder
from bp_osd import BP_OSD0
from regret_fit import CorrectedAdv
from surface_run import diver


def test_rotated_surface_parameters_and_commutation():
 for d in (3,5,15,19):
  c=SurfaceCode(d)
  assert (c.n,c.m,c.k)==(d*d,(d*d-1)//2,1)
  assert c.hx is not None and np.all((c.hx@c.hz.T)%2==0)
  for _ in range(3):
   rng=np.random.default_rng(19+d)
   e=rng.integers(0,2,size=c.n,dtype=np.uint8)
   expected=(c.hx@e)%2
   assert np.array_equal(c.syndrome(e),expected)
   assert int(c.logical_label(e))==int(e[c.logical_x].sum()%2)


def test_code_101_real_parameters_and_syndrome():
 c=SurfaceCode(101)
 assert c.n==10201 and c.m==5100 and len(c.logical_x)==101
 rng=np.random.default_rng(777)
 e=rng.integers(0,2,size=c.n,dtype=np.uint8)
 s=c.syndrome(e)
 assert len(s)==5100 and set(np.unique(s))<=set([0,1])


def test_pure_z_pair_fault_marginals_and_syndrome_response():
 d=5;c=SurfaceCode(d);n=SurfaceNoise(c,p=.08,r=.07,swap_primary=True)
 assert len(set(map(len,n.banks)))==1
 for k,pairs in enumerate(n.banks):
  assert len({u for uv in pairs for u in uv})==2*len(pairs)
  for u in range(c.n):
   t=n.singles[k][u]
   actual=(1-n.r)*t+n.r*(1-t) if n.partner[k][u]>=0 else t
   assert abs(actual-n.p)<1e-12
  rng=np.random.default_rng(211+k)
  err=n.sample(np.full(11000,k),rng);syn=c.syndrome(err)
  assert np.max(abs(syn.mean(0)-n.U[:,k]))<.023
 U,Q=geometry(n)
 assert Q.shape[1:]==(4,4) and np.allclose(Q.sum(1),1,atol=1e-12)


def test_syndrome_valid_extended_fault_corrections():
 c=SurfaceCode(5);n=SurfaceNoise(c,p=.08,r=.07,swap_primary=True)
 ext=MechanismCode(c,n.banks[0],logical_constraint=True)
 rng=np.random.default_rng(85)
 for _ in range(12):
  z=rng.integers(0,2,size=ext.n,dtype=np.uint8)
  phys=ext.physical(z);exsy=ext.syndrome(z)
  assert np.array_equal(exsy[:-1],c.syndrome(phys))
  assert exsy[-1]==c.logical_label(phys)


def test_bp_osd0_and_logical_constrained_decoder():
 c=SurfaceCode(3);n=SurfaceNoise(c,p=.08,r=.07,swap_primary=True)
 rng=np.random.default_rng(12)
 e=n.sample(np.full(6,0),rng)
 bp=BP_OSD0(c,p=.08,iterations=10)
 dec=MechanismDecoder(c,n.banks[0],n.singles[0],n.r,iterations=10,logical_constraint=True)
 for ee in e:
  s=c.syndrome(ee);corr,_,_=bp.decode(s)
  assert np.array_equal(c.syndrome(corr),s)
  for bit in (0,1):
   cc,energy,_=dec.decode(np.r_[s,bit].astype(np.uint8))
   assert np.array_equal(c.syndrome(cc),s)
   assert c.logical_label(cc)==bit and np.isfinite(energy)


def test_corrected_adversary_feasibility_and_reach():
 c=SurfaceCode(5);n=SurfaceNoise(c,p=.08,r=.07,swap_primary=True)
 U,Q=geometry(n);adv=CorrectedAdv(U,Q)
 for name in ['sr','adj','kl_matched']:
  q=adv.weights(np.array([.40,.10,.24,.23]),name)
  assert abs(q.sum()-1)<1e-6 and min(q)>=-1e-7
  geometr='kl' if name.startswith('kl') else name
  assert diver(q,geometr,U,Q)<=adv.radius[name]+1e-5
 assert 0<adv.radius['sr_max_rare']<1
