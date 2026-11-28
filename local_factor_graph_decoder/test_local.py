import numpy as np
from local import laws, checks, W, banks_for
from joint_local import solve, factor_bp, JointDecoder
from tile_bp import tile_message
from surface import SurfaceCode

def test_vectorized_syndrome():
 rng=np.random.default_rng(4)
 for d in [5,19,101]:
  c=SurfaceCode(d);x=rng.integers(0,2,(2,c.n),dtype=np.uint8)
  y=np.stack([np.bitwise_xor.reduce(x[:,q],axis=1) for q in c.check_vars],axis=1)
  assert np.array_equal(c.syndrome(x),y)

def test_local_law_and_alias():
 pairs,rates,P,J,H=laws(.08,.07,'sparse');assert np.allclose(P.sum(1),1);assert np.allclose(J.sum(1),rates)
 U=P@(((np.arange(P.shape[1])[:,None]>>np.arange(H.shape[0]))&1));assert np.allclose(U[0],U[1]);assert np.allclose(P[0],P[1]);assert not np.allclose(J[0],J[1])

def test_exact_factor_priors():
 _,_,tables,meta=solve(.08,.07,'sparse','none')
 for x in tables.values():assert np.allclose(x.sum(-1),1) and np.all(x>=0)
 assert meta['rare_common_gap']<1e-10 and meta['rare_reach']>.455

def test_joint_correction():
 c=SurfaceCode(5);rng=np.random.default_rng(3);e=rng.integers(0,2,c.n,dtype=np.uint8);s=c.syndrome(e)
 blocks=np.array([[0,1,5,6],[2,3,7,8],[10,11,15,16],[12,13,17,18]])
 _,_,t,_=solve(.08,.07,'sparse','none')
 for mode in (0,2):
  dec=JointDecoder(c,blocks,.08,12,mode);out=dec.one(s,t['sr'][0]);assert np.array_equal(c.syndrome(out),s)
