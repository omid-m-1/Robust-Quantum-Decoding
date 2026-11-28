"""Configuration KL, first-order response and categorical adjacent-check geometry.

All constraints are convex because their response maps are affine. The inner
optimization is in four mixture probabilities, not neural-network parameters.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize,brentq
from scipy.special import logsumexp

EPS=1e-14

def _safe(a):
    return np.maximum(np.asarray(a,dtype=np.float64), EPS)

@dataclass
class Geometry:
    U: np.ndarray
    Q: np.ndarray
    pi0: np.ndarray
    lam: float = .5

    def __post_init__(self):
        self.U=np.asarray(self.U,dtype=np.float64)
        self.Q=np.asarray(self.Q,dtype=np.float64)
        self.pi0=np.asarray(self.pi0,dtype=np.float64)
        self.u0=self.U @ self.pi0
        self.q0=self.Q @ self.pi0
        if len(self.pi0)!=4 or not np.isclose(self.pi0.sum(),1):
            raise ValueError('Exactly four source configurations are required')

    def value_grad(self, pi, kind):
        """Divergence and analytic derivative with respect to mixture weights."""
        pi=np.asarray(pi,dtype=np.float64)
        if kind=='kl_dro':
            val=np.sum(np.where(pi>0,pi*np.log(_safe(pi)/self.pi0),0))
            grad=np.log(_safe(pi)/self.pi0)+1
            return float(val),grad
        u=np.clip(self.U @ pi,EPS,1-EPS)
        u0=np.clip(self.u0,EPS,1-EPS)
        ub=u*np.log(u/u0)+(1-u)*np.log((1-u)/(1-u0))
        first=float(np.mean(ub))
        first_grad=self.U.T @ (np.log(u/(1-u))-np.log(u0/(1-u0))) / len(u)
        if kind=='sr_dro': return first,first_grad
        if kind not in ('sr_adj','sr_fto','kl_sr_fto'):
            raise ValueError('Unsupported uncertainty geometry: '+kind)
        q=_safe(self.Q @ pi)
        q0=_safe(self.q0)
        second=float(np.mean(np.sum(q*np.log(q/q0),axis=1)))
        # The +1 derivative is necessary in full mixture coordinates; along
        # simplex tangents it is constant and therefore cancels.
        grad_pair=np.einsum('eck,ec->k',self.Q,np.log(q/q0)+1)/len(q)
        return (1-self.lam)*first+self.lam*second, (1-self.lam)*first_grad+self.lam*grad_pair


def _slsqp(fun, start, constraints, tol=1e-9, maxiter=200):
    return minimize(fun,np.asarray(start,float),method='SLSQP',jac=True,
                    bounds=[(0,1)]*len(start),constraints=constraints,
                    options={'ftol':tol,'maxiter':maxiter,'disp':False})

def _kl_ball_weights(losses, pi0, radius):
    """Exact KKT solution for a KL(q||pi0) simplex ball, O(K) per root iteration.

    Eliminates pathological SLSQP boundary iterations for large KL radii.
    """
    loss=np.asarray(losses,dtype=np.float64)
    pi0=np.asarray(pi0,dtype=np.float64)
    top=np.max(loss)
    scale=np.max(np.abs(loss-top))
    if scale<=1e-15 or radius<=0: return pi0.copy()
    # Shift and rescale: the linear maximizer is invariant to positive scaling.
    gain=(loss-top)/scale
    is_top=(gain >= -1e-13)
    q_inf=np.zeros_like(pi0)
    q_inf[is_top]=pi0[is_top]/pi0[is_top].sum()
    terminal=-np.log(pi0[is_top].sum())
    if radius>=terminal-1e-11: return q_inf
    lp=np.log(pi0)
    def dual(beta, return_weights=False):
        logits=lp+beta*gain
        z=logsumexp(logits)
        q=np.exp(logits-z)
        if return_weights: return q
        return float(beta*(q@gain)-z)
    hi=1.
    while dual(hi)<radius and hi<1e12: hi*=2
    if hi>=1e12 and dual(hi)<radius-1e-10:
        raise RuntimeError('KL ball dual root unresolved; check risk conditioning')
    beta=brentq(lambda beta:dual(beta)-radius,0,hi,xtol=1e-12)
    return dual(beta,True)

class InnerAdversary:
    """Convex risk maximization with analytic derivatives and source-only radii."""
    METHODS=('erm','kl_dro','sr_dro','sr_adj','sr_fto','kl_sr_fto',
             'kl_excess','sr_excess','sr_adj_excess','sr_fto_excess','kl_wide_excess')

    def __init__(self, geometry, anchor_rare=.45, rare_reach=.455, radius_scale=1., excess_entropy=None):
        self.g=geometry
        self.excess_entropy=(None if excess_entropy is None else np.asarray(excess_entropy,dtype=float))
        self.pi0=geometry.pi0
        self.rare_reach=float(rare_reach)
        if not (self.pi0[0]<anchor_rare<rare_reach<1):
            raise ValueError('Require source rare mass < anchor rare mass < matched rare reach < 1')
        self.anchor=self.pi0.copy()
        self.anchor[0]=anchor_rare
        self.anchor[1:]*=(1-anchor_rare)/(1-self.pi0[0])
        self.radii={k:geometry.value_grad(self.anchor,k)[0]*radius_scale
                    for k in ('kl_dro','sr_dro','sr_adj')}
        # SR-FTO uses a radius calibrated to maximum *allowed* rare-state
        # mass, by minimizing its adjacent-response discrepancy at fixed mass.
        self.radii['sr_fto']=self.radius_for_reach('sr_fto',rare_reach)*radius_scale
        self.radii['kl_sr_fto']=self.radii['sr_fto']
        # Separate KL cap: slightly looser than KL at the reach anchor, so
        # the cap is not an accidental redefinition of the primary method.
        cap=self.pi0.copy();cap[0]=min(.60,rare_reach+.145)
        cap[1:]*=(1-cap[0])/(1-self.pi0[0])
        self.kl_cap=geometry.value_grad(cap,'kl_dro')[0]
        # Fair KL comparator: same maximum probability of regime 0 as first-order SR-DRO.
        sr_rare=float(self.weights(np.array([1.,0.,0.,0.]),'sr_dro')[0])
        self.radii['kl_wide_excess']=self.radius_for_reach('kl_dro',sr_rare)

    def radius_for_reach(self,kind,mass):
        """Minimum response discrepancy among configurations with pi[0]=mass."""
        start=self.pi0.copy();start[0]=mass
        start[1:]*=(1-mass)/(1-self.pi0[0])
        cons=[{'type':'eq','fun':lambda x:float(x.sum()-1),
               'jac':lambda x:np.ones_like(x)},
              {'type':'eq','fun':lambda x:float(x[0]-mass),
               'jac':lambda x:np.array([1.,0.,0.,0.])}]
        ans=_slsqp(lambda x:self.g.value_grad(x,kind),start,cons,tol=1e-12)
        if not ans.success and (abs(sum(ans.x)-1)>1e-7 or abs(ans.x[0]-mass)>1e-7):
            raise RuntimeError('Radius calibration failed: '+str(ans.message))
        if abs(ans.x[0]-mass)>1e-6: raise RuntimeError('Rare-state mass not calibrated')
        return self.g.value_grad(ans.x,kind)[0]

    def weights(self, losses,kind,previous=None):
        if kind=='erm':return self.pi0.copy()
        if kind not in self.METHODS:raise ValueError(kind)
        losses=np.asarray(losses,dtype=np.float64)
        if losses.shape != (4,) or not np.isfinite(losses).all():
            raise ValueError('Four finite configuration losses required')
        div_kind={'kl_excess':'kl_dro','sr_excess':'sr_dro',
                  'sr_adj_excess':'sr_adj','sr_fto_excess':'sr_fto',
                  'kl_wide_excess':'kl_dro','kl_sr_fto':'sr_fto'}.get(kind,kind)
        radius=self.radii[div_kind] if kind!='kl_wide_excess' else self.radii[kind]
        if div_kind=='kl_dro':
            return _kl_ball_weights(losses,self.pi0,radius)
        cons=[{'type':'eq','fun':lambda x:float(x.sum()-1),
               'jac':lambda x:np.ones_like(x)},
              {'type':'ineq','fun':lambda x:radius-self.g.value_grad(x,div_kind)[0],
               'jac':lambda x:-self.g.value_grad(x,div_kind)[1]}]
        if kind=='kl_sr_fto':
            cons.append({'type':'ineq',
                         'fun':lambda x:self.kl_cap-self.g.value_grad(x,'kl_dro')[0],
                         'jac':lambda x:-self.g.value_grad(x,'kl_dro')[1]})
        starts=[self.pi0]
        if previous is not None:starts.append(previous)
        best=None
        for start in starts:
            ans=_slsqp(lambda x:(-float(losses@x),-losses),start,cons)
            q=np.asarray(ans.x)
            feasible=(np.all(q>=-2e-7) and abs(q.sum()-1)<2e-7 and
                      self.g.value_grad(q,div_kind)[0] <= radius+1e-7)
            if kind=='kl_sr_fto':
                feasible &= self.g.value_grad(q,'kl_dro')[0]<=self.kl_cap+1e-7
            if feasible and (best is None or losses@q>losses@best):best=q.copy()
        if best is None:
            raise RuntimeError(f'Inner maximization for {kind} failed. Check radius and loss vector')
        return np.maximum(best,0)/np.maximum(best,0).sum()

    def check_reach(self,kind='sr_fto'):
        q=self.weights(np.array([1.,0.,0.,0.]),kind)
        return float(q[0]),q

    def metadata(self):
        return {'pi0':self.pi0.tolist(),'excess_entropy':None if self.excess_entropy is None else self.excess_entropy.tolist(),'radii':{k:float(v) for k,v in self.radii.items()},
                'radius_anchor':self.anchor.tolist(),'rare_reach_target':self.rare_reach,
                'sr_fto_reach_observed':self.check_reach()[0],
                'kl_cap':float(self.kl_cap)}
