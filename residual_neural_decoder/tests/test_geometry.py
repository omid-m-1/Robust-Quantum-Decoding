import numpy as np
from srdro.physics import study,all_tables,responses
from srdro.geometry import Geometry,InnerAdversary


def instance():
    s=study();tab,_=all_tables(s);u,q,_=responses(tab)
    return Geometry(u,q,np.asarray(s.pi0))


def test_gradients_against_central_differences():
    g=instance();x=np.array([.1,.6,.2,.1]);h=1e-6
    for method in ('kl_dro','sr_dro','sr_adj','sr_fto'):
        val,analytic=g.value_grad(x,method)
        assert val>=0
        for k in range(4):
            v=np.zeros(4);v[k]=h
            a=(g.value_grad(x+v,method)[0]-g.value_grad(x-v,method)[0])/(2*h)
            assert abs(a-analytic[k])<1e-5,(method,k,a,analytic[k])


def test_convex_adversarial_constraint_and_calibrated_reach():
    g=instance();a=InnerAdversary(g)
    assert abs(a.check_reach()[0]-.455)<2e-6
    tests=[np.array([.3,.5,.2,.1]),np.array([.1,.2,.9,.5]),np.array([1.,0.,0.,0.])]
    for risk in tests:
        for kind in a.METHODS:
            q=a.weights(risk,kind)
            assert np.isclose(q.sum(),1,atol=1e-8)
            assert min(q)>=-1e-8
            assert risk@q>=risk@g.pi0-1e-7
            if kind!='erm':
                div={'kl_sr_fto':'sr_fto','kl_excess':'kl_dro',
                     'sr_excess':'sr_dro','sr_adj_excess':'sr_adj',
                     'sr_fto_excess':'sr_fto','kl_wide_excess':'kl_dro'}.get(kind,kind)
                assert g.value_grad(q,div)[0]<=a.radii.get(kind,a.radii[div])+1e-7
    for kind in ('sr_dro','sr_fto','kl_dro'):
        assert abs(g.value_grad(g.pi0,kind)[0])<1e-13
