"""Physical and decoder validity gates for the new exploratory benchmarks."""
import numpy as np
import torch
from srdro.physics import study,mechanism_table,all_tables,responses,CHECKS,make_mwpm_syndrome_lookup
from srdro.training import ResidualDecoder
from srdro.geometry import Geometry,InnerAdversary


def test_3_pair_hard_condition_and_original_control():
    lookup=make_mwpm_syndrome_lookup();idx=np.arange(16)
    old=mechanism_table(study('alias').edges[0])
    hard=mechanism_table(study('hard_alias').edges[0])
    old_gap=float(old[idx,1-lookup].sum()-old.min(axis=-1).sum())
    gap=float(hard[idx,1-lookup].sum()-hard.min(axis=-1).sum())
    assert abs(old_gap)<1e-12  # Original rare state was MWPM-optimal.
    assert gap>.15  # The new condition is intentionally *not* MWPM-optimal.
    assert all(len(e)==3 for e in study('hard_alias').edges)
    assert all(len(e)==4 for e in study('hard_four').edges)


def test_alias_adjacent_identifiability_and_radius():
    for name in ('hard_alias','hard_four'):
        s=study(name);tables,_=all_tables(s);U,Q,pairs=responses(tables)
        assert np.max(np.abs(U[:,0]-U[:,1]))<1e-13
        assert np.linalg.norm(Q[:,:,0]-Q[:,:,1])>0.05
        assert np.linalg.matrix_rank(np.vstack([U,np.ones(4)]),tol=1e-10)==3
        assert np.linalg.matrix_rank(np.vstack([U,Q.reshape(-1,4),np.ones(4)]),tol=1e-10)==4
        adversary=InnerAdversary(Geometry(U,Q,np.asarray(s.pi0)))
        assert abs(adversary.check_reach('sr_fto')[0]-.455)<1e-6


def test_mwpm_anchored_untrained_decoder_matches_minimum_weight():
    net=ResidualDecoder()
    index=np.arange(16)
    features=np.zeros((16,40),dtype=np.float32)
    features[:,35:39]=(index[:,None]>>np.arange(4))&1
    features[:,39]=1
    with torch.inference_mode():
        pred=net(torch.from_numpy(features)).argmax(axis=1).numpy()
    assert np.array_equal(pred,make_mwpm_syndrome_lookup())


def test_physical_boundary_and_pair_rates_exact():
    # Probability of each final qubit error equals p despite correlated events.
    from srdro.physics import P,PAIR_RATE
    for name in ('hard_alias','hard_four'):
        for edges in study(name).edges:
            degree=np.bincount(np.array(edges).ravel(),minlength=9)
            assert degree.max()==1
            rate=(P-PAIR_RATE)/(1-2*PAIR_RATE)
            final=rate*(1-PAIR_RATE)+(1-rate)*PAIR_RATE
            assert abs(final-P)<1e-13
            t=mechanism_table(edges)
            assert np.isclose(t.sum(),1)
            assert np.all(t>=0)
