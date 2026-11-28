"""Independent physical QEC checks; these tests contain no stored target LER numbers."""
import sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'source'),str(ROOT/'bb')]
from surface import SurfaceCode
from screen_physical_banks import SpecChannel
from surface_run import SurfaceNoise,PI0,TEST
from exact_physics import exact_joint
from exact_joint_large import compute
from graph_mwpm import GraphMWPM
from bb_physics import construct_code,BBNoise
from scipy.sparse import csr_matrix


def test_matched_physical_marginals_when_correlation_changes():
    c=SurfaceCode(5)
    for p,r in [(0.14,0.09),(0.14,0.13),(0.14,0.139),(0.16,0.15),(0.16,0.159),(0.20,0.199)]:
        noise=SurfaceNoise(c,p,r)
        for k,bank in enumerate(noise.banks):
            assert len({z for a,b in bank for z in (a,b)})==len(bank)*2
            for qu in range(c.n):
                s=noise.singles[k][qu]
                marginal=s if noise.partner[k][qu]<0 else s*(1-r)+(1-s)*r
                assert abs(marginal-p)<2e-14


def test_unrestricted_d3_exhaustive_enumerator_against_convolution():
    c=SurfaceCode(3)
    bank=[((0,1),(4,5),(6,7)),((0,3),(4,5),(6,7)),((1,2),(3,4),(6,7)),((0,1),(3,6),(7,8))]
    noise=SpecChannel(c,bank,p=.14,r=.13)
    target=exact_joint(noise)
    for k,edges in enumerate(noise.banks):
        rates=np.r_[noise.singles[k],np.full(len(edges),noise.r)]
        manual=np.zeros((1<<c.m,2),float)
        for mask in range(1<<len(rates)):
            fired=((mask>>np.arange(len(rates)))&1).astype(np.uint8)
            weight=float(np.prod(np.where(fired,rates,1-rates)))
            e=fired[:c.n].copy()
            for f,(u,v) in zip(fired[c.n:],edges):
                if f:e[u]^=1;e[v]^=1
            s=c.syndrome(e)
            ix=int(s@(1<<np.arange(c.m)))
            manual[ix,c.logical_label(e)]+=weight
        assert np.max(abs(manual-target[k]))<1e-12


def test_numba_xor_convolution_agrees_at_d5():
    c=SurfaceCode(5);noise=SurfaceNoise(c,.14,.13)
    ordinary=exact_joint(noise)
    large=compute(noise,None,range(4))
    assert np.allclose(np.array(large),ordinary,rtol=0,atol=5e-14)


def test_graph_mwpm_is_true_minimum_weight_for_all_d3_syndromes():
    c=SurfaceCode(3);mw=GraphMWPM(c,.14)
    best={}
    for mask in range(1<<c.n):
        err=((mask>>np.arange(c.n))&1).astype(np.uint8)
        syn=c.syndrome(err)
        key=tuple(syn.tolist());best[key]=min(best.get(key,c.n+1),int(err.sum()))
    for s,w in best.items():
        cor=mw.decode(np.asarray(s,np.uint8))
        assert int(cor.sum())==w and tuple(c.syndrome(cor).tolist())==s
    # Importantly, this reference does not access simulated hidden noise states.


def test_graph_mwpm_syndrome_validity_larger():
    rng=np.random.default_rng(341)
    for d in (5,15):
        c=SurfaceCode(d);mw=GraphMWPM(c,.14)
        e=(rng.random((15,c.n))<.10).astype(np.uint8)
        for row in e:
            s=c.syndrome(row);corr=mw.decode(s)
            assert np.array_equal(c.syndrome(corr),s)


def test_bb_real_css_and_syndrome_valid():
    for n in (72,144,288):
        code=construct_code(n)
        assert code.k==12
        assert not ((code.hx@code.hz.T)%2).any()
        rng=np.random.default_rng(233+n)
        e=(rng.random(code.n)<.05).astype(np.uint8)
        assert code.syndrome(e).shape==(code.m,)
        noise=BBNoise(code,p=.065,r=.064)
        for k,pairs in enumerate(noise.banks):
            covered={q for u,v in pairs for q in (u,v)}
            for j in range(code.n):
                s=noise.singles[k][j]
                actual=s*(1-noise.r)+(1-s)*noise.r if j in covered else s
                assert abs(actual-noise.p)<1e-12


def test_selected_topologies_are_valid_physical_inputs():
    import json
    for path in (ROOT/'config').glob('*.json'):
        for group in json.loads(path.read_text()):
            c=SurfaceCode(group['d'])
            noise=SpecChannel(c,group['banks'],group['p'],group['r'])
            assert noise.digest==group['physical_SHA256']
            assert all(len({q for pair in bank for q in pair})==2*len(bank) for bank in noise.banks)
