import numpy as np
from srdro.physics import CHECKS,LOGICAL_X,mechanism_table,study,all_tables,responses,simulate,make_mwpm_syndrome_lookup,encode_history,hmm_predict


def test_exact_probabilities_and_syndrome_parity():
    rng=np.random.default_rng(784)
    s=study('alias')
    for edges in s.edges:
        table=mechanism_table(edges)
        assert table.shape==(16,2)
        assert np.isclose(table.sum(),1)
        n=20000
        deg=np.zeros(9,int)
        for i,j in edges:deg[i]+=1;deg[j]+=1
        rates=np.where(deg==1,(.14-.13)/(1-2*.13),.14)
        flips=(rng.random((n,9))<rates).astype(np.uint8)
        for i,j in edges:
            ev=(rng.random(n)<.13).astype(np.uint8)
            flips[:,i]^=ev;flips[:,j]^=ev
        ids=(flips@CHECKS.T)%2 @ (1<<np.arange(4)) +16*((flips@LOGICAL_X)%2)
        observed=np.bincount(ids,minlength=32).reshape(2,16).T/n
        assert np.max(abs(observed-table))<.007
        assert np.max(abs(flips.mean(0)-.14))<.011


def test_aliasing_and_joint_identifiability():
    for kind in ('alias','equal_count'):
        s=study(kind);t,_=all_tables(s);u,q,pairs=responses(t)
        assert np.max(abs(u[:,0]-u[:,1]))<1e-12
        assert np.linalg.norm(q[:,:,0]-q[:,:,1])>.01
        assert np.linalg.matrix_rank(np.vstack([u,np.ones(4)]),tol=1e-10)<4
        assert np.linalg.matrix_rank(np.vstack([u,q.reshape(-1,4),np.ones(4)]),tol=1e-10)==4
        assert len(pairs)>0


def test_mwpm_and_feature_history():
    l=make_mwpm_syndrome_lookup()
    assert l.shape==(16,) and set(l.tolist())<={0,1}
    s=study();t,_=all_tables(s)
    features,y,state,raw=simulate(t,128,47,s.pi0,.95)
    assert features.shape==(128*14,40)
    assert len(y)==128*14 and raw.shape==(128,14)
    assert set(np.unique(state))<=set(range(4))
    assert np.all(features[:14,-1]==1)
    source=hmm_predict(t,raw,s.pi0,.95)
    assert source.shape==y.shape
    assert set(np.unique(source))<={0,1}
