"""Physics, optimization, fairness and provenance tests for SR excess-risk branch."""
import numpy as np
from scipy.optimize import minimize
from srdro.physics import study, all_tables, responses, mechanism_table
from srdro.geometry import Geometry, InnerAdversary, _kl_ball_weights
from srdro.experiment import run_seed


def _conditional_entropy(tables):
    marginal = tables.sum(axis=2, keepdims=True)
    posterior = tables / np.maximum(marginal, 1e-300)
    return -np.sum(tables * np.log(np.maximum(posterior, 1e-300)), axis=(1, 2))


def test_new_topology_marginal_aliasing_and_pair_separation():
    for family in ('flip_adj3', 'flip_adj3b'):
        config = study(family)
        assert len(config.edges) == 4
        assert all(len(edges) == 3 for edges in config.edges)
        for edges in config.edges:
            assert len({v for pair in edges for v in pair}) == 6
            assert np.all(mechanism_table(edges) >= 0.)
        tables, _ = all_tables(config)
        U, Q, pairs = responses(tables)
        assert pairs
        assert np.max(np.abs(U[:, 0] - U[:, 1])) < 1e-12
        assert np.linalg.norm(Q[:, :, 0] - Q[:, :, 1]) > 0.05
        assert np.linalg.matrix_rank(np.vstack([U, np.ones(4)])) == 3
        assert np.linalg.matrix_rank(np.vstack([U, Q.reshape(-1, 4), np.ones(4)])) == 4


def test_source_only_bayes_entropy_and_regret_order():
    config = study('flip_adj3')
    tables, _ = all_tables(config)
    entropy = _conditional_entropy(tables)
    assert np.all(entropy > 0)
    assert entropy[0] < entropy[1]
    # Nominal example losses: the *common* regime has higher raw CE, but
    # the *rare* regime has much larger excess CE above its irreducible entropy.
    ce = np.array([0.397, 0.516, 0.388, 0.462])
    assert ce[1] > ce[0]
    assert ce[0] - entropy[0] > ce[1] - entropy[1]
    U, Q, _ = responses(tables)
    adversary = InnerAdversary(Geometry(U, Q, np.asarray(config.pi0)),
                               excess_entropy=entropy)
    q_raw = adversary.weights(ce, 'sr_dro')
    q_excess = adversary.weights(ce - entropy, 'sr_excess')
    assert q_raw[1] > 0.8  # The original raw-loss adversary emphasizes common.
    assert q_excess[0] > 0.8  # Corrected excess-risk adversary protects rare.


def test_kl_wide_matches_sr_reach_and_solver_is_feasible():
    config = study('flip_adj3')
    tables, _ = all_tables(config)
    U, Q, _ = responses(tables)
    adversary = InnerAdversary(Geometry(U, Q, np.asarray(config.pi0)),
                               excess_entropy=_conditional_entropy(tables))
    probe = np.array([1., 0., 0., 0.])
    sr_reach = adversary.weights(probe, 'sr_dro')[0]
    kl_reach = adversary.weights(probe, 'kl_wide_excess')[0]
    assert abs(sr_reach - kl_reach) < 1e-5
    for loss in [np.array([.2,.3,.1,.4]),np.array([.4,.3,.2,.1]),np.array([1.,0.,0.,0.])]:
        for method in ('kl_dro', 'kl_wide_excess'):
            q=adversary.weights(loss,method)
            assert np.all(q>=0) and np.isclose(q.sum(),1)
            assert loss@q>=loss@adversary.pi0 - 1e-9
            assert adversary.g.value_grad(q,'kl_dro')[0]<=adversary.radii[method]+1e-7


def test_excess_pipeline_reproducible(tmp_path):
    cfg=dict(study='flip_adj3',out=str(tmp_path),epochs=1,steps=2,batch=64,
             lr=.002,update_every=1,train_sequences=500,val_sequences=500,
             test_sequences=30,rare_reach=.455,radius_scale=1.,selection='own',
             architecture='mwpm_residual',device='cpu',save_models=False,
             methods=['erm','kl_excess','sr_excess','sr_fto_excess','kl_wide_excess'],
             version='2.0.0',seed=17)
    import json
    path=run_seed(cfg)
    data=json.loads(open(path).read())
    for m in cfg['methods']:
        assert m in data['evaluations']
        assert data['evaluations'][m]['rare_shift']['decisions'] == 420
        assert len(data['methods'][m]['trace']) == 1
        assert len(data['methods'][m]['trace'][0]['excess_entropy']) == 4
        assert np.isfinite(data['evaluations'][m]['rare_shift']['ler'])
    # A repeated identical request safely reuses the completed record.
    assert run_seed(cfg) == path
