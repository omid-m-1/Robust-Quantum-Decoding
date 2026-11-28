import json
from srdro.experiment import run_seed
from srdro.report import make_report


def test_end_to_end_smoke(tmp_path):
    cfg=dict(study='alias',out=str(tmp_path),epochs=1,steps=2,batch=64,lr=.002,
             update_every=1,train_sequences=500,val_sequences=500,test_sequences=30,
             rare_reach=.455,radius_scale=1.,selection='own',device='cpu',
             save_models=False,methods=['erm','kl_dro','sr_dro','sr_fto'],
             version='1.0.0',seed=13)
    path=run_seed(cfg)
    data=json.loads(open(path).read())
    assert len(data['evaluations'])==7  # 4 learned + matching + 2 HMM references
    assert 'unseen_topology' in data['evaluations']['sr_fto']
    assert 'target_hmm' in data['evaluations']
    assert data['evaluations']['sr_fto']['rare_shift']['decisions']==30*14
    run_seed(cfg) # verified resumability
    assert 'sr_fto' in make_report(tmp_path,strict=True)
