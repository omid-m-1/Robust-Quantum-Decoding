"""One worker handles one seed, checkpointing every finished method atomically."""
from __future__ import annotations
import hashlib,json,os,time
from pathlib import Path
import numpy as np
import torch
from .physics import study,all_tables,mechanism_table,simulate,responses,make_mwpm_syndrome_lookup,hmm_predict
from .geometry import Geometry,InnerAdversary
from .training import fit,evaluation

METHODS=InnerAdversary.METHODS
UNSEEN_EDGES=((1,4),(2,5),(6,7))

def _digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest()

def _save_atomic(path,obj):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2))
    os.replace(tmp,path)

def make_scenario_data(config,tables,seed,test_sequences):
    out={}
    for i,(name,pi) in enumerate(config.scenarios.items()):
        alpha=.95 if name=='source' else .98
        out[name]=simulate(tables,test_sequences,seed*101+3+i*431,pi,alpha)
    out['persistence_only']=simulate(tables,test_sequences,seed*101+3+4*431,config.pi0,.98)
    newtable=mechanism_table(UNSEEN_EDGES)
    # A fifth, unseen correlated topology becomes dominant (87%).
    targets=np.array([.0,.06,.04,.03,.87])
    out['unseen_topology']=simulate(np.concatenate([tables,newtable[None,:,:]],axis=0),
                                  test_sequences,seed*101+3+5*431,targets,.98)
    return out


def run_seed(job):
    # Spawned CPU processes use one BLAS/PyTorch thread each to avoid oversubscription.
    torch.set_num_threads(1)
    try: torch.set_num_interop_threads(1)
    except RuntimeError: pass
    config=study(job['study']);tables,physical_hash=all_tables(config)
    U,Q,pairs=responses(tables)
    geom=Geometry(U,Q,np.asarray(config.pi0))
    # Exact conditional logical entropy under modeled source configurations;
    # used only as a configuration-dependent loss baseline in excess-risk DRO.
    # It does NOT use the deployment prior or any test labels.
    emission=tables.sum(axis=2,keepdims=True)
    cond=tables/np.maximum(emission,1e-300)
    entropy=-np.sum(tables*np.log(np.maximum(cond,1e-300)),axis=(1,2))
    adversary=InnerAdversary(geom,rare_reach=job['rare_reach'],radius_scale=job['radius_scale'],excess_entropy=entropy)
    output=Path(job['out']);output.mkdir(parents=True,exist_ok=True)
    seed=int(job['seed']);filename=output/f'seed_{seed}.json'
    protocol={k:v for k,v in job.items() if k not in ('out','seed')}
    signature=_digest({'protocol':protocol,'physical_hash':physical_hash,'seed':seed})
    if filename.exists():
        old=json.loads(filename.read_text())
        if old.get('signature')!=signature:raise RuntimeError(f'Existing {filename} uses different settings')
        print('Verified existing seed',seed,flush=True)
        return filename.as_posix()
    partial=output/f'seed_{seed}.partial.json'
    if partial.exists():
        old=json.loads(partial.read_text())
        if old.get('signature')!=signature:raise RuntimeError(f'Existing {partial} uses different settings')
        result=old
    else:
        result={'seed':seed,'signature':signature,'study':job['study'],'physical_hash':physical_hash,
                'geometry':adversary.metadata(),'methods':{},'evaluations':{},
                'nominal_pi':list(config.pi0),'test_scenarios':{k:list(v) for k,v in config.scenarios.items()},
                'source_train_alpha':.95,'source_test_alpha':.95,'shift_alpha':.98,
                'settings':protocol,'response_geometry':{
                    'U':U.tolist(),'Q':Q.tolist(),'adjacent_checks':pairs,
                    'single_response_rank':int(np.linalg.matrix_rank(np.vstack([U,np.ones(4)]),tol=1e-10)),
                    'augmented_response_rank':int(np.linalg.matrix_rank(np.vstack([U,Q.reshape(-1,4),np.ones(4)]),tol=1e-10)),
                    'aliased_single_response_max_abs':float(np.max(np.abs(U[:,0]-U[:,1]))),
                    'adjacent_response_separation':float(np.linalg.norm(Q[:,:,0]-Q[:,:,1]))
                }}
        _save_atomic(partial,result)
    train=simulate(tables,job['train_sequences'],seed*101+1,config.pi0,.95)
    valid=simulate(tables,job['val_sequences'],seed*101+2,config.pi0,.95)
    tests=make_scenario_data(config,tables,seed,job['test_sequences'])
    mwpm=make_mwpm_syndrome_lookup()
    if 'mwpm' not in result['evaluations']:
        result['evaluations']['mwpm']={}
        for name,data in tests.items():
            pred=mwpm[data[3].reshape(-1)]
            labels=data[1]
            result['evaluations']['mwpm'][name]={
                'ler':float(np.mean(pred!=labels)), 'decisions':int(len(labels)),
                'decoder_definition':'d3_uniform_weight_css_matching_exact_enumeration'}
        _save_atomic(partial,result)
    if 'source_hmm' not in result['evaluations']:
        result['evaluations']['source_hmm']={}
        result['evaluations']['target_hmm']={}
        for name,data in tests.items():
            s_obs=data[3]
            pred_source=hmm_predict(tables,s_obs,config.pi0,.95)
            if name=='unseen_topology':
                target_tables=np.concatenate([tables,mechanism_table(UNSEEN_EDGES)[None,:,:]],axis=0)
                target_prior=[.0,.06,.04,.03,.87]
                test_alpha=.98
            else:
                target_tables=tables
                target_prior=config.scenarios[name] if name in config.scenarios else config.pi0
                test_alpha=.95 if name=='source' else .98
            pred_target=hmm_predict(target_tables,s_obs,target_prior,test_alpha)
            result['evaluations']['source_hmm'][name]={
                'ler':float(np.mean(pred_source!=data[1])),'decisions':len(data[1]),
                'type':'exact_source_prior_hmm_oracle_diagnostic'}
            result['evaluations']['target_hmm'][name]={
                'ler':float(np.mean(pred_target!=data[1])),'decisions':len(data[1]),
                'type':'exact_target_informed_hmm_oracle_diagnostic_not_deployable'}
        _save_atomic(partial,result)
    for method in job['methods']:
        if method in result['methods']:
            continue
        network,trace,best_epoch,runtime=fit(method,train,valid,seed,adversary,
            epochs=job['epochs'],steps=job['steps'],batch=job['batch'],lr=job['lr'],
            update_every=job['update_every'],device=job['device'],selection=job['selection'],architecture=job.get('architecture','mlp'))
        result['methods'][method]={'best_epoch':best_epoch,'train_seconds':runtime,'trace':trace}
        result['evaluations'][method]={}
        for name,data in tests.items():
            stats,_=evaluation(network,data,device=job['device'])
            result['evaluations'][method][name]=stats
        if job['save_models']:
            models=output/'models';models.mkdir(exist_ok=True)
            torch.save({'model':network.cpu().state_dict(),'signature':signature,'method':method},
                       models/f'seed_{seed}_{method}.pt')
        _save_atomic(partial,result)
        print(f"seed={seed} method={method} rare_LER={100*result['evaluations'][method]['rare_shift']['ler']:.3f}% epoch={best_epoch} time={runtime:.1f}s",flush=True)
    _save_atomic(filename,result)
    partial.unlink(missing_ok=True)
    return filename.as_posix()
