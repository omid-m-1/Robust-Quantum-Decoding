"""Command-line launcher for parallel, resumable development/paper studies."""
from __future__ import annotations
import argparse,os,json,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from multiprocessing import get_context
from . import __version__
from .physics import study,all_tables,responses
from .geometry import Geometry,InnerAdversary
from .experiment import run_seed
from .geometry import InnerAdversary
METHODS=InnerAdversary.METHODS
from .report import make_report


def doctor():
    import numpy as np,scipy,torch
    print('Python',sys.version.split()[0], 'numpy',np.__version__, 'scipy',scipy.__version__,
          'torch',torch.__version__, 'cuda',torch.cuda.is_available())
    for name in ('alias','equal_count','general','hard_alias','hard_four','flip_adj3','flip_adj3b','flip_adj3c'):
        s=study(name);tab,h=all_tables(s);U,Q,pairs=responses(tab)
        assert len(tab)==4 and abs(tab.sum(axis=(1,2)).min()-1)<1e-12
        adv=InnerAdversary(Geometry(U,Q,np.asarray(s.pi0)))
        assert abs(adv.check_reach()[0]-.455)<1e-5
        print(name,'physics_sha256',h[:12], 'single_rank',np.linalg.matrix_rank(np.vstack([U,np.ones(4)])),
              'aug_rank',np.linalg.matrix_rank(np.vstack([U,Q.reshape(-1,4),np.ones(4)])),
              'rare_reach',round(adv.check_reach()[0],6))
    print('DOCTOR PASS')


def _resolve_device(device,workers,gpu_workers):
    import torch
    if device=='auto':device='cuda' if torch.cuda.is_available() and workers==1 else 'cpu'
    if device.startswith('cuda'):
        if not torch.cuda.is_available():raise RuntimeError('CUDA device requested but not installed')
        devices=torch.cuda.device_count()
        slots=(gpu_workers if device.startswith('cuda:') else devices*gpu_workers)
        if workers>slots:
            raise ValueError(f'{workers} worker processes require <= {devices*gpu_workers} available GPU slots')
        if device!='cuda' and not (0<=int(device.split(':')[1])<devices):
            raise ValueError('Invalid CUDA device index')
    return device


def run(args):
    import torch
    seeds=[13,29] if args.stage=='development' else [47,61,83,97,109]
    if args.seeds:seeds=args.seeds
    workers=args.workers if args.workers else max(1,min(len(seeds),max(1,(os.cpu_count() or 2)//2)))
    device=_resolve_device(args.device,workers,args.gpu_workers_per_device)
    out=Path(args.out if args.out else f'results/{args.study}/{args.stage}')
    out.mkdir(parents=True,exist_ok=True)
    methods=tuple(args.methods)
    if len(set(methods))!=len(methods) or not set(methods).issubset(METHODS):
        raise ValueError(f'Methods must be distinct and in {METHODS}')
    print(f'STUDY={args.study} STAGE={args.stage} SEEDS={seeds} DEVICE={device} WORKERS={workers} METHODS={methods}',flush=True)
    shared={'study':args.study,'out':str(out.resolve()),'epochs':args.epochs,
            'steps':args.steps,'batch':args.batch,'lr':args.lr,'update_every':args.update_every,
            'train_sequences':args.train_sequences,'val_sequences':args.val_sequences,
            'test_sequences':args.test_sequences,'rare_reach':args.rare_reach,
            'radius_scale':args.radius_scale,'selection':args.selection, 'architecture':args.architecture,
            'device':device,'save_models':args.save_models,'methods':list(methods),
            'version':__version__}
    jobs=[]
    for idx,seed in enumerate(seeds):
        one={**shared,'seed':int(seed)}
        if device=='cuda':one['device']=f'cuda:{idx%torch.cuda.device_count()}'
        jobs.append(one)
    if workers==1:
        for job in jobs:run_seed(job)
    else:
        os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn')) as pool:
            future_to_seed={pool.submit(run_seed,j):j['seed'] for j in jobs}
            for future in as_completed(future_to_seed):
                print('FINISHED',future_to_seed[future],future.result(),flush=True)
    print(make_report(out,strict=True))


def main(argv=None):
    p=argparse.ArgumentParser(prog='srdro',description='Standalone SR response robust decoder study')
    sub=p.add_subparsers(dest='command',required=True)
    sub.add_parser('doctor')
    r=sub.add_parser('run')
    r.add_argument('--study',choices=['alias','equal_count','general','hard_alias','hard_four','flip_adj3','flip_adj3b','flip_adj3c'],default='alias')
    r.add_argument('--stage',choices=['development','confirmation'],default='development')
    r.add_argument('--out',default=None)
    r.add_argument('--seeds',type=int,nargs='+')
    r.add_argument('--epochs',type=int,default=28)
    r.add_argument('--steps',type=int,default=140)
    r.add_argument('--batch',type=int,default=128)
    r.add_argument('--lr',type=float,default=.002)
    r.add_argument('--update-every',type=int,default=10)
    r.add_argument('--train-sequences',type=int,default=2400)
    r.add_argument('--val-sequences',type=int,default=500)
    r.add_argument('--test-sequences',type=int,default=1000)
    r.add_argument('--rare-reach',type=float,default=.455)
    r.add_argument('--radius-scale',type=float,default=1.)
    r.add_argument('--selection',choices=['own','nominal'],default='own')
    r.add_argument('--architecture',choices=['mlp','mwpm_residual'],default='mwpm_residual')
    r.add_argument('--methods',nargs='+',default=list(METHODS),choices=METHODS)
    r.add_argument('--workers',type=int,default=0,help='0: automatic parallel CPU seed workers')
    r.add_argument('--device',default='cpu',help='cpu (default), auto, cuda, or cuda:0')
    r.add_argument('--gpu-workers-per-device',type=int,default=1)
    r.add_argument('--save-models',action='store_true')
    report=sub.add_parser('report')
    report.add_argument('--out',required=True)
    report.add_argument('--strict',action='store_true')
    args=p.parse_args(argv)
    if args.command=='doctor':doctor()
    elif args.command=='report':print(make_report(args.out,args.strict))
    else:run(args)

if __name__=='__main__':main()
