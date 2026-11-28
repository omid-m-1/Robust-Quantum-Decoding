#!/usr/bin/env python3
"""Reproduce selected cohorts with original source modules; no measured results used as input."""
import argparse, concurrent.futures as cf, os, subprocess, sys, re
from collections import Counter
from pathlib import Path
R=Path(__file__).resolve().parent
E=R/'exact_probability_decoder'; L=R/'local_factor_graph_decoder'; O=R/'residual_neural_decoder'
def jobs(out,groups):
 for name,p,r,rt,steps in [('exact_A',14,13,.139,125),('exact_B',16,15,.159,145)]:
  if name not in groups:continue
  for d in [3,5]:
   for s in [1013,1031,1063,1091,1123]:
    yield name+f'_d{d}_s{s}',E/'source',[str(R/'exact_one.py'),str(E/'config'/f'noise_p{p}_r{r}.json'),str(d),str(s),str(steps),str(rt),str(out/name/f'd{d}_rank0_seed{s}.json')]
 for name,d,p,r,rt,pi,n,seeds in [('local19_A',19,.12,.11,.119,[.87,.06,.04,.03],1000,[511,523,547,563,587]),('local19_B',19,.14,.13,.139,[.87,.06,.04,.03],1000,[511,523,547,563,587]),('local101_C',101,.08,.07,.079,[.45,.50,.03,.02],250,[811,823,847,863,887])]:
  if name not in groups:continue
  for s in seeds:
   for script in ['joint_local.py']+(['radius_controls.py'] if name!='local19_A' else []):
    yield name+f'_{script[:-3]}_s{s}',L,[script,'--d',str(d),'--family','sparse','--history','none','--p',str(p),'--r',str(r),'--rt',str(rt),'--target-pi',*map(str,pi),'--n',str(n),'--seed',str(s),'--iters','12','--mode','0','--out',str(out/name/f'{script[:-3]}_seed_{s}.json')]
 if 'older3' in groups:
  for m in ['erm','kl_dro','kl_wide_excess','sr_excess']:
   for s in [223,239,251,269,281]:
    yield f'older3_{m}_s{s}',O,['-m','srdro','run','--study','flip_adj3b','--stage','confirmation','--seeds',str(s),'--workers','1','--device','cpu','--architecture','mwpm_residual','--methods',m,'--out',str(out/'older3'/m/f'job_{s}')]
def run(job,out):
 label,cwd,cmd=job;env=os.environ.copy();env.update({k:'1' for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']});env['PYTHONPATH']=str(cwd)
 log=out/'logs'/f'{label}.log';log.parent.mkdir(parents=True,exist_ok=True)
 with log.open('w') as f:
  f.write(repr(cmd)+'\n');f.flush();r=subprocess.run([sys.executable]+cmd,cwd=cwd,env=env,stdout=f,stderr=subprocess.STDOUT)
 print(label,'PASS' if r.returncode==0 else f'FAIL {r.returncode}',flush=True);return r.returncode
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--workers',type=int,default=4);a.add_argument('--seed-count',type=int,default=None,help='Limit each configuration/method to its first N seeds; omit for the full benchmark');a.add_argument('--resume',action='store_true');a.add_argument('--out',type=Path,required=True);a.add_argument('--groups',nargs='+',choices=['exact_A','exact_B','local19_A','local19_B','local101_C','older3'],default=['exact_A','exact_B','local19_A','local19_B','local101_C','older3']);z=a.parse_args();out=z.out.resolve();
 if z.workers<1 or (z.seed_count is not None and z.seed_count<1):a.error('workers and seed-count must be positive')
 if out.exists() and any(out.iterdir()) and not z.resume:a.error('Use a new output directory or specify --resume')
 out.mkdir(parents=True,exist_ok=True)
 tasks=list(jobs(out,z.groups))
 if z.seed_count is not None:
  counts=Counter();chosen=[]
  for job in tasks:
   key=re.sub(r'_s\d+$','',job[0]);counts[key]+=1
   if counts[key]<=z.seed_count:chosen.append(job)
  tasks=chosen
 if not tasks:a.error('No jobs selected; check --groups')
 if z.resume:tasks=[j for j in tasks if (not any(p.name.endswith('.json') and not p.name.endswith('.partial.json') for p in Path(j[2][-1]).glob('seed_*.json')) if j[0].startswith('older3_') else not Path(j[2][-1]).is_file())]
 print('Jobs:',len(tasks),flush=True)
 with cf.ThreadPoolExecutor(z.workers) as pool:codes=list(pool.map(lambda j:run(j,out),tasks))
 if any(codes):raise SystemExit(1)
