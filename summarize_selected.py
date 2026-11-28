#!/usr/bin/env python3
"""Aggregate newly generated seed results and compute paired confidence intervals."""
from pathlib import Path
from collections import defaultdict
import argparse,csv,json,math
import numpy as np
from scipy.stats import t
R=Path(__file__).resolve().parent

METHOD_LABELS={
 'mwpm':'Minimum-weight CSS decoding (enumeration)',
 'true_mwpm':'Graph minimum-weight perfect matching (MWPM)',
 'BP_OSD0':'Belief propagation with order-0 ordered-statistics decoding (BP+OSD0)',
 'mechanism_fixed':'Fixed noise-model decoder',
 'source_hmm':'Source-prior hidden Markov model decoder',
 'target_hmm':'Target-informed HMM (privileged diagnostic)',
 'erm':'Nominal-risk minimization (ERM)',
 'kl':'KL-DRO (standard radius)', 'kl_dro':'KL-DRO (proportional-anchor radius)',
 'kl_matched':'KL-DRO (matched maximum regime-0 probability)',
 'kl_matched_regret':'KL-DRO with excess risk (matched maximum regime-0 probability)',
 'kl_excess':'KL-DRO with excess risk (matched maximum regime-0 probability)',
 'kl_wide_excess':'KL-DRO with excess risk (matched maximum regime-0 probability)',
 'sr_raw':'Stabilizer-response DRO (SR-DRO)', 'sr':'Stabilizer-response DRO (SR-DRO)',
 'sr_regret':'SR-DRO with excess risk', 'sr_excess':'SR-DRO with excess risk',
 'adj_raw':'Adjacent-check-response DRO', 'adj_regret':'Adjacent-check-response DRO with excess risk',
 'group_regret':'Group DRO with excess risk',
 'kl_anchor':'KL-DRO (proportional-anchor radius)', 'kl_anchor_excess':'KL-DRO with excess risk (proportional-anchor radius)'
}
for token,value in [('035','0.35'),('070','0.70'),('140','1.40')]:
 METHOD_LABELS['kl_'+token]='KL-DRO (radius '+value+')'
 METHOD_LABELS['kl_'+token+'_excess']='KL-DRO with excess risk (radius '+value+')'

def load(p):return json.loads(p.read_text())
def write(path,rows):
 if not rows:return
 with path.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();out=a.out.resolve();rows=[]
 def put(c,s,n,m,v,file):
  rows.append(dict(cohort=c,seed=s,n=n,method=m,ler_percent=100*v,file=str(file.relative_to(out))))
 for g in ['exact_A','exact_B']:
  for p in sorted((out/g).glob('*.json')):
   j=load(p);k=next(iter(j['deployment']));v=j['deployment'][k]
   for m in ['true_mwpm',*j['models']]:put(f'd{j["d"]}_{g}',j['seed'],v['n'],m,v[m],p)
 for g in ['local19_A','local19_B','local101_C']:
  for p in sorted((out/g).glob('*.json')):
   j=load(p);s=j['seed'];d=j['d'];prefix='radii' if p.name.startswith('radius') else 'confirm'
   for m,v in j['ler'].items():
    assert len(j['failures'][m])==j['n'] and abs(np.mean(j['failures'][m])-v)<1e-12
    put(g,s,j['n'],m,v,p)
 for m in ['erm','kl_dro','kl_wide_excess','sr_excess']:
  for p in sorted((out/'older3'/m).glob('job_*/seed_*.json')):
   if p.name.endswith('.partial.json'):continue
   j=load(p)
   for name in ([m,'mwpm','source_hmm','target_hmm'] if m=='erm' else [m]):
    v=j['evaluations'][name]['rare_shift'];put('d3_older_replication',j['seed'],v['decisions'],name,v['ler'],p)
 # No duplicate seed/method rows are counted, and local radius controls use the same test stream.
 unique={}
 for r in rows:
  key=(r['cohort'],r['method'],r['seed']);assert key not in unique or (r['n'],r['ler_percent'])==(unique[key]['n'],unique[key]['ler_percent']);unique[key]=r
 rows=list(unique.values());write(out/'per_seed.csv',rows)
 grouped=defaultdict(dict)
 for r in rows:grouped[r['cohort'],r['method']][r['seed']]=r
 stats=[];means=defaultdict(dict)
 for (c,m),g in sorted(grouped.items()):
  v=np.average([r['ler_percent'] for r in g.values()],weights=[r['n'] for r in g.values()]);means[c][m]=v;stats.append(dict(cohort=c,method=m,method_label=METHOD_LABELS.get(m,m),seeds=len(g),decisions=sum(r['n'] for r in g.values()),LER_percent=v))
 write(out/'summary.csv',stats)
 comparison=[]
 for c,ms in means.items():
  kl=[m for m in ms if m.startswith('kl')];sr=[m for m in ms if m in ['sr','sr_raw','sr_excess','sr_regret']]
  if not kl or not sr:continue
  k=min(kl,key=ms.get);s=min(sr,key=ms.get);a1=grouped[c,k];a2=grouped[c,s]
  if set(a1)!=set(a2) or len(a1)<2:continue
  delta=np.array([a1[i]['ler_percent']-a2[i]['ler_percent'] for i in a1]);ci=t.ppf(.975,len(delta)-1)*delta.std(ddof=1)/math.sqrt(len(delta));comparison.append(dict(cohort=c,baseline=k,proposed=s,seeds=len(delta),baseline_LER=ms[k],proposed_LER=ms[s],absolute_pp=delta.mean(),relative_percent=100*(ms[k]-ms[s])/ms[k],CI_low=delta.mean()-ci,CI_high=delta.mean()+ci))
 write(out/'strongest_kl_comparisons.csv',comparison)
 print('Unique method-seed measurements',len(rows))
 for r in comparison:print(r)
if __name__=='__main__':main()
