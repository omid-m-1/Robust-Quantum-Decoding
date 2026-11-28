"""Compute paired seed tables and intervals from completed records only."""
import json
from pathlib import Path
import numpy as np
from scipy.stats import t

from .geometry import InnerAdversary
METHODS=('mwpm','source_hmm','target_hmm',*InnerAdversary.METHODS)
SCENARIOS=('rare_shift','moderate_shift','other_shift','source','persistence_only','unseen_topology')

def make_report(folder, strict=False):
    folder=Path(folder)
    records=[json.loads(p.read_text()) for p in folder.glob('seed_*.json')]
    if not records: raise ValueError('No complete seed JSON files: '+str(folder))
    records.sort(key=lambda r:r['seed'])
    signatures={r['signature'] for r in records}
    # Signatures include the seed, so compare settings/physics instead.
    defs={json.dumps(r['settings'],sort_keys=True) for r in records}
    hashes={r['physical_hash'] for r in records}
    if len(defs)!=1 or len(hashes)!=1:raise ValueError('Cannot combine incompatible experiment settings')
    methods=[m for m in METHODS if m in records[0]['evaluations']]
    if strict:
        for r in records:
            expected=set(('mwpm','source_hmm','target_hmm',*r['settings']['methods']))
            if set(r['evaluations']) != expected:
                raise ValueError('Incomplete seed '+str(r['seed']))
    lines=['# Fresh matched-protocol decoder comparison', '',
           'Every row is a measured test result, not a carried-over historical score.',
           'Columns show four-check binary logical error rate (%) for the exact d=3 code.',
           f"Study: **{records[0]['study']}**; complete seeds: **{len(records)}**; methods: **{', '.join(methods)}**.", '']
    summary={}
    for scenario in SCENARIOS:
        lines += [f'## {scenario}', '', '| Seed | '+' | '.join(methods)+' |',
                  '|---:|'+'|'.join(['---:']*len(methods))+'|']
        arr=[]
        for r in records:
            scores=[r['evaluations'][m][scenario]['ler'] if m in r['evaluations'] and scenario in r['evaluations'][m] else float('nan') for m in methods]
            arr.append(scores)
            lines.append('| '+str(r['seed'])+' | '+' | '.join(f'{100*x:.3f}%' if np.isfinite(x) else '—' for x in scores)+' |')
        arr=np.asarray(arr)
        lines.append('| **Mean** | '+' | '.join(f'**{100*x:.3f}%**' for x in np.nanmean(arr,axis=0))+' |')
        lines.append('')
        summary[scenario]={'nseeds':len(records),'mean_ler':dict(zip(methods,np.nanmean(arr,axis=0).tolist()))}
        if 'sr_fto' in methods:
            baselines=['erm','kl_dro','sr_dro','sr_adj','mwpm']
            for baseline in baselines:
                if baseline not in methods:continue
                values=100*(arr[:,methods.index(baseline)]-arr[:,methods.index('sr_fto')]);mean=float(np.mean(values))
                n=len(values)
                if n>1:
                    se=float(np.std(values,ddof=1)/np.sqrt(n))
                    ci=(mean-t.ppf(.975,n-1)*se,mean+t.ppf(.975,n-1)*se)
                else:ci=(float('nan'),float('nan'))
                summary[scenario][f'{baseline}_minus_sr_fto_pp']={'mean':mean,'t_95_ci':list(ci),'wins':int(np.sum(values>0))}
    (folder/'TABLE.md').write_text('\n'.join(lines)+'\n')
    (folder/'SUMMARY.json').write_text(json.dumps(summary,indent=2))
    return '\n'.join(lines)
