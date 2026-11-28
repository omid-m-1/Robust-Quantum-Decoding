import sys,json
from pathlib import Path
from exact_expert_replay import run_one
config,d,seed,steps,rt,out=sys.argv[1:];d=int(d)
g=next(g for g in json.loads(Path(config).read_text()) if g['d']==d)
setting=g
j=run_one(setting,int(seed),2200,600,1000,int(steps),[float(rt)])
p=Path(out);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(j,indent=2))
