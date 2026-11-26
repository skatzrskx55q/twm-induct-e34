"""Posthoc tie-break robustness, NOT part of frozen primary protocol."""
from pathlib import Path
import json,time,sys
ROOT=Path(__file__).resolve().parents[1]
from e34_evaluate import score
from e34_n2_rollout import make_predictor
import numpy as np
out={'status':'POSTHOC_ADDITIONAL_SEEDS_NOT_PRIMARY_GATE','seeds':{},'method':'same frozen E34, random tree feature-tie order only'}
for seed in [53,71,89]:
 out['seeds'][str(seed)]={}
 for name,path in [('known_val',ROOT/'INPUTS/known_val_records.json'),('N39_open',ROOT/'REF/TWM_N39/DATA/N39_HELD_RECORDS.json')]:
  rows=json.load(open(path))['rows'];metrics,_=score(rows,seed)
  out['seeds'][str(seed)][name]={'n':metrics['n'],'full':metrics['full_exact'],'pairs':metrics.get('exact_pairs'),'per_law':{k:v['full'] for k,v in metrics['per_law'].items()}}
 print('EXTRA',seed,out['seeds'][str(seed)]['known_val']['full'],out['seeds'][str(seed)]['N39_open']['pairs'],flush=True)
(ROOT/'RESULTS/E34_EXTRA_SEEDS.json').write_text(json.dumps(out,indent=2))
