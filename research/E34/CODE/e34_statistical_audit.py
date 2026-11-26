"""Secondary independent scoring/statistics. No model selection is performed here."""
from pathlib import Path
import numpy as np,json,zipfile,io
from scipy.stats import binomtest
from e34_n2_rollout import make_predictor
ROOT=Path(__file__).resolve().parents[1]
npz=np.load(ROOT/'RESULTS/E34_RAW_PREDICTIONS.npz')
prev=np.load(ROOT/'REF/E22_RAW_LOGITS.npz')
print('E22 keys',prev.files[:8])
val=json.load(open(ROOT/'INPUTS/known_val_records.json'))['rows']
compare={}
for seed in (17,29,43):
 a=npz[f'seed{seed}__known_val__full_exact'].astype(bool)
 def key(name):
  c=[x for x in prev.files if f'focal_seed{seed}' in x and name in x and ('nohistory' not in x) and ('pair' not in x)];assert len(c)==1,(name,c);return c[0]
 e=prev[key('val_edge')];n=prev[key('val_node')]
 true_e=npz[f'seed{seed}__known_val__true_edge_flip'];true_n=npz[f'seed{seed}__known_val__true_node_flip']
 if e.shape[1:]!=(4,4):e=e[:,:4,:4]
 if n.shape[1:]!=(4,):n=n[:,:4]
 diag=np.eye(4,dtype=bool)[None,:,:]
 b=((((e>0)==true_e)|diag).reshape(len(val),-1).all(-1))&(((n>0)==true_n).reshape(len(val),-1).all(-1))
 assert b.sum() in (851,856,855),(seed,b.sum())
 better=int(np.sum(a&~b));worse=int(np.sum(~a&b));both=int(np.sum(a&b))
 bs=np.random.default_rng(202634+seed).integers(0,len(a),size=(4000,len(a)))
 diffs=(a.astype(int)-b.astype(int))[bs].mean(axis=1)
 compare[str(seed)]={'new_exact':int(a.sum()),'E22_exact':int(b.sum()),'new_only':better,'old_only':worse,'both':both,'paired_gain_pp':round(100*(a.mean()-b.mean()),3),'bootstrap95_pp':np.percentile(diffs*100,[2.5,97.5]).round(3).tolist(),'mcnemar_exact_two_sided_p':float(binomtest(min(better,worse),better+worse,0.5).pvalue)}
 print('PAIRED',seed,compare[str(seed)])
# N2 nonzero-change stratification; use old recorded original N3 run as comparator.
xfile=ROOT/'REF/TWM_N2/N2_DATA/N2_MODEL_INPUTS.jsonl';yfile=ROOT/'REF/TWM_N2/N2_DATA/N2_PRIVATE_LABELS.jsonl'
xs=[json.loads(l) for l in open(xfile)];ys=[json.loads(l) for l in open(yfile)];ids=[i for i,x in enumerate(xs) if x['split']=='test_L3']
z3=None
N3={};stats={}
for seed in (17,29,43):
 correct=[];changes=[]
 for i in ids:
  x,y=xs[i],ys[i]
  pred=make_predictor(x['history'],seed,x['n_nodes'])
  pn,pe=pred(x['query_nodes'],x['query_edges'],x['future_actions'][0])
  exact=np.array_equal(pn,y['future_nodes'][0]) and np.array_equal(pe,y['future_edges'][0]);correct.append(exact)
  change=(np.asarray(x['query_nodes'])!=np.asarray(y['future_nodes'][0])).any() or (np.asarray(x['query_edges'])!=np.asarray(y['future_edges'][0])).any()
  changes.append(change)
 orig=json.loads((ROOT/'REF'/f'N3_history_matched_seed{seed}.json').read_text())['splits']['test_L3']['per_episode'];assert len(orig)==len(correct)
 orig=np.array(orig,dtype=bool);a=np.array(correct,dtype=bool);cs=np.array(changes,dtype=bool)
 better=int((a&~orig).sum());worse=int((~a&orig).sum())
 stats[str(seed)]={'n':len(a),'new_exact':int(a.sum()),'N3_exact':int(orig.sum()),'with_change_total':int(cs.sum()),'with_change_correct':int((a&cs).sum()),'no_change_total':int((~cs).sum()),'no_change_correct':int((a&~cs).sum()),'better':better,'worse':worse,'mcnemar_p':float(binomtest(min(better,worse),better+worse,0.5).pvalue)}
 print('N2L3',seed,stats[str(seed)])
(ROOT/'RESULTS/E34_STATISTICAL_AUDIT.json').write_text(json.dumps({'E22_known_val_paired':compare,'N3_N2_L3_paired':stats},indent=2))
