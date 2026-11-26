"""Post-open descriptive diagnostics, never changes pre-registered N39 gate."""
import torch,sys,json
from pathlib import Path
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'CODE'))
from n39 import predict,score,dump,sha
from n17_model import N7ObjectDynamics
from n29 import score as n29score

def training_score(b,p):
 e,n=p;gm=b[5].bool();nm=b[6].bool();ce=((e==b[3].byte())|~gm).all((1,2));cn=((n==b[4].byte())|~nm).all(1)
 res={'rows_exact':int((ce&cn).sum()),'rows_total':len(ce),'edges_exact':int(ce.sum()),'nodes_exact':int(cn.sum()),'by_known_law':{}}
 for l in sorted(set(b[9].tolist())):
  ix=b[9]==l;res['by_known_law'][str(l)]={'exact':int((ce&cn&ix).sum()),'total':int(ix.sum())}
 return res

def run():
 torch.set_num_threads(1);b=torch.load(R/'DATA/N39_HELD_TENSORS.pt',weights_only=True)
 results={'status':'EXPLORATORY_POST_OPEN_NOT_GATE','matched_training':{},'frozen_N29_nonmatched_context':{}}
 for seed in (17,29,43):
  results['matched_training'][str(seed)]={}
  for arm in ('two_known','diverse_known'):
   d=torch.load(R/'DATA'/f'N39_{arm.upper()}_TRAIN_TENSORS.pt',weights_only=True);ck=torch.load(R/'WEIGHTS'/f'N39_{arm}_seed{seed}_step480.pt',weights_only=True)
   m=N7ObjectDynamics();m.load_state_dict(ck['model'],strict=True);res=training_score(d,predict(m,d));results['matched_training'][str(seed)][arm]=res
   print('TRAIN',seed,arm,res['rows_exact'],'/',res['rows_total'],'law8',res['by_known_law'].get('8'),flush=True)
  ck=torch.load(str(R/'WEIGHTS'/f'N29_full_history_seed{seed}_step480.pt'),weights_only=True);m=N7ObjectDynamics();m.load_state_dict(ck['model'],strict=True)
  res=score(b,predict(m,b));results['frozen_N29_nonmatched_context'][str(seed)]={**res,'original_checkpoint_sha256':sha(str(R/'WEIGHTS'/f'N29_full_history_seed{seed}_step480.pt'))}
  print('FROZEN_N29',seed,'L3',res['l3_full_exact'],'known8',res['known8_full_exact'],'pairs',res['pair_full_exact'],flush=True)
 dump(R/'RESULTS/N39_POST_OPEN_DIAGNOSTICS.json',results)
if __name__=='__main__':run()
