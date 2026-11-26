"""Independent raw-target arithmetic audit; does not import model or author scorer."""
from pathlib import Path
import numpy as np,json
ROOT=Path(__file__).resolve().parents[1]
raw=np.load(ROOT/'RESULTS/E34_RAW_PREDICTIONS.npz')
results=json.loads((ROOT/'RESULTS/E34_METRICS.json').read_text())
ref={'known_val':ROOT/'INPUTS/known_val_records.json','paired_known':ROOT/'INPUTS/paired_known_records.json','N39_open':ROOT/'REF/TWM_N39/DATA/N39_HELD_RECORDS.json'}
count=0;details={}
for name,path in ref.items():
 records=json.loads(path.read_text())['rows'];n=len(records)
 for seed in (17,29,43):
  prefix=f'seed{seed}__{name}__'
  pe=raw[prefix+'pred_edge_flip'];pn=raw[prefix+'pred_node_flip'];ye=raw[prefix+'true_edge_flip'];yn=raw[prefix+'true_node_flip'];exact=raw[prefix+'full_exact'].astype(bool)
  assert pe.shape==(n,4,4) and pn.shape==(n,4)
  assert np.all(np.diagonal(pe,axis1=1,axis2=2)==0)
  evalid=np.broadcast_to(~np.eye(4,dtype=bool),(n,4,4))
  eok=np.all(np.logical_or(pe==ye,~evalid),axis=(1,2));nok=np.all(pn==yn,axis=1)
  exact2=eok&nok;assert np.array_equal(exact,exact2)
  m=results['seeds'][str(seed)][name]
  assert int(exact2.sum())==m['full_exact'];assert int(eok.sum())==m['edge_exact'];assert int(nok.sum())==m['node_exact']
  assert int(((pe==1)&(ye==0)&evalid).sum())==m['false_edge_flip']
  assert int(((pe==0)&(ye==1)&evalid).sum())==m['missed_edge_flip']
  assert int(((pn==1)&(yn==0)).sum())==m['false_node_flip']
  assert int(((pn==0)&(yn==1)).sum())==m['missed_node_flip']
  for i,r in enumerate(records):
   assert np.array_equal(ye[i],np.array(r['query_edges']).reshape(4,4)^np.array(r['future_edges']).reshape(4,4))
   assert np.array_equal(yn[i],np.array(r['query_nodes'])^np.array(r['future_nodes']))
   count+=2
  if 'exact_pairs' in m:
   assert all(records[i]['pair_id']==records[i+1]['pair_id'] for i in range(0,n,2))
   assert int(np.sum(exact2[::2]&exact2[1::2]))==m['exact_pairs']
  details[f'{seed}__{name}']={'predictions':n,'full':int(exact2.sum()),'all_match':True}
summary={'status':'PASS','independent_truth_masks_reconstructed':count,'models':len(details),'details':details,'N2_rollout_primary_evaluator_uses_existing_reference_targets_only':True}
(ROOT/'RESULTS/E34_INDEPENDENT_AUDIT.json').write_text(json.dumps(summary,indent=2))
print('INDEPENDENT_AUDIT_PASS',count,len(details))
