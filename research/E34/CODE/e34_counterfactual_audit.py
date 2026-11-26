"""E34 read-only counterfactual controls; no law code used by candidate. Permutations are graph relabelings, not new laws."""
import numpy as np,json,sys,hashlib
from pathlib import Path
from e34_induction import infer
ROOT=Path(__file__).resolve().parents[1]
records=json.load(open(ROOT/'REF/TWM_N39/DATA/N39_HELD_RECORDS.json'))['rows']
assert len(records)==160

def reorder(r,perm):
    n=r['n_nodes'];ip=np.argsort(perm)
    def pnode(x):return np.asarray(x)[perm].tolist()
    def pedge(x):return np.asarray(x).reshape(n,n)[np.ix_(perm,perm)].reshape(-1).tolist()
    def trans(t):return dict(nodes_before=pnode(t['nodes_before']),nodes_after=pnode(t['nodes_after']),edges_before=pedge(t['edges_before']),edges_after=pedge(t['edges_after']),action=int(ip[t['action']]))
    return dict(history=[trans(t) for t in r['history']],query_nodes=pnode(r['query_nodes']),query_edges=pedge(r['query_edges']),future_actions=[int(ip[r['future_actions'][0]])])

def trueflip(r):
    n=r['n_nodes'];return np.asarray(r['query_edges']).reshape(n,n)^np.asarray(r['future_edges']).reshape(n,n),np.asarray(r['query_nodes'])^np.asarray(r['future_nodes'])

def run():
    allout={};rg=np.random.default_rng(3401)
    for seed in (17,29,43):
        swaps=0;swap_full=0;orig_full=0;perm_pass=0;perm_total=0
        for pair in range(80):
            a,b=records[2*pair],records[2*pair+1]
            pa=infer(a['history'],a['query_nodes'],a['query_edges'],a['future_actions'][0],seed)
            pb=infer(b['history'],b['query_nodes'],b['query_edges'],b['future_actions'][0],seed)
            y_a=trueflip(a);y_b=trueflip(b)
            orig_full+=int(all(np.array_equal(x,y) for x,y in zip(pa,y_a)) and all(np.array_equal(x,y) for x,y in zip(pb,y_b)))
            # Each query is identical, but swap histories from different laws.
            a_sw=infer(b['history'],a['query_nodes'],a['query_edges'],a['future_actions'][0],seed)
            b_sw=infer(a['history'],b['query_nodes'],b['query_edges'],b['future_actions'][0],seed)
            swaps+=int(not np.array_equal(pa[0],pb[0]) or not np.array_equal(pa[1],pb[1]))
            swap_full+=int(all(np.array_equal(x,y) for x,y in zip(a_sw,y_a)) and all(np.array_equal(x,y) for x,y in zip(b_sw,y_b)))
            perm=rg.permutation(4)
            for item,pred in ((a,pa),(b,pb)):
                permuted=reorder(item,perm)
                p=infer(permuted['history'],permuted['query_nodes'],permuted['query_edges'],permuted['future_actions'][0],seed)
                equiv=np.array_equal(p[0],pred[0][np.ix_(perm,perm)]) and np.array_equal(p[1],pred[1][perm]);perm_pass+=int(equiv);perm_total+=1
        allout[str(seed)]={'exact_pairs':orig_full,'exact_pairs_after_history_swaps':swap_full,'distinct_prediction_pairs':swaps,'permutation_equivariance_exact':perm_pass,'permutation_total':perm_total}
        print('COUNTERFACT',seed,allout[str(seed)],flush=True)
    (ROOT/'RESULTS/E34_COUNTERFACTUAL_AUDIT.json').write_text(json.dumps(allout,indent=2))
if __name__=='__main__':run()
