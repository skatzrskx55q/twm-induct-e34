#!/usr/bin/env python3
"""Post-frozen external benchmark. NEVER imported by candidate runtime; uses already authored N2 episode inputs and private labels strictly in scoring."""
from pathlib import Path
import json,sys,hashlib,time
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from e34_induction import infer,local_features,node_features
ROOT=Path(__file__).resolve().parents[1]
SEEDS=[17,29,43]; SPLITS=('train','ID_state','OOD_structure','test_L2','test_L3','test_L4','ambiguous')
HORIZONS=(1,4,8,16)

def make_predictor(history,seed,n):
    valid=~np.eye(n,dtype=bool);ex=[];ey=[];nx=[];ny=[]
    for t in history[-8:]:
        e,_=local_features(t['nodes_before'],t['edges_before'],t['action'])
        ex.append(e[valid]);ey.append((np.asarray(t['edges_before'],dtype=np.int8).reshape(n,n)^np.asarray(t['edges_after'],dtype=np.int8).reshape(n,n))[valid])
        nx.append(node_features(t['nodes_before'],t['edges_before'],t['edges_after'],t['action']))
        ny.append(np.asarray(t['nodes_before'],dtype=np.int8)^np.asarray(t['nodes_after'],dtype=np.int8))
    def fit(x,y,seed):
        x=np.concatenate(x);y=np.concatenate(y)
        if np.all(y==y[0]):return int(y[0]),None
        model=DecisionTreeClassifier(max_depth=6,min_samples_leaf=1,random_state=seed);model.fit(x,y);return None,model
    econstant,emodel=fit(ex,ey,seed);nconstant,nmodel=fit(nx,ny,seed+10000)
    def predict(nodes,edges,actor):
        fe,_=local_features(nodes,edges,actor)
        ed=np.full(valid.sum(),econstant,dtype=np.int8) if emodel is None else emodel.predict(fe[valid]).astype(np.int8)
        graph=np.asarray(edges,dtype=np.int8).reshape(n,n).copy()
        graph[valid]^=ed
        fn=node_features(nodes,edges,graph,actor)
        nd=np.full(n,nconstant,dtype=np.int8) if nmodel is None else nmodel.predict(fn).astype(np.int8)
        after_nodes=np.asarray(nodes,dtype=np.int8)^nd
        return after_nodes,graph.reshape(-1)
    return predict

def main():
    xs=[json.loads(l) for l in open(ROOT/'REF/TWM_N2/N2_DATA/N2_MODEL_INPUTS.jsonl')]
    ys=[json.loads(l) for l in open(ROOT/'REF/TWM_N2/N2_DATA/N2_PRIVATE_LABELS.jsonl')]
    assert len(xs)==len(ys)==2368
    meta=[json.loads(l) for l in open(ROOT/'REF/TWM_N2/N2_DATA/N2_PRIVATE_EPISODE_META.jsonl')]
    results={'method':'E34 frozen, cached trees equivalent to refitting; context = last eight observed transitions','source':'N2 historical frozen 2026-10-21, already public to project, not new independent seal','seeds':{},'example_counts':{s:sum(x['split']==s for x in xs) for s in SPLITS}, 'horizons':HORIZONS}
    assert all(x['episode_id']==y['episode_id']==m['episode_id'] for x,y,m in zip(xs,ys,meta))
    print('DATA',len(xs),results['example_counts'],flush=True)
    samples=[];t0=time.monotonic()
    for seed in SEEDS:
        acc={s:{str(h):{'exact_at_h':0,'full_path_exact_to_h':0,'edge_exact_at_h':0,'node_exact_at_h':0} for h in HORIZONS} for s in SPLITS}
        for i,(x,y) in enumerate(zip(xs,ys)):
            s=x['split'];
            if s not in SPLITS:continue
            n=x['n_nodes'];pred=make_predictor(x['history'],seed,n)
            if i<15: # validate cached model exactly equals original fixed inference
                a,b=pred(x['query_nodes'],x['query_edges'],x['future_actions'][0]);ed,nd=infer(x['history'][-8:],x['query_nodes'],x['query_edges'],x['future_actions'][0],seed)
                expectednode=np.asarray(x['query_nodes'],dtype=np.int8)^nd
                expectededge=np.asarray(x['query_edges'],dtype=np.int8).reshape(n,n)^ed
                assert np.array_equal(a,expectednode) and np.array_equal(b,expectededge.reshape(-1))
            pnode=np.asarray(x['query_nodes'],dtype=np.int8)
            pedge=np.asarray(x['query_edges'],dtype=np.int8)
            path_good=True
            for h,(action,true_n,true_e) in enumerate(zip(x['future_actions'],y['future_nodes'],y['future_edges']),1):
                pnode,pedge=pred(pnode,pedge,action)
                node_ok=np.array_equal(pnode,true_n);edge_ok=np.array_equal(pedge,true_e)
                path_good=path_good and node_ok and edge_ok
                if h in HORIZONS:
                    item=acc[s][str(h)];item['exact_at_h']+=int(node_ok and edge_ok);item['full_path_exact_to_h']+=int(path_good)
                    item['edge_exact_at_h']+=int(edge_ok);item['node_exact_at_h']+=int(node_ok)
            if i%400==0:print('PROGRESS',seed,i,round(time.monotonic()-t0,2),flush=True)
        results['seeds'][str(seed)]=acc
        print('SEED',seed,'RESULTS',[(s,h,acc[s][str(h)]['exact_at_h'],acc[s][str(h)]['full_path_exact_to_h']) for s in ('test_L2','test_L3','test_L4','OOD_structure') for h in (1,4,8,16)],flush=True)
    results['seconds']=time.monotonic()-t0
    (ROOT/'RESULTS/E34_N2_ROLLOUT.json').write_text(json.dumps(results,indent=2))
    print('FINISHED',results['seconds'])
if __name__=='__main__':main()
