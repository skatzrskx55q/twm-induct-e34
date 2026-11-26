import numpy as np, json, sys, argparse, time
from sklearn.tree import DecisionTreeClassifier
from pathlib import Path
from n3_pilot import features
ROOT=Path(__file__).resolve().parents[1]

def pack(nodes,edges,action,edge_after=None):
  n=len(nodes); e0,n0=features(nodes,edges,action,n)
  if edge_after is None:edge_after=edges
  _,n1=features(nodes,edge_after,action,n)
  # original + after-graph node view, including edge-change delta and xor
  return e0, np.concatenate([n0,n1,n1-n0],axis=-1)

def process(record, depth_e=3,depth_n=3,leaf=1, min_imp=0):
  n=record['n_nodes']; valid=~np.eye(n,dtype=bool)
  ex=[];ey=[];nx=[];ny=[]
  for tr in record['history']:
    xe,xn=pack(tr['nodes_before'],tr['edges_before'],tr['action'],tr['edges_after']);
    ex.append(xe[valid]);ey.append((np.array(tr['edges_before']).reshape(n,n)^np.array(tr['edges_after']).reshape(n,n))[valid])
    nx.append(xn);ny.append(np.array(tr['nodes_before'])^np.array(tr['nodes_after']))
  ex=np.concatenate(ex); ey=np.concatenate(ey);nx=np.concatenate(nx);ny=np.concatenate(ny)
  q_e,_=pack(record['query_nodes'],record['query_edges'],record['future_actions'][0]);
  if np.all(ey==ey[0]):yp_e=np.full(n*(n-1),ey[0],dtype=int)
  else:
    tree=DecisionTreeClassifier(max_depth=depth_e,min_samples_leaf=leaf,min_impurity_decrease=min_imp,random_state=0)
    tree.fit(ex,ey);yp_e=tree.predict(q_e[valid])
  e0=np.array(record['query_edges']).reshape(n,n).copy()
  e0[valid]^=yp_e.astype(int)
  _,q_n=pack(record['query_nodes'],record['query_edges'],record['future_actions'][0],e0.reshape(-1));
  if np.all(ny==ny[0]):yp_n=np.full(n,ny[0],dtype=int)
  else:
    tree=DecisionTreeClassifier(max_depth=depth_n,min_samples_leaf=leaf,min_impurity_decrease=min_imp,random_state=0)
    tree.fit(nx,ny);yp_n=tree.predict(q_n)
  return yp_e.astype(bool),yp_n.astype(bool)

def evaluate(split='train',depth_e=3,depth_n=3,leaf=1,max_rows=None):
 rows=json.load(open(ROOT/'INPUTS'/f'{split}_records.json'))['rows'];
 if split=='train':rows=[r for i,r in enumerate(rows) if i%8==0]
 if max_rows:rows=rows[:max_rows]
 ret={}; exact=0; edge=0; node=0;falseedge=0; st=time.time()
 for i,r in enumerate(rows):
  pe,pn=process(r,depth_e,depth_n,leaf);n=r['n_nodes'];valid=~np.eye(n,dtype=bool)
  ye=(np.array(r['query_edges']).reshape(n,n)^np.array(r['future_edges']).reshape(n,n))[valid].astype(bool)
  yn=(np.array(r['query_nodes'])^np.array(r['future_nodes'])).astype(bool)
  e=np.array_equal(pe,ye);no=np.array_equal(pn,yn)
  exact+=int(e and no);edge+=e;node+=no;falseedge+=(pe&~ye).sum()
  law=r['law_id'];di=ret.setdefault(law,[0,0,0,0]);di[0]+=int(e and no);di[1]+=int(e);di[2]+=int(no);di[3]+=1
 print('TREE',split,'depth_e/n',depth_e,depth_n,'leaf',leaf,'rows',len(rows),'FULL',exact,'EDGE',edge,'NODE',node,'FP_EDGE',falseedge,'time',round(time.time()-st,2),flush=True)
 print('PER_LAW',','.join(f'{law}:{v[0]}/{v[3]}' for law,v in sorted(ret.items())),flush=True)
 return ret
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--split',default='train');ap.add_argument('--de',type=int,default=3);ap.add_argument('--dn',type=int,default=3);ap.add_argument('--leaf',type=int,default=1);a=ap.parse_args();evaluate(a.split,a.de,a.dn,a.leaf)
