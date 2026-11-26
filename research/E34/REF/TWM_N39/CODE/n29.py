"""N29 controlled two-law causal histories, always neural inference; oracle only offline authoring/QA.
No model receives oracle transitions or formulas during forward.
"""
from __future__ import annotations
import sys, os, json, hashlib, time, argparse, collections
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'CODE'))
from vectorized_law import step_batch
from lawbench_v0_independent_qa import step as check_step
from n3_pilot import pack_row
from n17_model import N7ObjectDynamics

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,obj):Path(p).write_text(json.dumps(obj,sort_keys=True,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
def get(p):return json.loads(Path(p).read_text(encoding='utf8'))
def hx(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def conf():
 c=get(R/'N29_PRE_REGISTERED_PROTOCOL.json')
 for p,s in c['source_sha256'].items():assert sha(R/p)==s,(p,'source altered')
 return c

def feat(ep):
 # object-address-preserving features copied from N7, OBSERVED before/after ONLY
 n=ep['n_nodes'];hh=ep['history'][-8:];k=len(hh);assert k==8
 E=np.zeros((n,n,8),np.float32);N=np.zeros((n,8),np.float32)
 for t,tr in enumerate(hh):
  ea=np.asarray(tr['edges_before'],dtype=np.float32).reshape(n,n);eb=np.asarray(tr['edges_after'],dtype=np.float32).reshape(n,n)
  na=np.asarray(tr['nodes_before'],dtype=np.float32);nb=np.asarray(tr['nodes_after'],dtype=np.float32)
  a=int(tr['action']);df=np.abs(ea-eb);dn=np.abs(na-nb)
  E[:,:,0]+=ea/k;E[:,:,1]+=eb/k;E[:,:,2]+=df/k
  N[:,0]+=na/k;N[:,1]+=nb/k;N[:,2]+=dn/k
  if t==k-1:E[:,:,3]=eb;E[:,:,4]=df;N[:,3]=nb;N[:,4]=dn
  E[a,:,5]+=1/k;E[:,a,6]+=1/k;N[a,5]+=1/k
  E[:,:,7]+=df*eb/k;N[:,6]+=dn*nb/k;N[:,7]+=dn*(np.arange(n)==a)/k
 epad=np.zeros((12,12,8),np.float32);npad=np.zeros((12,8),np.float32)
 epad[:n,:n]=E;npad[:n]=N
 return epad,npad

def tensorize(rows):
 b=[];eh=[];nh=[];laws=[]
 for r in rows:
  ep={k:r[k] for k in ('n_nodes','history','query_nodes','query_edges','future_actions')};lab={'future_nodes':[r['future_nodes']],'future_edges':[r['future_edges']]}
  b.append(pack_row(ep,lab,8));a,n=feat(ep);eh.append(a);nh.append(n);laws.append(r['law_idx'])
 return tuple(torch.from_numpy(np.stack([x[j] for x in b]).copy()) for j in range(7))+(torch.from_numpy(np.stack(eh).copy()),torch.from_numpy(np.stack(nh).copy()),torch.tensor(laws,dtype=torch.int64))

def author():
 c=conf();a=c['data'];labs=get(R/'DATA/KNOWN_LAWS_REFERENCE_ONLY.json')['laws'];pairs={}
 for li in c['mechanism_indices']:
  B=a['candidate_per_law'];n=4;rng=np.random.default_rng(a['random_seed']+li*997)
  p=rng.choice(a['initial_probability_grid'],size=B);q=rng.choice(a['initial_probability_grid'],size=B)
  x=(rng.random((B,4))<q[:,None]).astype('u1');e=(rng.random((B,4,4))<p[:,None,None]).astype('u1');e[:,np.arange(n),np.arange(n)]=0
  trace=[]
  for t in range(8):
   ac=rng.integers(0,n,size=B);xx,ee=step_batch(x,e,ac,labs[li]['law']);trace.append((x,e,ac,xx,ee));x,e=xx,ee
  # Only one candidate history per distinct terminal state; deterministic provenance.
  mp={}
  for i in range(B):
   key=bytes(np.concatenate((x[i],e[i].reshape(-1))))
   if key not in mp:mp[key]=i
  pairs[li]=(mp,trace)
 l0,l1=c['mechanism_indices'];shared=sorted(set(pairs[l0][0]) & set(pairs[l1][0]))
 print('CANDIDATES',[(li,len(pairs[li][0])) for li in pairs],'shared',len(shared),flush=True)
 prior_hashes=set()
 for parent in ('TWM_N27','TWM_N28'):
  for part in ('TRAIN','TEST'):
   op=R.parent/parent/'DATA'/f'{parent[-3:]}_{part}_RECORDS.json'
   obj=get(op)
   rows=obj.get('records',obj.get('rows',[]))
   for z in rows:
    if 'terminal_hash' in z:prior_hashes.add(z['terminal_hash'])
    elif 'query_nodes' in z and 'query_edges' in z:
     prior_hashes.add(hashlib.sha256(bytes(z['query_nodes']+z['query_edges'])).hexdigest())
 records=[];cand=[]
 for key in shared:
  vals=np.frombuffer(key,dtype=np.uint8);nodes=vals[:4][None,:].copy();edges=vals[4:][None,:].reshape(1,4,4).copy()
  actors=np.arange(4,dtype=np.int64)
  a_nodes=np.repeat(nodes,4,axis=0);a_edges=np.repeat(edges,4,axis=0)
  outputs={li:step_batch(a_nodes,a_edges,actors,labs[li]['law']) for li in (l0,l1)}
  differ=[int(ac) for ac in actors if np.any(outputs[l0][0][ac]!=outputs[l1][0][ac]) or np.any(outputs[l0][1][ac]!=outputs[l1][1][ac])]
  # N29 requires both neural target partitions to distinguish mechanisms.
  differ=[int(ac) for ac in actors if np.any(outputs[l0][0][ac]!=outputs[l1][0][ac]) and np.any(outputs[l0][1][ac]!=outputs[l1][1][ac])]
  if not differ:continue
  # deterministic actor selection, no model results involved
  chosen=sorted(differ,key=lambda v:hx(['ACTOR',list(key),v,a['random_seed']]))[0]
  # Reserve new terminal states against N27/N28 exposed assessments.
  if hashlib.sha256(key).hexdigest() in prior_hashes: continue
  cand.append((key,chosen,outputs))
 cand.sort(key=lambda k:hx(['ORDER',list(k[0]),k[1],a['random_seed']]))
 need=a['unique_pairs_train']+a['unique_pairs_test'];assert len(cand)>=need,(len(cand),need)
 assigned={'train':[],'test':[]};qa_count=0
 for rank,(key,actor,outs) in enumerate(cand[:need]):
  split='train' if rank<a['unique_pairs_train'] else 'test'
  pair_id='N29_'+str(rank).zfill(4)
  for li in (l0,l1):
   ii=pairs[li][0][key];hist=[]
   for x,e,ac,xx,ee in pairs[li][1]:
    h={'action':int(ac[ii]),'nodes_before':x[ii].astype(int).tolist(),'edges_before':e[ii].reshape(-1).astype(int).tolist(),
       'nodes_after':xx[ii].astype(int).tolist(),'edges_after':ee[ii].reshape(-1).astype(int).tolist()}
    hist.append(h)
    yn,ye=check_step(h['nodes_before'],h['edges_before'],h['action'],4,labs[li]['law'])
    assert (yn,ye)==(h['nodes_after'],h['edges_after']);qa_count+=1
   for t in range(1,8):
    assert hist[t-1]['nodes_after']==hist[t]['nodes_before'] and hist[t-1]['edges_after']==hist[t]['edges_before']
   nn=np.frombuffer(key,dtype=np.uint8)[:4].astype(int).tolist();ee=np.frombuffer(key,dtype=np.uint8)[4:].astype(int).tolist()
   assert hist[-1]['nodes_after']==nn and hist[-1]['edges_after']==ee
   fn,fe=check_step(nn,ee,actor,4,labs[li]['law']);qa_count+=1
   assert fn==outs[li][0][actor].tolist() and fe==outs[li][1][actor].reshape(-1).tolist()
   actions=[actor]+[int(hx(['N29_H',pair_id,step,a['random_seed']])[:12],16)%4 for step in range(1,8)]
   rolling_nodes=[];rolling_edges=[];currn=nn;curre=ee
   for ac2 in actions:
    currn,curre=check_step(currn,curre,ac2,4,labs[li]['law'])
    rolling_nodes.append(currn);rolling_edges.append(curre);qa_count+=1
   assert rolling_nodes[0]==fn and rolling_edges[0]==fe
   assigned[split].append({'rollout_actions':actions,'rollout_nodes':rolling_nodes,'rollout_edges':rolling_edges,'pair_id':pair_id,'law_idx':li,'n_nodes':4,'history':hist,'query_nodes':nn,'query_edges':ee,'future_actions':[actor],
                          'future_nodes':fn,'future_edges':fe,'terminal_hash':hashlib.sha256(key).hexdigest(),'history_hash':hx(hist)})
 for split in assigned:
  dump(R/'DATA'/f'N29_{split.upper()}_RECORDS.json',{'rows':assigned[split]})
  torch.save(tensorize(assigned[split]),R/'DATA'/f'N29_{split.upper()}_TENSORS.pt')
 tr=assigned['train'];te=assigned['test']
 assert not set(r['terminal_hash'] for r in tr)&set(r['terminal_hash'] for r in te)
 assert not set(r['history_hash'] for r in tr)&set(r['history_hash'] for r in te)
 assert len({r['pair_id'] for r in tr})==a['unique_pairs_train'] and len({r['pair_id'] for r in te})==a['unique_pairs_test']
 for split in assigned:
  for i in range(0,len(assigned[split]),2):
   r,s=assigned[split][i:i+2]
   assert r['query_nodes']==s['query_nodes'] and r['query_edges']==s['query_edges'] and r['future_actions']==s['future_actions']
   assert r['future_nodes']!=s['future_nodes'] and r['future_edges']!=s['future_edges']
 report={'status':'PASS','protocol_sha256':sha(R/'N29_PRE_REGISTERED_PROTOCOL.json'),'independent_transition_checks':qa_count,
         'train_pairs':len(tr)//2,'test_pairs':len(te)//2,'full_history_intersection':0,'terminal_intersection':0,
         'candidate_shared_terminal_states':len(shared),'candidate_consequentially_distinct':len(cand),
         'law_keys':{str(li):labs[li]['bank_law_key'] for li in (l0,l1)},'file_sha256':{str(p.relative_to(R)):sha(p) for p in (R/'DATA').glob('N29_*')}}
 dump(R/'RESULTS/N29_DATA_QA.json',report)
 print('AUTHOR_PASS',len(tr),len(te),'independent transitions',qa_count,flush=True)

def c_laws():return conf()['mechanism_indices']

def inp(b,arm):
 h,xe,xn,ye,yn,me,mn,he,hn,law=b
 if arm=='full_history':return h,xe,xn,me,mn,he,hn
 z=torch.zeros_like(h)
 if arm=='oracle_id':
  z[:,0]=(law==c_laws()[0]).float();z[:,1]=(law==c_laws()[1]).float()
 return z,xe,xn,me,mn,torch.zeros_like(he),torch.zeros_like(hn)

def preflight():
 c=conf(); torch.set_num_threads(1);b=torch.load(R/'DATA/N29_TRAIN_TENSORS.pt',weights_only=True,map_location='cpu');small=tuple(t[:4] for t in b)
 assert sum(p.numel() for p in N7ObjectDynamics().parameters())==c['training']['all_models_parameter_count']
 for arm in c['training']['arms']:
  torch.manual_seed(17);m=N7ObjectDynamics();e,n=m(*inp(small,arm));assert e.shape==(4,12,12) and n.shape==(4,12)
  loss=(F.binary_cross_entropy_with_logits(e,small[3],reduction='none')*small[5]).sum()/small[5].sum()+(F.binary_cross_entropy_with_logits(n,small[4],reduction='none')*small[6]).sum()/small[6].sum()
  loss.backward();assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
 print('PREFLIGHT_PASS',flush=True)

def train(seed,arm):
 c=conf();tc=c['training'];torch.set_num_threads(1);assert seed in tc['seeds'] and arm in tc['arms']
 data_p=R/'DATA/N29_TRAIN_TENSORS.pt';b=torch.load(data_p,weights_only=True,map_location='cpu');torch.manual_seed(seed)
 m=N7ObjectDynamics();opt=torch.optim.AdamW(m.parameters(),lr=tc['lr'],weight_decay=tc['weight_decay'])
 schedule=np.random.default_rng(seed+28028).integers(0,len(b[0]),size=(tc['updates'],tc['batch_size']),dtype=np.int64)
 schedule_hash=hashlib.sha256(schedule.tobytes()).hexdigest();t0=time.perf_counter()
 for i in range(tc['updates']):
  idx=torch.from_numpy(schedule[i]);sub=tuple(t[idx] for t in b);e,n=m(*inp(sub,arm));loss=(F.binary_cross_entropy_with_logits(e,sub[3],reduction='none')*sub[5]).sum()/sub[5].sum()+(F.binary_cross_entropy_with_logits(n,sub[4],reduction='none')*sub[6]).sum()/sub[6].sum()
  opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.0);opt.step()
  if (i+1) in tc['checkpoint_steps']:
   path=R/'WEIGHTS'/f'N29_{arm}_seed{seed}_step{i+1}.pt'
   torch.save({'model':m.state_dict(),'optimizer':opt.state_dict(),'rng':torch.get_rng_state().clone(),'step':i+1,'seed':seed,'arm':arm,
              'schedule_sha256':schedule_hash,'protocol_sha256':sha(R/'N29_PRE_REGISTERED_PROTOCOL.json'),'source_data_sha256':sha(data_p)},path)
   print('CKPT',arm,seed,i+1,'loss',round(loss.item(),5),'sec',round(time.perf_counter()-t0,2),flush=True)

def predictions(m,b,arm,bs=32):
 eouts=[];nouts=[];m.eval()
 with torch.inference_mode():
  for start in range(0,len(b[0]),bs):
   sub=tuple(t[start:start+bs] for t in b);e,n=m(*inp(sub,arm));eouts.append(((e>0)*sub[5].bool()).to(torch.uint8));nouts.append(((n>0)*sub[6].bool()).to(torch.uint8))
 return torch.cat(eouts),torch.cat(nouts)

def score(b,p):
 e,n=p;te=b[3].byte();tn=b[4].byte();me=b[5].bool();mn=b[6].bool()
 correct_e=(((e!=te)&me).sum((1,2))==0);correct_n=(((n!=tn)&mn).sum(1)==0);good=(correct_e & correct_n)
 law=b[9];chg=(te.bool()&me).sum((1,2))+(tn.bool()&mn).sum(1)>0
 # Rows alternate two laws, with identical query state/action.
 pair=good.view(-1,2).all(1)
 return {'pairs_correct':int(pair.sum()),'pairs_total':len(pair),'exact_rows':int(good.sum()),'rows_total':len(good),'changed_rows_correct':int((good&chg).sum()),'changed_rows':int(chg.sum()),
         'neutral_rows_correct':int((good&~chg).sum()),'neutral_rows':int((~chg).sum()),'edge_exact':int(correct_e.sum()),'node_exact':int(correct_n.sum()),
         'lawA_rows_exact':int((good&(law==c_laws()[0])).sum()),'lawB_rows_exact':int((good&(law==c_laws()[1])).sum()),
         'error_bits':int((((e!=te)&me).sum()+((n!=tn)&mn).sum()).item()),
         'per_pair_correct':pair.int().tolist(),'per_row_correct':good.int().tolist()}

def evaluate():
 c=conf();torch.set_num_threads(1);qa=get(R/'RESULTS/N29_DATA_QA.json')
 for f,h in qa['file_sha256'].items():assert sha(R/f)==h
 trainb=torch.load(R/'DATA/N29_TRAIN_TENSORS.pt',weights_only=True,map_location='cpu');testb=torch.load(R/'DATA/N29_TEST_TENSORS.pt',weights_only=True,map_location='cpu')
 results={'protocol_sha256':sha(R/'N29_PRE_REGISTERED_PROTOCOL.json'),'seeds':{},'scope':'L0/L1 two known laws; not L3','held_pairs':len(testb[0])//2}
 for seed in c['training']['seeds']:
  results['seeds'][str(seed)]={}
  for arm in c['training']['arms']:
   p=R/'WEIGHTS'/f'N29_{arm}_seed{seed}_step480.pt';st=torch.load(p,map_location='cpu',weights_only=True)
   assert st['protocol_sha256']==results['protocol_sha256'] and st['step']==480 and st['arm']==arm and st['seed']==seed
   m=N7ObjectDynamics();m.load_state_dict(st['model'],strict=True)
   tr=predictions(m,trainb,arm);te=predictions(m,testb,arm)
   assert torch.equal(predictions(m,testb,arm,bs=11)[0],te[0]) and torch.equal(predictions(m,testb,arm,bs=11)[1],te[1])
   s={'train':score(trainb,tr),'test':score(testb,te),'checkpoint_sha256':sha(p),'param_count':sum(x.numel() for x in m.parameters())}
   results['seeds'][str(seed)][arm]=s
   dump(R/'RESULTS'/f'N29_PRED_{arm}_{seed}.json',{'edge_flip_bits':te[0][:,:4,:4].int().tolist(),'node_flip_bits':te[1][:,:4].int().tolist(),'score':s['test']})
   print('RESULT',seed,arm,'train',s['train']['pairs_correct'],'held',s['test']['pairs_correct'],'rows',s['test']['exact_rows'],flush=True)
 gate=c['evaluation']['gate'];good=[]
 for seed in c['training']['seeds']:
  arms=results['seeds'][str(seed)];hi=arms['full_history']['test']['pairs_correct'];lo=arms['no_history']['test']['pairs_correct'];oro=arms['oracle_id']['test']['pairs_correct']
  good.append(hi>=gate['full_history_min_correct_pairs'] and hi-lo>=gate['full_history_minus_no_history_min_pairs'] and oro>=gate['oracle_min_correct_pairs'])
 results['passed_seeds']=sum(good);results['verdict']='PASS' if sum(good)>=gate['min_successful_seeds'] else 'FAIL';results['promoted']=False
 dump(R/'RESULTS/N29_EVALUATION.json',results);print('N29_VERDICT',results['verdict'],results['passed_seeds'],'/3',flush=True)

def independent_audit():
 from collections import defaultdict
 conf();qa=get(R/'RESULTS/N29_DATA_QA.json');result=get(R/'RESULTS/N29_EVALUATION.json');labels=get(R/'DATA/KNOWN_LAWS_REFERENCE_ONLY.json')['laws'];checks=0
 for split in ('train','test'):
  rows=get(R/'DATA'/f'N29_{split.upper()}_RECORDS.json')['rows'];pairs=defaultdict(list)
  for r in rows:
   law=labels[r['law_idx']]['law'];assert len(r['history'])==8
   for t,h in enumerate(r['history']):
    nn,ee=check_step(h['nodes_before'],h['edges_before'],h['action'],4,law)
    assert (nn,ee)==(h['nodes_after'],h['edges_after']);checks+=1
   nn,ee=check_step(r['query_nodes'],r['query_edges'],r['future_actions'][0],4,law)
   assert (nn,ee)==(r['future_nodes'],r['future_edges']);checks+=1
   pairs[r['pair_id']].append(r)
  for rr in pairs.values():
   assert len(rr)==2 and rr[0]['query_nodes']==rr[1]['query_nodes'] and rr[0]['query_edges']==rr[1]['query_edges'] and rr[0]['future_actions']==rr[1]['future_actions']
   assert (rr[0]['future_nodes'],rr[0]['future_edges'])!=(rr[1]['future_nodes'],rr[1]['future_edges'])
  b=torch.load(R/'DATA'/f'N29_{split.upper()}_TENSORS.pt',weights_only=True)
  assert len(rows)==len(b[0])
  if split=='test':
   for seed in (17,29,43):
    for arm in ('full_history','no_history','oracle_id'):
     st=torch.load(R/'WEIGHTS'/f'N29_{arm}_seed{seed}_step480.pt',weights_only=True)
     assert st['step']==480 and st['seed']==seed and st['arm']==arm
     m=N7ObjectDynamics();m.load_state_dict(st['model'],strict=True)
     p=predictions(m,b,arm,bs=13);s=score(b,p)
     saved=get(R/'RESULTS'/f'N29_PRED_{arm}_{seed}.json')
     assert p[0][:,:4,:4].int().tolist()==saved['edge_flip_bits'] and p[1][:,:4].int().tolist()==saved['node_flip_bits']
     assert s==saved['score']
     assert s['pairs_correct']==result['seeds'][str(seed)][arm]['test']['pairs_correct']
 report={'status':'PASS','independent_reference_transitions':checks,'neural_predictions_recomputed':3*3*len(get(R/'DATA/N29_TEST_RECORDS.json')['rows']),
         'checked_model_final_checkpoints':9,'protocol_sha256':sha(R/'N29_PRE_REGISTERED_PROTOCOL.json'),'no_weight_promotions':True}
 dump(R/'RESULTS/N29_INDEPENDENT_AUDIT.json',report);print('INDEPENDENT_AUDIT_PASS',report,flush=True)



def autonomous_rollout(model,b,rows,arm,bs=32):
 from n3_pilot import features
 nrows=len(rows);assert len(b[0])==nrows
 nodes=np.asarray([r['query_nodes'] for r in rows],dtype=np.uint8)
 edges=np.asarray([r['query_edges'] for r in rows],dtype=np.uint8).reshape(nrows,4,4)
 correctness=[];edge_exact=[];node_exact=[]
 model.eval()
 with torch.inference_mode():
  for step in range(8):
   ep=np.zeros((nrows,12,12,12),dtype=np.float32)
   npad=np.zeros((nrows,12,10),dtype=np.float32)
   for i,r in enumerate(rows):
    e,n=features(nodes[i],edges[i].reshape(-1),r['rollout_actions'][step],4)
    ep[i,:4,:4]=e;npad[i,:4]=n
   nowb=(b[0],torch.from_numpy(ep),torch.from_numpy(npad),b[3],b[4],b[5],b[6],b[7],b[8],b[9]);po, pn=predictions(model,nowb,arm,bs=bs)
   eflip=po[:,:4,:4].numpy().astype(np.uint8)
   nflip=pn[:,:4].numpy().astype(np.uint8)
   nodes=np.bitwise_xor(nodes,nflip);edges=np.bitwise_xor(edges,eflip)
   goldn=np.asarray([r['rollout_nodes'][step] for r in rows],dtype=np.uint8)
   golde=np.asarray([r['rollout_edges'][step] for r in rows],dtype=np.uint8).reshape(nrows,4,4)
   ec=np.all(edges==golde,axis=(1,2));nc=np.all(nodes==goldn,axis=1)
   correctness.append(ec & nc);edge_exact.append(ec);node_exact.append(nc)
 corr=np.stack(correctness,axis=0);result={}
 for hor in (1,4,8):
  per_side=np.all(corr[:hor],axis=0)
  per_pair=per_side.reshape(-1,2).all(1)
  result[f'H{hor}_all_steps_pair_correct']=int(per_pair.sum())
  result[f'H{hor}_all_steps_rows_correct']=int(per_side.sum())
  result[f'H{hor}_final_pair_correct']=int(corr[hor-1].reshape(-1,2).all(1).sum())
 result['edge_exact_per_step']=[int(v.sum()) for v in edge_exact]
 result['node_exact_per_step']=[int(v.sum()) for v in node_exact]
 result['H8_pair_bits']=np.all(corr,axis=0).reshape(-1,2).all(1).astype(int).tolist()
 return result

def evaluate_rollout():
 c=conf();torch.set_num_threads(1)
 b=torch.load(R/'DATA/N29_TEST_TENSORS.pt',weights_only=True)
 rows=get(R/'DATA/N29_TEST_RECORDS.json')['rows']
 assert len(rows)==len(b[0])
 results={'protocol_sha256':sha(R/'N29_PRE_REGISTERED_PROTOCOL.json'),'num_test_pairs':len(rows)//2,'seeds':{}}
 for seed in c['training']['seeds']:
  results['seeds'][str(seed)]={}
  for arm in c['training']['arms']:
   st=torch.load(R/'WEIGHTS'/f'N29_{arm}_seed{seed}_step480.pt',weights_only=True,map_location='cpu')
   m=N7ObjectDynamics();m.load_state_dict(st['model'],strict=True)
   v=autonomous_rollout(m,b,rows,arm)
   assert v['H1_all_steps_pair_correct']==get(R/'RESULTS/N29_EVALUATION.json')['seeds'][str(seed)][arm]['test']['pairs_correct']
   results['seeds'][str(seed)][arm]=v
   print('ROLLOUT',seed,arm,'H1 H4 H8',v['H1_all_steps_pair_correct'],v['H4_all_steps_pair_correct'],v['H8_all_steps_pair_correct'],flush=True)
 gate=c['evaluation']['gate'];passed=0
 for seed in c['training']['seeds']:
  v=results['seeds'][str(seed)];f=v['full_history']
  if f['H4_all_steps_pair_correct']>=gate['H4_min_correct_pairs'] and f['H8_all_steps_pair_correct']>=gate['H8_min_correct_pairs']:
   passed+=1
 results['multi_step_passed_seeds']=passed
 results['rollout_verdict']='PASS' if passed>=gate['min_successful_seeds'] else 'FAIL'
 dump(R/'RESULTS/N29_ROLLOUT.json',results)
 print('N29_ROLLOUT_VERDICT',results['rollout_verdict'],passed,flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['author','preflight','train','eval','rollout','audit']);p.add_argument('--seed',type=int,default=17);p.add_argument('--arm',default='full_history');a=p.parse_args()
 if a.mode=='author':author()
 elif a.mode=='preflight':preflight()
 elif a.mode=='train':train(a.seed,a.arm)
 elif a.mode=='eval':evaluate()
 elif a.mode=='rollout':evaluate_rollout()
 else:independent_audit()
