"""N39 blinded compositional L3 experiment. Oracle strictly restricted to authoring and QA.
All neural forward paths only N7ObjectDynamics and numerical observation tensors.
"""
from __future__ import annotations
import sys,os,json,hashlib,zipfile,collections, argparse,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
R=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(R/'CODE'))
from vectorized_law import step_batch
from lawbench_v0_independent_qa import step as independent_step
from n17_model import N7ObjectDynamics
from n29 import tensorize,feat

def load(p):return json.loads(Path(p).read_text(encoding='utf8'))
def dump(p,obj):Path(p).write_text(json.dumps(obj,sort_keys=True,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rank(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def config():
 c=load(R/'N39_PRE_REGISTERED_PROTOCOL.json')
 for p,d in c['source_sha256'].items():assert sha(R/p)==d,('SOURCE_CHANGED',p)
 assert c['status']=='PRE_REGISTERED_BEFORE_DATA_AND_OPTIMIZER'
 return c

def make_history(nodes,edges,actions,law):
 hist=[]
 for a in actions:
  nn,ee=independent_step(nodes,edges,a,4,law)
  hist.append({'action':int(a),'nodes_before':list(map(int,nodes)),'edges_before':list(map(int,edges)), 'nodes_after':nn,'edges_after':ee})
  nodes,edges=nn,ee
 return hist,nodes,edges

def previous_terminal_states():
 found=set();ct={}
 import glob
 for n in range(27,39):
  zp=glob.glob('/mnt/data/TWM_N%d_*.zip'%n)
  if not zp:continue
  cnt=0
  with zipfile.ZipFile(zp[0]) as z:
   for f in z.namelist():
    if not f.endswith('_RECORDS.json'):continue
    try: v=json.loads(z.read(f))
    except Exception:continue
    rows=v.get('rows',v.get('records',[])) if isinstance(v,dict) else v
    if not isinstance(rows,list):continue
    for r in rows:
     if 'query_nodes' in r and 'query_edges' in r:
      found.add(bytes(r['query_nodes']+r['query_edges']));cnt+=1
  ct[str(n)]=cnt
 return found,ct

def history_pool(law,seed,B):
 rng=np.random.default_rng(seed);n=4
 p=rng.choice([.1,.25,.4,.6,.8,.95],size=B);q=rng.choice([.1,.25,.4,.6,.8,.95],size=B)
 x=(rng.random((B,4))<q[:,None]).astype('u1')
 e=(rng.random((B,4,4))<p[:,None,None]).astype('u1');e[:,range(4),range(4)]=0
 trace=[]
 for t in range(8):
  ac=rng.integers(0,4,size=B,dtype=np.int64); xx,ee=step_batch(x,e,ac,law)
  trace.append((x,e,ac,xx,ee));x,e=xx,ee
 final={}
 for i in range(B):
  key=bytes(np.concatenate((x[i],e[i].reshape(-1))))
  if key not in final:final[key]=i
 return final,trace

def record(pool,idx,lawid,law,key,actor,split,pairid=None):
 tr=pool[1];hist=[]
 for t,(x,e,ac,xx,ee) in enumerate(tr):
  h={'action':int(ac[idx]),'nodes_before':x[idx].astype(int).tolist(),'edges_before':e[idx].reshape(-1).astype(int).tolist(),
     'nodes_after':xx[idx].astype(int).tolist(),'edges_after':ee[idx].reshape(-1).astype(int).tolist()}
  assert independent_step(h['nodes_before'],h['edges_before'],h['action'],4,law)==(h['nodes_after'],h['edges_after'])
  hist.append(h)
 assert all((hist[i]['nodes_after'],hist[i]['edges_after'])==(hist[i+1]['nodes_before'],hist[i+1]['edges_before']) for i in range(7))
 nodes=list(key[:4]);edges=list(key[4:]);assert (hist[-1]['nodes_after'],hist[-1]['edges_after'])==(nodes,edges)
 fn,fe=independent_step(nodes,edges,actor,4,law)
 return {'pair_id':pairid,'law_id':lawid,'split':split,'n_nodes':4,'history':hist,'query_nodes':nodes,'query_edges':edges,
         'future_actions':[int(actor)],'future_nodes':fn,'future_edges':fe,'terminal_hash':hashlib.sha256(key).hexdigest(),'history_hash':rank(hist)}

def author():
 c=config();lawbank=load(R/'DATA/KNOWN_LAWS_REFERENCE_ONLY.json')['laws'];L=c['novel_law'];assert L not in [k['law'] for k in lawbank]
 B=c['data']['candidate_per_law'];s=c['data']['random_seed'];seen,counts=previous_terminal_states()
 pool_L=history_pool(L,s+101,B);pool_8=history_pool(lawbank[8]['law'],s+808,B)
 both=set(pool_L[0])&set(pool_8[0]);cand=[]
 for key in both:
  if key in seen:continue
  n=np.frombuffer(key,dtype=np.uint8)[:4][None,:].copy();e=np.frombuffer(key,dtype=np.uint8)[4:][None,:].reshape(1,4,4).copy()
  nn=np.repeat(n,4,axis=0);ee=np.repeat(e,4,axis=0);act=np.arange(4,dtype=np.int64)
  ln,le=step_batch(nn,ee,act,L);bn,be=step_batch(nn,ee,act,lawbank[8]['law'])
  allowed=[int(a) for a in range(4) if np.any(ln[a]!=bn[a]) and np.any(le[a]!=be[a])]
  if allowed:
   a=min(allowed,key=lambda x:rank(['act',list(key),x,s]));cand.append((key,a))
 cand.sort(key=lambda t:rank(['candidate',list(t[0]),t[1],s]));N=c['data']['held_pairs']
 assert len(cand)>=N,('INSUFFICIENT_MATCHED_STATES',len(cand),N)
 test=[]
 for i,(key,a) in enumerate(cand[:N]):
  test.append(record(pool_L,pool_L[0][key],'L3_UNSEEN',L,key,a,'held',f'N39_{i:04}'))
  test.append(record(pool_8,pool_8[0][key],'KNOWN_8',lawbank[8]['law'],key,a,'held',f'N39_{i:04}'))
 testkeys={bytes(r['query_nodes']+r['query_edges']) for r in test};assert not testkeys&seen
 # Both training arms use the same random authoring scheme, sample-count, architecture and schedule.
 train={};occupied=set(testkeys)
 for arm in c['training']['arms']:
  rows=[];ids=c['data']['train_law_distribution'][arm]
  for ids_,amt in ids.items():
   li=int(ids_);pool=history_pool(lawbank[li]['law'],s+997*li+({ 'two_known':333, 'diverse_known':777}[arm]),max(1000,int(amt)*36))
   keys=sorted(pool[0].keys(),key=lambda k:rank(['train',arm,li,list(k),s]))
   selection=[]
   for key in keys:
    if key in occupied:continue
    ac=int(rank(['trainactor',arm,li,list(key),s])[:12],16)%4
    selection.append((key,ac))
    occupied.add(key)
    if len(selection)>=int(amt):break
   assert len(selection)==int(amt),(arm,li,len(selection),amt)
   for key,ac in selection:
    rows.append(record(pool,pool[0][key],f'KNOWN_{li}',lawbank[li]['law'],key,ac,arm))
  assert len(rows)==c['data']['train_rows_per_arm'];train[arm]=rows
  dump(R/'DATA'/f'N39_{arm.upper()}_TRAIN_RECORDS.json',{'rows':rows});torch.save(tensorize([{**r,'law_idx':int(r['law_id'].split('_')[-1])} for r in rows]),R/'DATA'/f'N39_{arm.upper()}_TRAIN_TENSORS.pt')
 # tensorize expects law_idx numeric; only tagging for test, neural sees no label.
 dump(R/'DATA/N39_HELD_RECORDS.json',{'rows':test})
 torch.save(tensorize([{**r,'law_idx':16 if r['law_id']=='L3_UNSEEN' else 8} for r in test]),R/'DATA/N39_HELD_TENSORS.pt')
 assert all(test[i]['query_nodes']==test[i+1]['query_nodes'] and test[i]['query_edges']==test[i+1]['query_edges'] and test[i]['future_actions']==test[i+1]['future_actions'] and test[i]['future_nodes']!=test[i+1]['future_nodes'] and test[i]['future_edges']!=test[i+1]['future_edges'] for i in range(0,2*N,2))
 assert all(not set(r['terminal_hash'] for r in test)&set(r['terminal_hash'] for r in train[a]) for a in train)
 assert all(not set(r['history_hash'] for r in test)&set(r['history_hash'] for r in train[a]) for a in train)
 QA={'status':'PASS','n_test_pairs':N,'n_train_rows':{arm:len(rows) for arm,rows in train.items()},
  'known_prior_excluded_unique_states':len(seen),'known_prior_rows_examined':counts,'shared_terminal_states':len(both),'eligible_both_edge_and_node_differ':len(cand),
  'independently_checked_transitions':(2*N+sum(map(len,train.values())))*9,'prior_terminal_overlap':0,'held_train_terminal_overlap':0,
  'unseen_law_formula_not_in_16_training_laws':True,'unseen_law_training_examples':0,'protocol_sha256':sha(R/'N39_PRE_REGISTERED_PROTOCOL.json'),
  'sha256':{str(p.relative_to(R)):sha(p) for p in (R/'DATA').glob('N39_*')}}
 dump(R/'RESULTS/N39_DATA_QA.json',QA)
 print('AUTHOR_PASS',json.dumps(QA,ensure_ascii=False),flush=True)

def batch_inputs(sub,arm):
 h,xe,xn,ye,yn,me,mn,he,hn,lid=sub
 if arm=='no_history':h=torch.zeros_like(h);he=torch.zeros_like(he);hn=torch.zeros_like(hn)
 return h,xe,xn,me,mn,he,hn

def preflight():
 config();qa=load(R/'RESULTS/N39_DATA_QA.json');assert qa['status']=='PASS'
 trainb=[torch.load(R/'DATA'/f'N39_{a.upper()}_TRAIN_TENSORS.pt',weights_only=True) for a in ('two_known','diverse_known')]
 assert all(len(b[0])==240 for b in trainb)
 for seed in (17,29,43):
  torch.manual_seed(seed);m=N7ObjectDynamics();s=tuple(x[:4] for x in trainb[0]);e,n=m(*batch_inputs(s,'full_history'))
  assert e.shape==(4,12,12) and n.shape==(4,12) and sum(x.numel() for x in m.parameters())==18738
  loss=((F.binary_cross_entropy_with_logits(e,s[3],reduction='none')*s[5]).sum()/s[5].sum()+ (F.binary_cross_entropy_with_logits(n,s[4],reduction='none')*s[6]).sum()/s[6].sum());loss.backward()
  assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
 print('PREFLIGHT_PASS',flush=True)

def train(seed,arm):
 c=config();tc=c['training'];torch.set_num_threads(1)
 assert seed in tc['seeds'] and arm in tc['arms']
 b=torch.load(R/'DATA'/f'N39_{arm.upper()}_TRAIN_TENSORS.pt',weights_only=True);torch.manual_seed(seed)
 m=N7ObjectDynamics();opt=torch.optim.AdamW(m.parameters(),lr=tc['lr'],weight_decay=tc['weight_decay']);rng=np.random.default_rng(seed+393939)
 schedule=rng.integers(0,len(b[0]),size=(tc['updates'],tc['batch_size']),dtype=np.int64);schedhash=hashlib.sha256(schedule.tobytes()).hexdigest()
 t0=time.perf_counter()
 for step in range(tc['updates']):
  sub=tuple(t[torch.from_numpy(schedule[step])] for t in b);oe,on=m(*batch_inputs(sub,'full_history'))
  loss=(F.binary_cross_entropy_with_logits(oe,sub[3],reduction='none')*sub[5]).sum()/sub[5].sum()+(F.binary_cross_entropy_with_logits(on,sub[4],reduction='none')*sub[6]).sum()/sub[6].sum()
  opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.0);opt.step()
  if step+1 in tc['checkpoint_steps']:
   cp=R/'WEIGHTS'/f'N39_{arm}_seed{seed}_step{step+1}.pt';torch.save({'model':m.state_dict(),'optimizer':opt.state_dict(),'seed':seed,'arm':arm,'step':step+1,'loss':float(loss.item()),'schedule_sha256':schedhash,
      'protocol_sha256':sha(R/'N39_PRE_REGISTERED_PROTOCOL.json'),'train_tensors_sha256':sha(R/'DATA'/f'N39_{arm.upper()}_TRAIN_TENSORS.pt')},cp)
   print('CKPT',seed,arm,step+1,round(loss.item(),5),'seconds',round(time.perf_counter()-t0,2),flush=True)

def predict(m,b,mode='full_history',bs=32):
 m.eval();ou=[]
 with torch.inference_mode():
  for st in range(0,len(b[0]),bs):
   sub=tuple(t[st:st+bs] for t in b);e,n=m(*batch_inputs(sub,mode))
   ou.append((torch.bitwise_and((e>0).to(torch.uint8),sub[5].byte()),torch.bitwise_and((n>0).to(torch.uint8),sub[6].byte())))
 return torch.cat([t[0] for t in ou]),torch.cat([t[1] for t in ou])

def score(b,out):
 e,n=out;me=b[5].bool();mn=b[6].bool();ge=b[3].byte();gn=b[4].byte();te=((e==ge)|~me).all((1,2));tn=((n==gn)|~mn).all(1);good=te&tn
 rows=len(good);assert rows%2==0;assert (b[9][::2]==16).all() and (b[9][1::2]==8).all()
 return {'l3_full_exact':int(good[::2].sum()),'known8_full_exact':int(good[1::2].sum()),'pair_full_exact':int((good[::2]&good[1::2]).sum()),'out_of_pairs':rows//2,
  'l3_edge_exact':int(te[::2].sum()),'l3_node_exact':int(tn[::2].sum()),'known8_edge_exact':int(te[1::2].sum()),'known8_node_exact':int(tn[1::2].sum()),
  'l3_bit_errors':int(((e[::2]!=ge[::2])&me[::2]).sum()+((n[::2]!=gn[::2])&mn[::2]).sum()),'known8_bit_errors':int(((e[1::2]!=ge[1::2])&me[1::2]).sum()+((n[1::2]!=gn[1::2])&mn[1::2]).sum())}

def evaluate():
 c=config();tc=c['training'];torch.set_num_threads(1);qa=load(R/'RESULTS/N39_DATA_QA.json')
 for p,h in qa['sha256'].items():assert sha(R/p)==h,p
 b=torch.load(R/'DATA/N39_HELD_TENSORS.pt',weights_only=True);out={'stage':'N39','scope':'L3_UNSEEN novel edge/node rule composition vs known law8','held_pairs':len(b[0])//2,'seeds':{},'gates':[]}
 for seed in tc['seeds']:
  out['seeds'][str(seed)]={}
  for arm in tc['arms']:
   cp=R/'WEIGHTS'/f'N39_{arm}_seed{seed}_step480.pt';checkpoint=torch.load(cp,weights_only=True);assert checkpoint['step']==480 and checkpoint['seed']==seed and checkpoint['arm']==arm
   model=N7ObjectDynamics();model.load_state_dict(checkpoint['model'],strict=True);p=predict(model,b,'full_history')
   assert all(torch.equal(x,y) for x,y in zip(p,predict(model,b,'full_history',bs=11)))
   control=predict(model,b,'no_history')
   s=score(b,p);s['no_history']=score(b,control);s['checkpoint_sha256']=sha(cp)
   out['seeds'][str(seed)][arm]=s
   dump(R/'RESULTS'/f'N39_RAW_{arm}_{seed}.json',{'prediction_edge_flip':p[0][:,:4,:4].int().tolist(),'prediction_node_flip':p[1][:,:4].int().tolist(),'no_history_edge_flip':control[0][:,:4,:4].int().tolist(),'no_history_node_flip':control[1][:,:4].int().tolist(),'metrics':s})
   print('EVAL',seed,arm,'L3',s['l3_full_exact'],'known8',s['known8_full_exact'],'pairs',s['pair_full_exact'],'nohist L3',s['no_history']['l3_full_exact'],flush=True)
  a=out['seeds'][str(seed)];gate=c['evaluation']['success_gate'];hi=a['diverse_known'];lo=a['two_known'];passone=hi['l3_full_exact']>=gate['min_l3_exact'] and hi['l3_full_exact']-lo['l3_full_exact']>=gate['min_l3_gain_vs_two_known'] and hi['pair_full_exact']>=gate['min_paired_exact']
  out['gates'].append({'seed':seed,'passed':bool(passone)})
 out['passed_seeds']=sum(x['passed'] for x in out['gates']);out['verdict']='PASS' if out['passed_seeds']>=c['evaluation']['success_gate']['min_passing_seeds'] else 'FAIL'
 out['not_promoted_to_baseline']=True
 dump(R/'RESULTS/N39_EVALUATION.json',out);print('N39_MAIN_VERDICT',out['verdict'],out['passed_seeds'],'/3',flush=True)

def audit():
 c=config();data=load(R/'RESULTS/N39_DATA_QA.json');b=torch.load(R/'DATA/N39_HELD_TENSORS.pt',weights_only=True);rows=load(R/'DATA/N39_HELD_RECORDS.json')['rows'];known=load(R/'DATA/KNOWN_LAWS_REFERENCE_ONLY.json')['laws'];checks=0
 for group in [rows]+[load(R/'DATA'/f'N39_{a.upper()}_TRAIN_RECORDS.json')['rows'] for a in ('two_known','diverse_known')]:
  for r in group:
   law=c['novel_law'] if r['law_id']=='L3_UNSEEN' else known[int(r['law_id'].split('_')[-1])]['law']
   for h in r['history']:
    assert independent_step(h['nodes_before'],h['edges_before'],h['action'],4,law)==(h['nodes_after'],h['edges_after']);checks+=1
   assert independent_step(r['query_nodes'],r['query_edges'],r['future_actions'][0],4,law)==(r['future_nodes'],r['future_edges']);checks+=1
 assert checks==data['independently_checked_transitions']
 result=load(R/'RESULTS/N39_EVALUATION.json');recalc=0;ckpts=0
 for seed in c['training']['seeds']:
  for arm in c['training']['arms']:
   for step in c['training']['checkpoint_steps']:
    cp=torch.load(R/'WEIGHTS'/f'N39_{arm}_seed{seed}_step{step}.pt',weights_only=True)
    assert cp['step']==step and cp['seed']==seed and cp['arm']==arm and cp['protocol_sha256']==sha(R/'N39_PRE_REGISTERED_PROTOCOL.json')
    m=N7ObjectDynamics();m.load_state_dict(cp['model'],strict=True);ckpts+=1
    assert all('step' in x for x in cp['optimizer']['state'].values())
    if step!=480:continue
    saved=load(R/'RESULTS'/f'N39_RAW_{arm}_{seed}.json');p=predict(m,b,'full_history',bs=13);p0=predict(m,b,'no_history',bs=13);recalc+=len(rows)*2
    assert saved['prediction_edge_flip']==p[0][:,:4,:4].int().tolist() and saved['prediction_node_flip']==p[1][:,:4].int().tolist()
    assert saved['no_history_edge_flip']==p0[0][:,:4,:4].int().tolist() and saved['no_history_node_flip']==p0[1][:,:4].int().tolist()
    assert saved['metrics']==result['seeds'][str(seed)][arm]
 report={'status':'PASS','independent_transition_checks':checks,'neural_predictions_recomputed':recalc,'optimizer_checkpoints_strict_loaded':ckpts,'protocol_sha256':sha(R/'N39_PRE_REGISTERED_PROTOCOL.json'),'main_verdict':result['verdict'],'immutable_unchanged':sha(R/'TWM_MANIFEST_RU.md')==c['prior_baseline']['manifest_sha256']}
 assert report['immutable_unchanged']
 dump(R/'RESULTS/N39_INDEPENDENT_AUDIT.json',report);print('INDEPENDENT_AUDIT',json.dumps(report),flush=True)

if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('phase',choices=['author','preflight','train','eval','audit']);ap.add_argument('--seed',type=int);ap.add_argument('--arm');args=ap.parse_args()
 torch.set_num_threads(1)
 if args.phase=='author':author()
 elif args.phase=='preflight':preflight()
 elif args.phase=='train':train(args.seed,args.arm)
 elif args.phase=='eval':evaluate()
 else:audit()
