"""N7: paired bound-object history versus identity-erased pooled-history control.
Only model observations are used by the feature maker/forward. No reference law executor.
Original N4/N6 model/data are read only. Held labels solely in offline scoring.
"""
import argparse,hashlib,json,os,sys,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
R=Path(__file__).resolve().parents[1]
N2=Path('/mnt/data/twm_n2_workspace');N4=Path('/mnt/data/twm_n4_workspace');N6=Path('/mnt/data/twm_n6_workspace')
sys.path.insert(0,'/mnt/data/twm_n3_workspace/N3_CODE')
from n3_pilot import MAXN,NE,NN,ST
HB=8

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def getjson(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def savejson(p,v):Path(p).write_text(json.dumps(v,sort_keys=True,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')

def sources():
 def raw(name):return [json.loads(line) for line in open(N2/'N2_DATA'/name,encoding='utf8')]
 m=raw('N2_PRIVATE_EPISODE_META.jsonl');ids=[i for i,v in enumerate(m) if v['split']=='train']
 x=raw('N2_MODEL_INPUTS.jsonl');y=raw('N2_PRIVATE_LABELS.jsonl')
 return [x[i] for i in ids],[y[i] for i in ids],[m[i] for i in ids]

def author():
 x,y,ms=sources();doc=getjson(N6/'N6_DATA/N6_FIXED_SELECTION_PRIVATE.json')
 assert len(ms)==len(x)==1440 and len(doc['laws'])==16
 laws=[];allheld=[];alltrain=[]
 for law in doc['laws']:
  same=[i for i,mm in enumerate(ms) if mm['law_key']==law['private_law_key']]
  used=set(law['diverse_indices']+law['held_indices'])
  remaining=sorted(set(same)-used,key=lambda i:sha_string('N7_HELD|'+ms[i]['episode_id']))
  assert len(same)==12 and len(remaining)==2,(len(same),len(remaining))
  laws.append({'law_index':law['law_index'],'law_key_private':law['private_law_key'],'train':law['diverse_indices'],'prior_N6_held':law['held_indices'],'new_N7_held':remaining,'held_episode_ids':[ms[i]['episode_id'] for i in remaining]})
  alltrain+=law['diverse_indices'];allheld+=remaining
 assert len(set(alltrain))==128 and len(set(allheld))==32 and not(set(alltrain)&set(allheld))
 prot=R/'N7_PROTOCOL_PRE_REGISTERED.json'
 d={'selection_source_sha256':sha(N6/'N6_DATA/N6_FIXED_SELECTION_PRIVATE.json'),'protocol_sha256':sha(prot),'laws':laws,'held_episode_count':32,'train_episode_count':128,'sampling':'use the two N2 train episodes per each fixed N6 law not used in N6 diverse or N6 held; SHA order per law'}
 savejson(R/'N7_DATA/N7_SELECTION_PRIVATE.json',d)
 for seed in (17,29,43):
  p=N6/'N6_DATA'/f'N6_SCHEDULE_seed{seed}.npy'
  assert np.load(p,allow_pickle=False).shape==(960,16)
 print('AUTHOR_PASS training',128,'new held',32,'protocol',d['protocol_sha256'],flush=True)

def sha_string(t):return hashlib.sha256(t.encode()).hexdigest()

def observed_history_feature(item):
 """Object-address-preserving statistics from the 8 observed before->after transitions ONLY.
 Equivariant to simultaneous relabeling of all node indices. No query future labels.
 Edge/node feature channels: mean(before), mean(after), mean(XOR), last(after), last(XOR),
 frequency(actor is source/node), frequency(actor is target) / mean(after*XOR).
 """
 n=item['n_nodes'];hh=item['history'][-8:];k=len(hh);assert k==8
 edge=np.zeros((n,n,HB),dtype=np.float32);node=np.zeros((n,HB),dtype=np.float32)
 for t,tr in enumerate(hh):
  ea=np.asarray(tr['edges_before'],dtype=np.float32).reshape(n,n)
  eb=np.asarray(tr['edges_after'],dtype=np.float32).reshape(n,n)
  na=np.asarray(tr['nodes_before'],dtype=np.float32);nb=np.asarray(tr['nodes_after'],dtype=np.float32)
  assert len(na)==n and len(nb)==n
  a=int(tr['action']);df=np.abs(ea-eb);dn=np.abs(na-nb)
  edge[:,:,0]+=ea/k;edge[:,:,1]+=eb/k;edge[:,:,2]+=df/k
  node[:,0]+=na/k;node[:,1]+=nb/k;node[:,2]+=dn/k
  if t==k-1:
   edge[:,:,3]=eb;edge[:,:,4]=df;node[:,3]=nb;node[:,4]=dn
  edge[a,:,5]+=1/k;edge[:,a,6]+=1/k
  node[a,5]+=1/k
  edge[:,:,7]+=(df*eb)/k
  node[:,6]+=(dn*nb)/k
  node[:,7]+=(dn*(np.arange(n)==a))/k
 pe=np.zeros((MAXN,MAXN,HB),dtype=np.float32);pn=np.zeros((MAXN,HB),dtype=np.float32)
 pe[:n,:n]=edge;pn[:n]=node
 return pe,pn

def frozen_features(indices):
 xs,_,_=sources()
 cached=torch.load(N4/'N4_DATA/N4_CACHED_FEATURE_TENSORS.pt',map_location='cpu',weights_only=True)['train']
 one=[observed_history_feature(xs[i]) for i in indices]
 return (torch.tensor(np.stack([v[0] for v in one])),torch.tensor(np.stack([v[1] for v in one])))

def precompute():
 sel=getjson(R/'N7_DATA/N7_SELECTION_PRIVATE.json')
 train=[i for law in sel['laws'] for i in law['train']];held=[i for law in sel['laws'] for i in law['new_N7_held']]
 indices=train+held
 e,n=frozen_features(indices)
 d={'indices':torch.tensor(indices),'edge_history':e,'node_history':n}
 torch.save(d,R/'N7_DATA/N7_BOUND_HISTORIES.pt')
 assert len(indices)==160
 return d

def prep():
 d=torch.load(R/'N7_DATA/N7_BOUND_HISTORIES.pt',map_location='cpu',weights_only=True)
 sel=getjson(R/'N7_DATA/N7_SELECTION_PRIVATE.json');assert sel['protocol_sha256']==sha(R/'N7_PROTOCOL_PRE_REGISTERED.json')
 indices=d['indices'].tolist();assert len(indices)==160
 old=torch.load(N4/'N4_DATA/N4_CACHED_FEATURE_TENSORS.pt',weights_only=True,map_location='cpu')['train']
 b=tuple(t[indices] for t in old)
 return b,d['edge_history'],d['node_history']

class N7ObjectDynamics(nn.Module):
 def __init__(self):
  super().__init__()
  self.infer=nn.Sequential(nn.Linear(ST,48),nn.ReLU(),nn.Linear(48,32),nn.Tanh())
  self.edge_embed=nn.Sequential(nn.Linear(NE+HB+32,32),nn.ReLU())
  self.node_embed=nn.Sequential(nn.Linear(NN+HB+32,32),nn.ReLU())
  self.message=nn.Sequential(nn.Linear(96,32),nn.ReLU())
  self.node_refine=nn.Sequential(nn.Linear(96,32),nn.ReLU())
  self.edge_out=nn.Sequential(nn.Linear(96,32),nn.ReLU(),nn.Linear(32,1))
  self.node_out=nn.Sequential(nn.Linear(32+4+32,32),nn.ReLU(),nn.Linear(32,1))
 def forward(self,h,xe,xn,me,mn,he,hn):
  B=xe.size(0);n=xe.size(1);assert n==MAXN
  z=self.infer(h)
  edge=self.edge_embed(torch.cat((xe,he,z[:,None,None,:].expand(-1,n,n,-1)),dim=-1))
  node=self.node_embed(torch.cat((xn,hn,z[:,None,:].expand(-1,n,-1)),dim=-1))
  source=node[:,:,None,:].expand(-1,-1,n,-1);target=node[:,None,:,:].expand(-1,n,-1,-1)
  message=self.message(torch.cat((edge,source,target),dim=-1))*me[...,None]
  denom=mn.sum(1).clamp_min(2)[:,None,None]
  inc=message.sum(1)/denom;out=message.sum(2)/denom
  refined=self.node_refine(torch.cat((node,inc,out),dim=-1))
  ei=refined[:,:,None,:].expand(-1,-1,n,-1);ej=refined[:,None,:,:].expand(-1,n,-1,-1)
  e_logits=self.edge_out(torch.cat((edge,ei,ej),dim=-1)).squeeze(-1)
  # differentiable predicted adjacency, no rule execution
  cur=xe[...,0];flip=torch.sigmoid(e_logits)
  after=(cur*(1-flip)+(1-cur)*flip)*me
  onbits=xn[...,0]*mn;nden=(mn.sum(1)-1).clamp_min(1)[:,None]
  joint=torch.stack((after.sum(1)/nden,after.sum(2)/nden,
     torch.matmul(after.transpose(1,2),onbits.unsqueeze(-1)).squeeze(-1)/nden,
     torch.matmul(after,onbits.unsqueeze(-1)).squeeze(-1)/nden),dim=-1)
  n_logits=self.node_out(torch.cat((refined,joint,z[:,None,:].expand(-1,n,-1)),dim=-1)).squeeze(-1)
  return e_logits,n_logits

def hist_arm(he,hn,me,mn,arm):
 if arm=='bound':return he,hn
 assert arm=='pooled'
 # Same observed quantities, identity erased; no access to labels/future.
 hebar=(he*me[...,None]).sum((1,2))/me.sum((1,2)).clamp_min(1)[:,None]
 hnbar=(hn*mn[...,None]).sum(1)/mn.sum(1).clamp_min(1)[:,None]
 return hebar[:,None,None,:].expand_as(he),hnbar[:,None,:].expand_as(hn)

def score(model,arm,b,he,hn,ids):
 model.eval();h,xe,xn,ye,yn,me,mn=b
 with torch.inference_mode():
  hes,hns=hist_arm(he,hn,me,mn,arm)
  out_e,out_n=model(h,xe,xn,me,mn,hes,hns)
  pe=(out_e>0).int()*me.int();pn=(out_n>0).int()*mn.int()
  te=ye.int()*me.int();tn=yn.int()*mn.int()
  hit=((pe!=te).sum((1,2))+(pn!=tn).sum(1)==0)
  valid=torch.cat((me.flatten(1),mn),1).int();truth=torch.cat((te.flatten(1),tn),1);pred=torch.cat((pe.flatten(1),pn),1)
  change=(truth.sum(1)>0);tp=int((pred*truth).sum());pp=int(pred.sum());tt=int(truth.sum())
  return {'exact':int(hit.sum()),'total':len(hit),'changed_exact':int((hit&change).sum()),'changed_total':int(change.sum()),'unchanged_exact':int((hit&~change).sum()),'unchanged_total':int((~change).sum()),'tp':tp,'predicted_flips':pp,'truth_flips':tt,'f1':2*tp/(pp+tt) if pp+tt else 1.,'false_writes':pp-tp,'misses':tt-tp,'per_episode':[int(v) for v in hit], 'per_law':[int(hit[i*2:i*2+2].sum()) for i in range(len(hit)//2)] if len(hit)==32 else None,'edge_pred':pe.tolist(),'node_pred':pn.tolist()}

def checkpoint(seed,arm,step):return R/'N7_WEIGHTS'/f'N7_{arm}_seed{seed}_step{step}.pt'

def train(seed,arm,end):
 torch.set_num_threads(2)
 b,he,hn=prep();doc=getjson(R/'N7_PROTOCOL_PRE_REGISTERED.json')
 assert seed in (17,29,43) and arm in ('bound','pooled') and end in (80,160,240,320)
 torch.manual_seed(seed);m=N7ObjectDynamics();opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.0001)
 start=0;trace=[]
 for k in (80,160,240):
  if k<end and checkpoint(seed,arm,k).exists():
   st=torch.load(checkpoint(seed,arm,k),weights_only=True,map_location='cpu')
   assert st['protocol_sha']==sha(R/'N7_PROTOCOL_PRE_REGISTERED.json') and st['source_selection_sha']==sha(R/'N7_DATA/N7_SELECTION_PRIVATE.json')
   m.load_state_dict(st['model'],strict=True);opt.load_state_dict(st['optimizer']);torch.set_rng_state(st['torch_rng']);start=k;trace=st['trace']
 # fixed N6 schedule: 1 sample / law / update, identical rows in both arms
 slots=np.load(N6/'N6_DATA'/f'N6_SCHEDULE_seed{seed}.npy',allow_pickle=False)
 b=tuple(t[:128] for t in b);he=he[:128];hn=hn[:128]
 tic=time.perf_counter()
 for step in range(start,end):
  ix=torch.arange(16)*8 + torch.from_numpy(slots[step].astype(np.int64))
  h,xe,xn,ye,yn,me,mn=[v[ix] for v in b]
  eh,nh=hist_arm(he[ix],hn[ix],me,mn,arm)
  m.train();oe,on=m(h,xe,xn,me,mn,eh,nh)
  loss=(F.binary_cross_entropy_with_logits(oe,ye,reduction='none')*me).sum()/me.sum() + (F.binary_cross_entropy_with_logits(on,yn,reduction='none')*mn).sum()/mn.sum()
  opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.0);opt.step()
  if step+1 in (80,160,240,320):
   trace.append({'step':step+1,'loss':float(loss.detach())})
   torch.save({'model':m.state_dict(),'optimizer':opt.state_dict(),'torch_rng':torch.get_rng_state(),'seed':seed,'arm':arm,'step':step+1,'trace':trace,'protocol_sha':sha(R/'N7_PROTOCOL_PRE_REGISTERED.json'),'source_selection_sha':sha(R/'N7_DATA/N7_SELECTION_PRIVATE.json'),'code_sha':sha(Path(__file__))},checkpoint(seed,arm,step+1))
   print('N7_SEGMENT_DONE',seed,arm,step+1,'loss',round(float(loss),5),'sec',round(time.perf_counter()-tic,1),flush=True)

def evaluate():
 b,he,hn=prep();r={'protocol_sha':sha(R/'N7_PROTOCOL_PRE_REGISTERED.json'),'selection_sha':sha(R/'N7_DATA/N7_SELECTION_PRIVATE.json'),'seeds':{}}
 trn=tuple(t[:128] for t in b);held=tuple(t[128:] for t in b)
 for seed in (17,29,43):
  r['seeds'][str(seed)]={}
  for arm in ('bound','pooled'):
   q=torch.load(checkpoint(seed,arm,320),weights_only=True,map_location='cpu');assert q['step']==320 and q['protocol_sha']==r['protocol_sha']
   m=N7ObjectDynamics();m.load_state_dict(q['model'],strict=True)
   r['seeds'][str(seed)][arm]={'train':score(m,arm,trn,he[:128],hn[:128],list(range(128))), 'fresh_held':score(m,arm,held,he[128:],hn[128:],list(range(32))), 'weights_sha':sha(checkpoint(seed,arm,320))}
  v=r['seeds'][str(seed)];v['gain_exact']=v['bound']['fresh_held']['exact']-v['pooled']['fresh_held']['exact'];v['gate_seed']=(v['gain_exact']>=4 and v['bound']['fresh_held']['exact']>=6)
 r['n_gate_seed']=sum(v['gate_seed'] for v in r['seeds'].values());r['research_pass']=r['n_gate_seed']>=2
 savejson(R/'N7_RESULTS/N7_EVALUATION.json',r)
 print('N7_RESULTS',json.dumps({k:{'bound':v['bound']['fresh_held']['exact'],'pooled':v['pooled']['fresh_held']['exact'],'gain':v['gain_exact'],'bound_f1':v['bound']['fresh_held']['f1'],'pooled_f1':v['pooled']['fresh_held']['f1']} for k,v in r['seeds'].items()}),'pass',r['research_pass'],flush=True)

def preflight():
 b,he,hn=prep();m=N7ObjectDynamics();nparams=sum(p.numel() for p in m.parameters());assert he.shape==(160,12,12,HB) and hn.shape==(160,12,HB)
 for arm in ('pooled','bound'):
  x,y=hist_arm(he[:3],hn[:3],b[5][:3],b[6][:3],arm)
  oe,on=m(b[0][:3],b[1][:3],b[2][:3],b[5][:3],b[6][:3],x,y)
  assert oe.shape==(3,12,12) and on.shape==(3,12)
  (oe.square().mean()+on.square().mean()).backward();assert all(z.grad is not None and torch.isfinite(z.grad).all() for z in m.parameters());m.zero_grad()
 assert torch.allclose(hist_arm(he[:3],hn[:3],b[5][:3],b[6][:3],'bound')[0],he[:3])
 print('N7_PREFLIGHT_PASS',{'params_each':nparams,'history_inputs':len(he),'bound_permutation_equivariance_test': 'in independent QA','frozen_sha':sha(R/'N7_PROTOCOL_PRE_REGISTERED.json')},flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--mode',choices=['author','precompute','preflight','train','evaluate'],required=True);p.add_argument('--seed',type=int,default=17);p.add_argument('--arm',default='bound');p.add_argument('--end',type=int,default=80);a=p.parse_args()
 if a.mode=='author':author()
 if a.mode=='precompute':precompute();print('PRECOMPUTE_PASS',flush=True)
 if a.mode=='preflight':preflight()
 if a.mode=='train':train(a.seed,a.arm,a.end)
 if a.mode=='evaluate':evaluate()
