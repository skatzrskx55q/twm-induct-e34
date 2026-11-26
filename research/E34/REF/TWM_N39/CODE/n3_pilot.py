"""N3 Pilot A. Neural law-from-experience + neural per-relation patch.
DO NOT import any oracle/program evaluator into the neural inference path.
See N3_PROTOCOL_PRE_REGISTERED.json for frozen science and caveats.
"""
import os, json, sys, time, hashlib, argparse, pathlib
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT=pathlib.Path(__file__).resolve().parents[1]
DATA=pathlib.Path('/mnt/data/twm_n2_workspace/N2_DATA')
NE=12; NN=10; ST=2*NE+2*NN+2; MAXN=12
SPLITS=('train','dev_L3','test_L2','test_L3','test_L4','ID_state','OOD_structure')

def features(nodes,edges,action,n):
    x=np.asarray(nodes,dtype=np.float32)
    a=np.asarray(edges,dtype=np.float32).reshape(n,n)
    ii,jj=np.indices((n,n)); ca=float(x[action]);
    aa=(a@a)/max(1,n-1)
    indeg=a.sum(0)/max(1,n-1);outdeg=a.sum(1)/max(1,n-1)
    e=np.stack([a,a.T,x[ii],x[jj],(ii==action).astype('f'),(jj==action).astype('f'),aa,a[action,ii],a[jj,action],np.full((n,n),ca),np.broadcast_to(outdeg[:,None],(n,n)),np.broadcast_to(indeg[None,:],(n,n))],axis=-1).astype('f')
    nd=np.stack([x,(np.arange(n)==action).astype('f'),a[action,:],a[:,action],(a.T@x)/max(1,n-1),(a@x)/max(1,n-1),aa[action,:],np.full(n,ca,dtype='f'),indeg,outdeg],axis=-1).astype('f')
    assert e.shape==(n,n,NE) and nd.shape==(n,NN)
    return e,nd

def moment(history,k,n):
    ue=np.zeros(NE,dtype='f');de=np.zeros(NE,dtype='f');un=np.zeros(NN,dtype='f');dn=np.zeros(NN,dtype='f');fr_e=0.;fr_n=0.;
    ec=0;nc=0
    diag=~np.eye(n,dtype=bool)
    for trans in history[-k:]:
        ee,no=features(trans['nodes_before'],trans['edges_before'],trans['action'],n)
        ed=np.bitwise_xor(np.asarray(trans['edges_before'],dtype='i'),np.asarray(trans['edges_after'],dtype='i')).reshape(n,n)[diag].astype('f')
        nd=np.bitwise_xor(np.asarray(trans['nodes_before'],dtype='i'),np.asarray(trans['nodes_after'],dtype='i')).astype('f')
        ve=ee[diag]
        ue+=ve.sum(0);de+=(ve*ed[:,None]).sum(0);un+=no.sum(0);dn+=(no*nd[:,None]).sum(0)
        fr_e+=ed.sum();fr_n+=nd.sum();ec+=len(ed);nc+=n
    return np.concatenate([ue/max(ec,1),de/max(ec,1),[fr_e/max(ec,1)],un/max(nc,1),dn/max(nc,1),[fr_n/max(nc,1)]],axis=0).astype('f')

def pack_row(item,lab,k):
    n=int(item['n_nodes']); a=int(item['future_actions'][0]);
    xe,xn=features(item['query_nodes'],item['query_edges'],a,n)
    edges=np.asarray(item['query_edges'],dtype='i').reshape(n,n)
    nd=np.asarray(item['query_nodes'],dtype='i')
    ye=(edges ^ np.asarray(lab['future_edges'][0],dtype='i').reshape(n,n)).astype('f')
    yn=(nd ^ np.asarray(lab['future_nodes'][0],dtype='i')).astype('f')
    ep=np.zeros((MAXN,MAXN,NE),dtype='f');npad=np.zeros((MAXN,NN),dtype='f')
    yp_e=np.zeros((MAXN,MAXN),dtype='f');yp_n=np.zeros(MAXN,dtype='f')
    mask_e=np.zeros((MAXN,MAXN),dtype='f');mask_n=np.zeros(MAXN,dtype='f')
    ep[:n,:n]=xe;npad[:n]=xn;yp_e[:n,:n]=ye;yp_n[:n]=yn
    mask_e[:n,:n]=1-np.eye(n,dtype='f');mask_n[:n]=1
    return moment(item['history'],k,n),ep,npad,yp_e,yp_n,mask_e,mask_n

class LawNeuralPatch(nn.Module):
    def __init__(self):
        super().__init__()
        self.infer=nn.Sequential(nn.Linear(ST,64),nn.ReLU(),nn.Linear(64,32),nn.Tanh())
        self.edge=nn.Sequential(nn.Linear(NE+32,64),nn.ReLU(),nn.Linear(64,64),nn.ReLU(),nn.Linear(64,1))
        self.node=nn.Sequential(nn.Linear(NN+32,64),nn.ReLU(),nn.Linear(64,64),nn.ReLU(),nn.Linear(64,1))
    def forward(self,s,xe,xn):
        z=self.infer(s)
        e=self.edge(torch.cat((xe,z[:,None,None,:].expand(-1,MAXN,MAXN,-1)),dim=-1)).squeeze(-1)
        n=self.node(torch.cat((xn,z[:,None,:].expand(-1,MAXN,-1)),dim=-1)).squeeze(-1)
        return e,n

def load_data():
    def read(name):
        with open(DATA/name,encoding='utf8') as f:return [json.loads(x) for x in f]
    xs=read('N2_MODEL_INPUTS.jsonl'); labs=read('N2_PRIVATE_LABELS.jsonl');metas=read('N2_PRIVATE_EPISODE_META.jsonl')
    assert len(xs)==len(labs)==len(metas)==2368
    assert all(x['episode_id']==y['episode_id']==m['episode_id'] for x,y,m in zip(xs,labs,metas))
    assert all(x['split']==m['split'] for x,m in zip(xs,metas))
    return xs,labs,metas

def make_bundle(xs,ys,ms,indices,k):
    rows=[pack_row(xs[i],ys[i],k) for i in indices]
    arrs=[np.stack([r[j] for r in rows]) for j in range(7)]
    return tuple(torch.from_numpy(a) for a in arrs)

def get_indices(ms,split):return [i for i,m in enumerate(ms) if m['split']==split]

def train_model(seed,arm,bundle,eval_bundles,train_mean):
    torch.manual_seed(seed)
    model=LawNeuralPatch()
    params=sum(x.numel() for x in model.parameters())
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    rnd=np.random.default_rng(seed)
    s,xe,xn,ye,yn,me,mn=bundle
    last=[]
    t0=time.perf_counter()
    for step in range(240):
        idx=torch.from_numpy(rnd.choice(len(s),size=48,replace=False))
        ss=s[idx]
        if arm=='history_shuffled_matched':
            ix=torch.randperm(len(idx))
            while torch.any(ix==torch.arange(len(idx))):
                ix=torch.randperm(len(idx))
            ss=ss[ix]
        oe,on=model(ss,xe[idx],xn[idx])
        le=F.binary_cross_entropy_with_logits(oe,ye[idx],reduction='none')
        ln=F.binary_cross_entropy_with_logits(on,yn[idx],reduction='none')
        loss=(le*me[idx]).sum()/me[idx].sum()+(ln*mn[idx]).sum()/mn[idx].sum()
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step()
        if step in (0,39,119,239):last.append({'step':step+1,'loss':round(loss.item(),7)})
    time_s=time.perf_counter()-t0
    ckpt=ROOT/'N3_WEIGHTS'/f'N3_{arm}_seed{seed}_step240.pt'
    torch.save({'state_dict':model.state_dict(),'seed':seed,'arm':arm,'step':240,'optimizer_updates':240,'protocol_sha256':hashlib.sha256((ROOT/'N3_PROTOCOL_PRE_REGISTERED.json').read_bytes()).hexdigest()},ckpt)
    res={'seed':seed,'arm':arm,'parameters':params,'train_seconds':round(time_s,3),'train_loss_points':last,'checkpoint':ckpt.name,'checkpoint_sha256':hashlib.sha256(ckpt.read_bytes()).hexdigest(),'splits':{}}
    model.eval()
    for split,(en,meta) in eval_bundles.items():
        metric=evaluate(model,en,meta,arm,train_mean)
        res['splits'][split]=metric
    return res

@torch.no_grad()
def evaluate(model,bundle,meta,arm,mean):
    hist,xe,xn,ye,yn,me,mn=bundle
    hit=[];falsewrites=0;misses=0;tp=0;true_total=0;pred_total=0;bit_right=0;bit_total=0
    law={}
    for i in range(0,len(hist),64):
        h=hist[i:i+64]
        if arm=='history_shuffled_matched':h=mean.expand_as(h)
        oe,on=model(h,xe[i:i+64],xn[i:i+64])
        p_e=(oe>0).float();p_n=(on>0).float()
        mask_e=me[i:i+64];mask_n=mn[i:i+64]
        same=(((p_e-ye[i:i+64]).abs()*mask_e).sum((1,2))==0)&(((p_n-yn[i:i+64]).abs()*mask_n).sum(1)==0)
        hit.extend(same.int().tolist())
        pe=int((p_e*mask_e).sum().item()+(p_n*mask_n).sum().item())
        tr=int((ye[i:i+64]*mask_e).sum().item()+(yn[i:i+64]*mask_n).sum().item())
        t=int((p_e*ye[i:i+64]*mask_e).sum().item()+(p_n*yn[i:i+64]*mask_n).sum().item())
        pred_total+=pe;true_total+=tr;tp+=t
        bit_total+=int(mask_e.sum().item()+mask_n.sum().item())
        bit_right+=int((((p_e==ye[i:i+64]).float()*mask_e).sum()+((p_n==yn[i:i+64]).float()*mask_n).sum()).item())
    assert len(hit)==len(meta)
    for m,h in zip(meta,hit):law.setdefault(m['law_key'],[]).append(h)
    denom=len(hit)
    return {'exact':sum(hit),'denom':denom,'full_exact_rate':sum(hit)/denom, 'macro_law_exact':sum(sum(v)/len(v) for v in law.values())/len(law), 'laws':len(law), 'per_law':{k:sum(v) for k,v in law.items()},'per_episode':hit,'bit_correct':bit_right,'bit_total':bit_total,'bit_accuracy':bit_right/bit_total,'changed_tp':tp,'changed_pred':pred_total,'changed_true':true_total,'changed_f1':2*tp/(pred_total+true_total) if pred_total+true_total else 1.,'false_writes':pred_total-tp,'missed_writes':true_total-tp}

def main():
    args=argparse.ArgumentParser();args.add_argument('--mode',choices=['preflight','run'],required=True);args.add_argument('--seed',type=int);args.add_argument('--arm',choices=['history_matched','history_shuffled_matched']);a=args.parse_args()
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    xs,ys,ms=load_data()
    if a.mode=='preflight':
        assert len(xs)==2368
        x=xs[0];y=ys[0]
        t=pack_row(x,y,8)
        assert len(t)==7 and t[0].shape==(ST,)
        n=x['n_nodes']; assert np.all(t[5][n:]==0)
        model=LawNeuralPatch(); s,xe,xn,ye,yn,me,mn=map(lambda q:torch.from_numpy(q[None]),t)
        out=model(s,xe,xn); loss=((out[0]*me).sum()+(out[1]*mn).sum());loss.backward()
        assert all(torch.isfinite(g.grad).all() for g in model.parameters() if g.grad is not None)
        print('PREFLIGHT_OK',{'episodes':len(xs),'input_moment_size':ST,'params':sum(v.numel() for v in model.parameters()),'first_shapes':[list(z.shape) for z in t]})
        return
    assert a.seed in (17,29,43) and a.arm
    t0=time.time()
    train_idx=get_indices(ms,'train')
    train=make_bundle(xs,ys,ms,train_idx,8)
    mean=train[0].mean(0,keepdim=True)
    eval_splits=('dev_L3','test_L2','test_L3','test_L4','ID_state','OOD_structure')
    e={}
    for split in eval_splits:
        ids=get_indices(ms,split)
        e[split]=(make_bundle(xs,ys,ms,ids,8),[ms[i] for i in ids])
    res=train_model(a.seed,a.arm,train,e,mean)
    res['preprocessing_time_included_in_training_s']=False
    res['total_wall_seconds']=round(time.time()-t0,2)
    dest=ROOT/'N3_RESULTS'/f'N3_{a.arm}_seed{a.seed}.json';dest.write_text(json.dumps(res,ensure_ascii=False,indent=2,sort_keys=True))
    print(json.dumps({'seed':a.seed,'arm':a.arm,'param':res['parameters'],'train_seconds':res['train_seconds'],'wall':res['total_wall_seconds'],'L3':{k:v for k,v in res['splits']['test_L3'].items() if k in ('exact','denom','macro_law_exact','changed_f1')}, 'devL3':res['splits']['dev_L3']['exact'],'L2':res['splits']['test_L2']['exact']},ensure_ascii=False),flush=True)

if __name__=='__main__':main()
