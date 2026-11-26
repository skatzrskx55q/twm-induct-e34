"""Vectorized label-authoring accelerator, independently checked against frozen N2 transition.
Batch dimension B; does not participate in neural inference. No trainable parameters.
"""
import numpy as np

def step_batch(nodes,edges,actors,law):
    B,n=nodes.shape
    assert n==4 and edges.shape==(B,n,n) and actors.shape==(B,)
    nodes=nodes.astype(np.uint8);edges=edges.astype(np.uint8)
    ii=np.arange(n)[None,:,None];jj=np.arange(n)[None,None,:]
    acts=actors[:,None,None]
    x=nodes
    e=edges
    tw=(e.astype(np.int16)@e.astype(np.int16))>0
    ed={'edge':e!=0,'reverse_edge':e.transpose(0,2,1)!=0,
        'src_on':np.broadcast_to(x[:,:,None]>0,(B,n,n)),
        'dst_on':np.broadcast_to(x[:,None,:]>0,(B,n,n)),
        'src_actor':np.broadcast_to(ii==acts,(B,n,n)),
        'dst_actor':np.broadcast_to(jj==acts,(B,n,n)),
        'twohop':tw,
        'actor_to_src':np.broadcast_to(e[np.arange(B),actors,:][:,:,None]>0,(B,n,n)),
        'dst_to_actor':np.broadcast_to(e[np.arange(B),:,actors][:,None,:]>0,(B,n,n)),
        'edge_threehop':(e.astype(np.int16)@e.astype(np.int16)@e.astype(np.int16))>0}
    expr=law['edge']
    operator={'and':np.logical_and,'or':np.logical_or,'xor':np.logical_xor}[expr['op']]
    flips=operator(ed[expr['p']],ed[expr['q']]).astype(np.uint8)
    flips[:,np.arange(n),np.arange(n)]=0
    next_edges=e^flips
    inc=next_edges.transpose(0,2,1).astype(np.int16)@x.astype(np.int16)[...,None]
    out=next_edges.astype(np.int16)@x.astype(np.int16)[...,None]
    tw2=next_edges.astype(np.int16)@next_edges.astype(np.int16)
    nd={'self_on':x>0,'is_actor':np.arange(n)[None,:]==actors[:,None],
        'from_actor':next_edges[np.arange(B),actors,:]>0,
        'to_actor':next_edges[np.arange(B),:,actors]>0,
        'incoming_on':inc[...,0]>0,'outgoing_on':out[...,0]>0,
        'twohop_actor':tw2[np.arange(B),actors,:]>0,
        'actor_on':np.broadcast_to(x[np.arange(B),actors,None]>0,(B,n)),
        'node_two_or_more_incoming_on':inc[...,0]>=2}
    expr=law['node'];op={'and':np.logical_and,'or':np.logical_or,'xor':np.logical_xor}[expr['op']]
    node_flips=op(nd[expr['p']],nd[expr['q']]).astype(np.uint8)
    return x^node_flips,next_edges

def validate_batch(used,transition):
    rng=np.random.default_rng(913);n=4
    for u in used:
        B=96;nodes=rng.binomial(1,.5,(B,n)).astype(np.uint8);edges=rng.binomial(1,.5,(B,n,n)).astype(np.uint8);edges[:,range(n),range(n)]=0
        actors=rng.integers(0,n,size=B);n1,e1=step_batch(nodes,edges,actors,u['law'])
        for k in range(B):
            nn,ee=transition(nodes[k].tolist(),edges[k].reshape(-1).tolist(),int(actors[k]),n,u['law'])
            assert nn==n1[k].tolist() and ee==e1[k].reshape(-1).tolist(),(u['law_index'],k)
    return len(used)*96
