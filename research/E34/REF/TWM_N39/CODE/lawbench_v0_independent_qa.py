"""Independent, pure-Python, per-bit oracle, no import of the reference transition evaluator."""
from __future__ import annotations

def act(x,y,op):
    if op=='and':return int(x and y)
    if op=='or':return int(x or y)
    if op=='xor':return int(bool(x)^bool(y))
    raise ValueError(op)

def step(nodes,edges,actor,n,law):
    m=[edges[k*n:(k+1)*n] for k in range(n)];n2=[*nodes];ed=[*edges]
    def edge_value(atom,i,j):
        if atom=='edge':return m[i][j]
        if atom=='reverse_edge':return m[j][i]
        if atom=='src_on':return nodes[i]
        if atom=='dst_on':return nodes[j]
        if atom=='src_actor':return int(i==actor)
        if atom=='dst_actor':return int(j==actor)
        if atom=='twohop':return int(any(m[i][k] and m[k][j] for k in range(n)))
        if atom=='actor_to_src':return m[actor][i]
        if atom=='dst_to_actor':return m[j][actor]
        if atom=='edge_threehop':return int(any(m[i][k] and m[k][l] and m[l][j] for k in range(n) for l in range(n)))
        raise ValueError(atom)
    e=law['edge']
    for i in range(n):
        for j in range(n):
            if i!=j:
                v=act(edge_value(e['p'],i,j),edge_value(e['q'],i,j),e['op'])
                ed[i*n+j]^=v
    after=[ed[k*n:(k+1)*n] for k in range(n)]
    def node_value(atom,i):
        if atom=='self_on':return nodes[i]
        if atom=='is_actor':return int(i==actor)
        if atom=='from_actor':return after[actor][i]
        if atom=='to_actor':return after[i][actor]
        if atom=='incoming_on':return int(any(after[j][i] and nodes[j] for j in range(n)))
        if atom=='outgoing_on':return int(any(after[i][j] and nodes[j] for j in range(n)))
        if atom=='twohop_actor':return int(any(after[actor][j] and after[j][i] for j in range(n)))
        if atom=='actor_on':return nodes[actor]
        if atom=='node_two_or_more_incoming_on':return int(sum(after[j][i]*nodes[j] for j in range(n))>=2)
        raise ValueError(atom)
    z=law['node']
    for i in range(n):n2[i]^=act(node_value(z['p'],i),node_value(z['q'],i),z['op'])
    return n2,ed
