"""Exact combinatorial algorithms with independently checkable optimality certificates."""
from collections import deque
from dataclasses import dataclass


def minimum_assignment(costs):
    """Shortest augmenting path algorithm for rectangular assignment with optional forbidden cells."""
    n=len(costs);m=len(costs[0])
    u=[0]*(n+1);v=[0]*(m+1);owner=[0]*(m+1);previous=[0]*(m+1)
    for row in range(1,n+1):
        owner[0]=row
        column=0
        slack=[None]*(m+1)
        used=[False]*(m+1)
        while True:
            used[column]=True
            current=owner[column]
            delta=None
            next_column=0
            for j in range(1,m+1):
                if used[j]:continue
                cost=costs[current-1][j-1]
                if cost is not None:
                    reduced=cost-u[current]-v[j]
                    if slack[j] is None or reduced<slack[j]:
                        slack[j]=reduced
                        previous[j]=column
                if slack[j] is not None and (delta is None or slack[j]<delta):
                    delta=slack[j]
                    next_column=j
            if delta is None:
                # No outgoing edge from this alternating tree reaches a free column.
                return {'deficient_rows':sorted(owner[j]-1 for j in range(m+1) if used[j]),
                        'neighbor_columns':[j-1 for j in range(1,m+1) if used[j]]}
            for j in range(m+1):
                if used[j]:
                    u[owner[j]]+=delta
                    v[j]-=delta
                elif slack[j] is not None:
                    slack[j]-=delta
            column=next_column
            if owner[column]==0:break
        while column:
            parent=previous[column]
            owner[column]=owner[parent]
            column=parent
    assignment=[0]*n
    for j in range(1,m+1):
        if owner[j]:assignment[owner[j]-1]=j-1
    return {'assignment':assignment,'cost':sum(costs[i][j] for i,j in enumerate(assignment)),
            'row_potentials':u[1:],'column_potentials':v[1:]}


def verify_assignment(costs,result):
    n=len(costs);m=len(costs[0])
    if 'deficient_rows' in result:
        rows=set(result['deficient_rows'])
        neighbors=set(result['neighbor_columns'])
        return (bool(rows) and rows <= set(range(n)) and len(neighbors)<len(rows)
                and neighbors=={j for i in rows for j,c in enumerate(costs[i]) if c is not None})
    a=result['assignment'];u=result['row_potentials'];v=result['column_potentials'];cost=result['cost']
    return (len(a)==len(u)==n and len(v)==m and len(set(a))==n
            and all(0<=j<m and costs[i][j] is not None for i,j in enumerate(a)) and all(x<=0 for x in v)
            and all(u[i]+v[j]<=costs[i][j] for i in range(n) for j in range(m) if costs[i][j] is not None)
            and cost==sum(costs[i][j] for i,j in enumerate(a))==sum(u)+sum(v))


@dataclass
class Edge:
    target: int
    reverse: int
    residual: int


def maximum_flow(n,edges,source,sink):
    """Dinic's algorithm, preserving one flow value per input arc."""
    graph=[[] for _ in range(n)]
    originals=[]
    for a,b,capacity in edges:
        forward=Edge(b,len(graph[b]),capacity)
        reverse=Edge(a,len(graph[a]),0)
        graph[a].append(forward)
        graph[b].append(reverse)
        originals.append(forward)
    bound=sum(capacity for a,_,capacity in edges if a==source)
    value=0
    while True:
        level=[-1]*n
        level[source]=0
        q=deque([source])
        while q:
            a=q.popleft()
            for edge in graph[a]:
                if edge.residual and level[edge.target]<0:
                    level[edge.target]=level[a]+1
                    q.append(edge.target)
        if level[sink]<0:break
        cursor=[0]*n
        def send(a,amount):
            if not amount or a==sink:return amount
            while cursor[a]<len(graph[a]):
                edge=graph[a][cursor[a]]
                if edge.residual and level[edge.target]==level[a]+1:
                    pushed=send(edge.target,min(amount,edge.residual))
                    if pushed:
                        edge.residual-=pushed
                        graph[edge.target][edge.reverse].residual+=pushed
                        return pushed
                cursor[a]+=1
            return 0
        while pushed:=send(source,bound-value):
            value+=pushed
    return {'value':value,
            'edge_flows':[cap-edge.residual for (_,_,cap),edge in zip(edges,originals)],
            'source_cut':[i for i,x in enumerate(level) if x>=0]}


def verify_flow(n,edges,source,sink,result):
    flows=result['edge_flows'];cut=set(result['source_cut']);value=result['value']
    if len(flows)!=len(edges) or source not in cut or sink in cut or not cut<=set(range(n)):return False
    net=[0]*n
    for (a,b,cap),flow in zip(edges,flows):
        if not 0<=flow<=cap:return False
        net[a]+=flow
        net[b]-=flow
    return (all(x==(value if i==source else -value if i==sink else 0) for i,x in enumerate(net))
            and value==sum(cap for a,b,cap in edges if a in cut and b not in cut))


def assignment_stdio():
    import sys
    n=int(sys.stdin.readline())
    costs=[list(map(int,sys.stdin.readline().split())) for _ in range(n)]
    answer=minimum_assignment(costs)
    if not verify_assignment(costs,answer):raise ArithmeticError('Invalid assignment')
    print(answer['cost'])
    for row,col in enumerate(answer['assignment'],1):print(row,col+1)


def flow_stdio():
    import sys
    n,m=map(int,sys.stdin.readline().split())
    edges=[]
    for _ in range(m):
        a,b,capacity=map(int,sys.stdin.readline().split())
        if a!=b:edges.append((a-1,b-1,capacity))
    if n==1:
        print(0)
        return
    answer=maximum_flow(n,edges,0,n-1)
    if not verify_flow(n,edges,0,n-1,answer):raise ArithmeticError('Invalid flow')
    print(answer['value'])


def python_implementation(family, interface='library'):
    """Export only the trusted local solver and its corresponding certificate checker."""
    from inspect import getsource

    if family=='minimum_assignment':
        functions=(minimum_assignment,verify_assignment)
        imports=''
    elif family=='maximum_flow':
        functions=(Edge,maximum_flow,verify_flow)
        imports='from collections import deque\nfrom dataclasses import dataclass\n\n'
    else:
        raise ValueError('No standalone implementation for this family')
    source=imports+'\n\n'.join(getsource(function) for function in functions)
    if interface=='stdio':
        entry=assignment_stdio if family=='minimum_assignment' else flow_stdio
        source+='\n\n'+getsource(entry)+f"\nif __name__=='__main__':\n    {entry.__name__}()\n"
    elif interface!='library':raise ValueError('Unknown implementation interface')
    return source
