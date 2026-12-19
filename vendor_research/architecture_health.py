"""Dependency-graph health checks and regression gates.
Clean-room adaptation of architecture-health feedback-loop ideas observed in Sentrux (MIT).
Reports separate metrics, not a universal architecture-quality score.
"""
from __future__ import annotations
from collections import deque
from dataclasses import dataclass

@dataclass(frozen=True)
class GraphReport:
    node_count:int
    edge_count:int
    strongly_connected_components:int
    cyclic_components:int
    self_loops:int
    max_dependency_depth:int
    max_fan_in:int
    max_fan_out:int
    isolated_nodes:int
    edge_density:float

@dataclass(frozen=True)
class ArchitectureBaseline:
    report:GraphReport
    @classmethod
    def capture(cls, report): return cls(report)
    def compare(self,current,*,depth_tolerance=0,fanout_tolerance=0,density_tolerance=.05):
        if min(depth_tolerance,fanout_tolerance)<0 or density_tolerance<0: raise ValueError("tolerances must be non-negative")
        b=self.report; v=[]
        if current.cyclic_components>b.cyclic_components:v.append("cyclic_components_increased")
        if current.self_loops>b.self_loops:v.append("self_loops_increased")
        if current.max_dependency_depth>b.max_dependency_depth+depth_tolerance:v.append("dependency_depth_increased")
        if current.max_fan_out>b.max_fan_out+fanout_tolerance:v.append("max_fan_out_increased")
        if current.edge_density>b.edge_density+density_tolerance:v.append("edge_density_increased")
        return {"degraded":bool(v),"violations":tuple(v),"before":b,"after":current}

class DependencyGraph:
    """Bounded directed graph where A -> B means A depends on B."""
    def __init__(self,*,max_nodes=5000,max_edges=20000):
        if max_nodes<1 or max_edges<0:raise ValueError("graph bounds are invalid")
        self.max_nodes,self.max_edges=max_nodes,max_edges
        self._nodes=set();self._edges=set()
    def add_node(self,node):
        if not isinstance(node,str) or not node.strip():raise ValueError("node name must be non-empty")
        if node not in self._nodes and len(self._nodes)>=self.max_nodes:raise ValueError("node limit reached")
        self._nodes.add(node)
    def add_edge(self,source,target):
        if source not in self._nodes or target not in self._nodes:raise KeyError("both edge endpoints must be registered nodes")
        edge=(source,target)
        if edge not in self._edges and len(self._edges)>=self.max_edges:raise ValueError("edge limit reached")
        self._edges.add(edge)
    def analyze(self):
        nodes=sorted(self._nodes);adj={n:[] for n in nodes};rev={n:[] for n in nodes}
        indeg={n:0 for n in nodes};outdeg={n:0 for n in nodes}
        for a,b in sorted(self._edges):
            adj[a].append(b);rev[b].append(a);outdeg[a]+=1;indeg[b]+=1
        # Iterative Kosaraju SCC decomposition avoids recursion-depth failures.
        seen=set();finish=[]
        for start in nodes:
            if start in seen:continue
            stack=[(start,0)];seen.add(start)
            while stack:
                node,i=stack[-1]
                if i<len(adj[node]):
                    nxt=adj[node][i];stack[-1]=(node,i+1)
                    if nxt not in seen:seen.add(nxt);stack.append((nxt,0))
                else:finish.append(node);stack.pop()
        assigned=set();components=[]
        for start in reversed(finish):
            if start in assigned:continue
            comp=[];todo=[start];assigned.add(start)
            while todo:
                node=todo.pop();comp.append(node)
                for nxt in rev[node]:
                    if nxt not in assigned:assigned.add(nxt);todo.append(nxt)
            components.append(comp)
        comp_of={n:i for i,c in enumerate(components) for n in c}
        dag={i:set() for i in range(len(components))};di={i:0 for i in dag}
        for a,b in self._edges:
            x,y=comp_of[a],comp_of[b]
            if x!=y and y not in dag[x]:dag[x].add(y);di[y]+=1
        q=deque(i for i,v in di.items() if v==0);depth={i:0 for i in dag}
        while q:
            x=q.popleft()
            for y in sorted(dag[x]):
                depth[y]=max(depth[y],depth[x]+1);di[y]-=1
                if di[y]==0:q.append(y)
        loops={a for a,b in self._edges if a==b}
        cyclic=sum(1 for c in components if len(c)>1 or any(n in loops for n in c))
        n=len(nodes);density=len(self._edges)/(n*n) if n else 0.0
        isolated=sum(1 for x in nodes if indeg[x]==0 and outdeg[x]==0)
        return GraphReport(n,len(self._edges),len(components),cyclic,len(loops),
            max(depth.values(),default=0),max(indeg.values(),default=0),
            max(outdeg.values(),default=0),isolated,density)
