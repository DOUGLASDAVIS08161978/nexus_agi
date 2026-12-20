"""Original, dependency-free adapters inspired by public AI research patterns."""
from __future__ import annotations
from dataclasses import dataclass, asdict
from collections import defaultdict, deque
from typing import Any, Callable, Iterable, Mapping
import hashlib, json, math

@dataclass(frozen=True)
class Evidence:
    evidence_id: str
    source: str
    claim: str
    confidence: float
    excerpt: str = ""
    def __post_init__(self):
        if not self.evidence_id.strip() or not self.source.strip() or not self.claim.strip(): raise ValueError("evidence id, source and claim are required")
        if not 0.0 <= self.confidence <= 1.0: raise ValueError("confidence must be between 0 and 1")

class EvidenceLedger:
    """Append-only in-memory evidence ledger; hashes each record for audit."""
    def __init__(self): self._items, self._ids = [], set()
    def add(self, item: Evidence) -> str:
        if item.evidence_id in self._ids: raise ValueError("duplicate evidence id")
        self._items.append(item); self._ids.add(item.evidence_id)
        raw=json.dumps(asdict(item),sort_keys=True,separators=(",",":"))
        return hashlib.sha256(raw.encode()).hexdigest()
    def list(self): return list(self._items)

@dataclass(frozen=True)
class WorkflowStep:
    name: str
    run: Callable[[Mapping[str, Any]], Mapping[str, Any]]
    depends_on: tuple[str, ...] = ()
    requires_approval: bool = False

class BoundedWorkflow:
    """Deterministic DAG executor with explicit human-approval gates."""
    def __init__(self, steps: Iterable[WorkflowStep], max_steps: int = 32):
        items=list(steps); self.steps={s.name:s for s in items}
        if not items or len(items)>max_steps: raise ValueError("workflow step count outside bound")
        if len(self.steps)!=len(items): raise ValueError("duplicate workflow step")
        for s in items:
            if any(d not in self.steps for d in s.depends_on): raise ValueError(f"unknown dependency in {s.name}")
        indegree={n:0 for n in self.steps}; children=defaultdict(list)
        for n,s in self.steps.items():
            for d in s.depends_on: indegree[n]+=1; children[d].append(n)
        ready=deque(n for n in self.steps if indegree[n]==0); self.order=[]
        while ready:
            n=ready.popleft(); self.order.append(n)
            for child in children[n]:
                indegree[child]-=1
                if indegree[child]==0: ready.append(child)
        if len(self.order)!=len(self.steps): raise ValueError("workflow contains dependency cycle")
    def run(self, initial=None, approved_steps=()):
        state,status,approved=dict(initial or {}),{},set(approved_steps)
        for n in self.order:
            s=self.steps[n]
            if s.requires_approval and n not in approved: status[n]="approval_required"; continue
            if any(status.get(d)!="completed" for d in s.depends_on): status[n]="blocked_by_dependency"; continue
            result=s.run(dict(state))
            if not isinstance(result,Mapping): raise TypeError(f"step {n} must return mapping")
            state.update(result); status[n]="completed"
        return {"state":state,"status":status,"order":list(self.order)}

class GraphEvidenceIndex:
    """Bounded graph retrieval: lexical seed matches propagate over weighted edges."""
    def __init__(self,max_nodes=5000,max_edges=20000):
        self.max_nodes,self.max_edges=max_nodes,max_edges; self.nodes={}; self.edges=defaultdict(list); self.edge_count=0
    def add_node(self,node_id,text):
        if node_id not in self.nodes and len(self.nodes)>=self.max_nodes: raise ValueError("node limit reached")
        self.nodes[node_id]=text
    def add_edge(self,source,target,weight=1.0):
        if source not in self.nodes or target not in self.nodes: raise KeyError("edge endpoints must exist")
        if not 0.0<weight<=1.0: raise ValueError("edge weight must be in (0, 1]")
        if self.edge_count>=self.max_edges: raise ValueError("edge limit reached")
        self.edges[source].append((target,weight)); self.edge_count+=1
    def retrieve(self,query_terms,top_k=5,max_hops=2):
        if not 1<=top_k<=50 or not 0<=max_hops<=5: raise ValueError("retrieval bounds exceeded")
        terms={t.casefold() for t in query_terms if t.strip()}; scores=defaultdict(float); q=deque()
        for node,text in self.nodes.items():
            lexical=sum(1 for term in terms if term in text.casefold())
            if lexical: scores[node]=float(lexical); q.append((node,float(lexical),0))
        best={}
        while q:
            node,strength,depth=q.popleft()
            if depth>=max_hops: continue
            key=(node,depth)
            if strength<=best.get(key,-1): continue
            best[key]=strength
            for target,weight in self.edges.get(node,()):
                propagated=strength*weight*0.5
                if propagated>scores[target]: scores[target]=propagated; q.append((target,propagated,depth+1))
        return [{"node_id":n,"text":self.nodes[n],"score":v} for n,v in sorted(scores.items(),key=lambda x:(-x[1],x[0]))[:top_k]]

class DenseVectorIndex:
    """Brute-force cosine baseline; use FAISS for large-scale indexed search."""
    def __init__(self,dimension,max_vectors=10000):
        if dimension<1 or max_vectors<1: raise ValueError("dimension and max_vectors must be positive")
        self.dimension,self.max_vectors,self.vectors=dimension,max_vectors,{}
    def add(self,key,vector):
        v=tuple(float(x) for x in vector)
        if len(v)!=self.dimension or not all(math.isfinite(x) for x in v): raise ValueError("vector dimension mismatch or non-finite value")
        if key not in self.vectors and len(self.vectors)>=self.max_vectors: raise ValueError("vector limit reached")
        self.vectors[key]=v
    def search(self,query,top_k=5):
        q=tuple(float(x) for x in query)
        if len(q)!=self.dimension or not all(math.isfinite(x) for x in q): raise ValueError("query dimension mismatch or non-finite value")
        if not 1<=top_k<=100: raise ValueError("top_k outside bound")
        qn=math.sqrt(sum(x*x for x in q))
        if qn==0: raise ValueError("zero query vector has no cosine direction")
        out=[]
        for key,v in self.vectors.items():
            vn=math.sqrt(sum(x*x for x in v)); score=0.0 if vn==0 else sum(a*b for a,b in zip(q,v))/(qn*vn)
            out.append({"id":key,"score":score})
        return sorted(out,key=lambda x:(-x["score"],x["id"]))[:top_k]
