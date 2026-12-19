"""Explicit adapter for emitting OMEGA research events into Nexus ARIA."""
from __future__ import annotations
from typing import Callable, Mapping, Any
class NexusResearchBridge:
    """Uses an injected ARIA event writer; never reaches into private internals."""
    def __init__(self,record_event:Callable[[str,Mapping[str,Any]],Any]|None=None): self._record_event=record_event
    def record(self,event_name:str,payload:Mapping[str,Any])->dict:
        if not event_name.strip(): raise ValueError("event_name is required")
        if self._record_event is None: return {"recorded":False,"reason":"no ARIA writer supplied"}
        result=self._record_event(event_name,dict(payload))
        return {"recorded":True,"writer_result":result}
