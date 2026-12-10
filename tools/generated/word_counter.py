"""Auto-forged by Nexus ToolForge (pure-Python tool).
Count words and characters in params['text'].
Generated 2026-12-09T20:00:22.356043+00:00. Stdlib only; no file, network or shell access.
"""
from typing import Any as _Any, Dict as _Dict
import json as _json
import math as _math
import re as _re
import datetime as _datetime


def run_tool(params: _Dict[str, _Any]) -> _Dict[str, _Any]:
    text = str(params.get('text', ''))
    return {'success': True, 'data': {'words': len(text.split()), 'chars': len(text)}}

