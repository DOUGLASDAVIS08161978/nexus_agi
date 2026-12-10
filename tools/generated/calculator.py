"""Auto-forged by Nexus ToolForge (pure-Python tool).
Safe arithmetic calculator: evaluates a math expression (numbers, + - * / ** % parentheses) and returns the result. Use this instead of doing arithmetic in your head.
Generated 2026-12-09T23:02:16.061792+00:00. Stdlib only; no file, network or shell access.
"""
from typing import Any as _Any, Dict as _Dict
import json as _json
import math as _math
import re as _re
import datetime as _datetime


def run_tool(params: _Dict[str, _Any]) -> _Dict[str, _Any]:
    import ast, operator
    ops = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod, ast.USub: operator.neg}
    def _ev(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in ops:
            return ops[type(n.op)](_ev(n.left), _ev(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in ops:
            return ops[type(n.op)](_ev(n.operand))
        raise ValueError("unsupported expression")
    expr = str(params.get("expression", "") or "2+2")
    result = _ev(ast.parse(expr, mode="eval").body)
    return {"expression": expr, "result": result}

