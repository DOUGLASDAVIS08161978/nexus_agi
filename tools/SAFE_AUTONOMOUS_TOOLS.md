# Safe autonomous tools

Nexus can create and choose small utility tools autonomously using `SafeToolRuntime`.
The runtime stores tool definitions and execution history in SQLite and supports
composable, declarative JSON pipelines. It does **not** execute generated source,
shell commands, imports, arbitrary file operations, or network requests.

```python
from tools import SafeToolRuntime

runtime = SafeToolRuntime()  # default: ~/.nexus_agi/safe_tools.sqlite3
runtime.create_tool({
    "name": "text_summary",
    "description": "count words and normalize text",
    "inputs": {"text": "string"},
    "steps": [
        {"id": "count", "op": "text.words", "args": {"text": {"$input": "text"}}},
        {"id": "normalized", "op": "text.lower", "args": {"text": {"$input": "text"}}},
    ],
    "output": {"words": {"$step": "count"}, "normalized": {"$step": "normalized"}},
})

# Select a matching local tool and invoke it with its declared inputs.
result = runtime.autonomous_use(
    "count words and lowercase this text",
    {"text": "Hello Nexus"},
)
print(result)
```

Supported operations: `text.words`, `text.lower`, `text.contains`, `text.truncate`,
`math.sum`, `math.mean`, `math.min`, `math.max`, `list.unique`, `list.count`, and
`json.get`. Every pipeline is validated before storage and bounded by limits on
specification size, step count, input/result size, nesting, and collection size.

The `autonomous_use` method only selects among already registered tools using
name/description token overlap. It never invents or runs executable code. Add a
new operation only by reviewing and implementing a safe, bounded function in
`tools/safe_tool_runtime.py`; do not pass model-generated Python to `exec`,
`eval`, or an in-process module loader. Higher-impact capabilities such as
network access, publishing, payments, blockchain transactions, or filesystem
writes should remain separate tools with explicit authorization and auditing.

Run the offline tests with:

```bash
python -m unittest tests.test_safe_tool_runtime
```
