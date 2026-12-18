import os, tempfile
os.environ["NEXUS_TOOLS_DATA"] = tempfile.mkdtemp()
import nexus_tools as nt
def test_propose_approve_run():
    nt.propose_tool("doubler", "def double(x):\n    return x * 2", "double a number")
    try:
        nt.run_tool("doubler", "double", 21); assert False, "ran without approval"
    except PermissionError: pass
    nt.approve_tool("doubler", "Douglas")
    assert nt.run_tool("doubler", "double", 21) == 42
def test_forbidden_rejected():
    for bad in ["import os\ndef f():\n    return 1",
                "def f():\n    return eval('1')",
                "def f(x):\n    return x.__class__"]:
        try:
            nt.propose_tool("bad", bad, "bad"); assert False, bad
        except ValueError: pass
def test_only_approver():
    nt.propose_tool("adder", "def add(a, b):\n    return a + b", "add")
    try:
        nt.approve_tool("adder", "Stranger"); assert False
    except PermissionError: pass
def test_https_only():
    try:
        nt.fetch("http://example.com"); assert False
    except ValueError: pass
if __name__ == "__main__":
    test_propose_approve_run(); test_forbidden_rejected()
    test_only_approver(); test_https_only()
    print("nexus_tools tests: 4/4 passed")
