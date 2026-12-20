from nexus_tool_fence import normalize_tool_fences, has_glued_fence
def test_glued_fence_fixed():
    src = "Running it now.```shell\nls -la\n```"
    assert has_glued_fence(src)
    out = normalize_tool_fences(src)
    assert "\n\n```shell\nls -la\n```" in out
def test_clean_fence_unchanged():
    src = "Running it now.\n\n```shell\nls -la\n```"
    assert not has_glued_fence(src)
    assert normalize_tool_fences(src) == src
def test_command_untouched():
    src = "Go.```bash\nrm -rf /tmp/x && echo done\n```"
    assert "rm -rf /tmp/x && echo done" in normalize_tool_fences(src)
