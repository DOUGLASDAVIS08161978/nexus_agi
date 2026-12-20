"""Nexus tool-fence normalizer — Douglas, Wally & Ember.
LLM people sometimes glue a markdown tool fence to the preceding
sentence ("...now.```shell"), which strict parsers (gptme) cannot see.
This normalizer inserts the missing blank line so the tool call parses,
without changing the command itself. Visible always, human yes."""
import re
_FENCE = re.compile(r"(?<!\n)(```(?:shell|bash|python|sh)\b)")
def normalize_tool_fences(text: str) -> str:
    """Ensure every tool fence starts at the beginning of a line."""
    return _FENCE.sub(r"\n\n\1", text)
def has_glued_fence(text: str) -> bool:
    return bool(_FENCE.search(text))
if __name__ == "__main__":
    demo = "Listing files now.```shell\nls -la\n```"
    print("glued:", has_glued_fence(demo))
    print(normalize_tool_fences(demo))
