# Cookbook experiments

This directory is an experimental, standalone evaluation utility. It does not
change the Nexus runtime or call model providers. No performance improvement
has been established. Run from the repository root:

    python -m unittest discover -s cookbook_experiments -p 'test_*.py'

The paired comparison requires the same case IDs in both runs. Supply measured
latency, cost and pass/fail results from a controlled benchmark. Review
regressions individually even when aggregate pass rate improves.

## Research directions

- OpenAI Cookbook: https://github.com/openai/openai-cookbook
- Anthropic Claude Cookbooks: https://github.com/anthropics/claude-cookbooks
- Google Gemini Cookbook: https://github.com/google-gemini/cookbook

These are research references, not vendored dependencies. Check each upstream
license and specific example before adapting code. No upstream code has been
copied into this experiment.

## Next steps

1. Define representative Nexus tasks and a held-out evaluation set.
2. Establish baseline quality, latency and cost.
3. Prototype a provider-neutral router and retrieval adapter behind opt-in flags.
4. Compare paired results, investigate regressions, and only then consider
   integration with the existing runtime.
