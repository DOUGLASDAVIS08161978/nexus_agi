# Chinese and Japanese AI research sources

The package is an original, standard-library implementation of limited evaluation and proposal-management concepts. No upstream source files, model weights, or benchmark datasets were copied. License observations below apply to the repository metadata at review time; individual model weights, datasets, and subdirectories can have separate terms.

| Region / project | Repository | Relevant research | Observed license | Decision |
|---|---|---|---|---|
| China — DeepSeek | https://github.com/deepseek-ai/DeepSeek-R1 | Reasoning-focused RL, distilled model evaluation, training lessons | MIT for code and R1 weights as stated in README; derivative model families retain upstream terms | Research design reference; no model or weights bundled. |
| China — Alibaba Qwen | https://github.com/QwenLM/Qwen-Agent | Tool calling, MCP, planning, RAG, code-interpreter examples | Apache-2.0 | Tool-use patterns reviewed; no framework runtime copied. Qwen model terms are separate. |
| China — Tsinghua / Zhipu | https://github.com/THUDM/slime | RL post-training, rollout/verifier feedback, training pipeline | Apache-2.0 | High-value future training adapter; GPU/distributed infrastructure not included. |
| China — Shanghai AI Lab | https://github.com/InternLM/xtuner | Fine-tuning and large MoE training | Apache-2.0 | Training-system reference only; not suitable for this standard-library digital simulator as a dependency. |
| China — OpenCompass | https://github.com/open-compass/opencompass | Cross-model, reasoning, coding, science, safety, and multimodal evaluation | Apache-2.0 | Evaluation methodology reviewed; full benchmark stack not imported. |
| Japan — Sakana AI | https://github.com/SakanaAI/ShinkaEvolve | Sample-efficient evolutionary search with verifier-driven program improvement | Apache-2.0 | Adapted idea into text-only proposal ledger and human-reviewed candidate process; generated programs never executed. |
| Japan — Sakana AI | https://github.com/SakanaAI/AI-Scientist-v3 | Multi-stage agentic research, ablations, sealed final evaluation | Apache-2.0 | Adopted separation of selection and final evaluation; no agent executor imported. |
| Japan — LLM-jp | https://github.com/llm-jp/llm-jp-eval | Japanese LLM multi-dataset evaluation and reporting | Apache-2.0 | Added language/category-stratified evaluation primitives; no datasets copied. |
| Japan — PFN | https://github.com/pfnet-research/jfbench | Japanese instruction following, constraint satisfaction, SFT/DPO/GRPO data workflows | MIT | Inspired separate required-term metric; no benchmark examples copied. |
| Japan — PFN | https://github.com/pfnet-research/japanese-simpleqa | Japanese factuality evaluation | Apache-2.0 | Added factual category reporting; no questions or answers copied. |

## Important constraints

- This is a targeted sample of public repositories, not an exhaustive search of every Chinese or Japanese AI repository.
- DeepSeek-R1 README distinguishes code/weights from derived Qwen/Llama model license terms; check the exact artifact before using it.
- Sakana AI Scientist source license is a specialized Responsible-AI-derived license in earlier releases; this integration does not import that code. AI-Scientist-v3 is separately Apache-2.0.
- Benchmark datasets may have their own terms, restrictions, or non-commercial conditions. No benchmark data are bundled here.
- The evaluator uses string equality and explicit required-term checks. It is a transparent baseline, not a semantic judge or a replacement for OpenCompass, LLM-jp evaluation, JFBench, or Japanese SimpleQA.
- No model weights, CUDA/GPU stack, RL trainer, arbitrary program execution, automatic self-modification, or deployment are included.
