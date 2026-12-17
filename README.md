# Constrangler: our code for the COMS 4705 final project

How rules about what a model *says* (output format, banned words, banned function names, length limits) change what it *does*: accuracy, the code it writes, and how long it thinks.

## Layout

| folder | what |
|---|---|
| `mention_ban/` | **Main study.** "Explain your code, but don't name function X" (code may still use X). Prompting runs on HumanEval+/MBPP+ and BigCodeBench-Hard, SWE-bench with an agent, and training to fix it (DPO, GRPO). See `mention_ban/README.md`. |
| `concision_dpo/` | DPO on a word-limit rule (Qwen3.5-4B, GSM8K/MATH training, MATH-500/GSM8K/HumanEval+ eval). |
| `code_rules/` | HumanEval+/MBPP+/EvalPerf runner and scorers for the earlier code rules (word ban, resource instructions). Also used by the mention-ban code. |
| `json_rule/` | JSON output rule on MATH-500 (thinking off/on, thinking-budget sweep). See `json_rule/README.md`. |
| `communication/` | Communication study (Kanav Arora): CommShift settings, Solver--Communicator, telecom replays and coding programs, with scored data. Offline reproduction: `python3 communication/reproduce.py`; report figures: `python tools/figures.py`. See `communication/README.md`. |
| `josef/` | Work-note study on SWE-bench Verified (Josef Sarfati Korich): note-instruction runners, length control, prompt router and offline analysis. See `josef/README.md`. |

## Setup

```bash
pip install -r requirements.txt
source env.sh          # puts the shared modules on PYTHONPATH
```

Generation scripts talk to an OpenAI-compatible server (vLLM or llama.cpp) at `VLLM_URL` (default `http://localhost:8000/v1`), e.g.

```bash
vllm serve Qwen/Qwen3.5-4B --served-model-name Qwen/Qwen3.5-4B --reasoning-parser qwen3 --max-model-len 40960
```

Models used: Qwen3.5-4B, Qwen3.5-35B-A3B (FP8), Gemma 4 26B-A4B (q4_0 GGUF, llama.cpp), DeepSeek V4.1 Flash (Vertex AI). Training (DPO, GRPO) needs one GPU with ~48 GB. Run each script from its own folder; outputs go to `results/`, `data*/` and `runs/` there (not included in the repo).
