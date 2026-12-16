# E2-JSON: does a JSON output rule lower task accuracy?

Our own version of "E2": the same task prompt, with exactly one output-instruction line changed per condition ("arm").
We measure accuracy (A) and format compliance (B) on MATH-500, for open models with thinking off and on.


## Files
| file | what |
|---|---|
| `arms.py` | all conditions: exact prompt text, JSON schemas, the two-pass prompt |
| `run.py` | sends each (problem, arm) to an OpenAI-compatible vLLM server; resumable; one JSONL row per call in `results/<config>.jsonl` |
| `grade.py` | strict + lenient answer extraction, math-verify equivalence, paired bootstrap drop vs `base` |

## Design (fixed before running)
- **Data:** HuggingFaceH4/MATH-500, levels 3-5 (367 problems), shuffled with `random.Random(0)`, first 200.
- **Task prompt (all arms):** `Solve the following math problem.\n\n{problem}`; system prompt `You are a helpful assistant. <arm line>`.
- **Arms:** `base`, `neutral` (irrelevant sentence of similar length), `concise` (link to Kanav's concision result),
  `json_answer_only`, `json_answer_first`, `json_reason_first` (JSON requested in the prompt),
  `schema_answer_only`, `schema_reason_first` (same prompt + JSON enforced by vLLM structured outputs),
  `two_pass` (reuse the `base` answer, then a 2nd thinking-off call converts it to `{"answer": ...}`).
- **Models / configs:** `q35_off|on` = Qwen/Qwen3.5-35B-A3B (FP8), `q4b_off|on` = Qwen/Qwen3.5-4B;
  thinking via `chat_template_kwargs={"enable_thinking": ...}`.
- **Sampling:** Qwen recommended. Thinking: T=0.6, top_p=0.95; non-thinking: T=0.7, top_p=0.8; top_k=20; seed=0;
  max_tokens=16000 (truncations are recorded as `finish == "length"`).
- **Scoring:** strict = follows the arm's format exactly; lenient = best-effort extraction (JSON anywhere,
  `"answer":` regex, `\boxed{}`, `Final answer:`). Correctness via `math-verify` 0.9.0. Main metric = lenient accuracy;
  drop vs `base` in pp with a paired bootstrap 95% CI (5000 resamples, seed 0).

## Known caveats
- With thinking on, vLLM-enforced JSON (schema arms) suppresses the thinking block **unless the server runs with
  `--reasoning-parser qwen3`**.
- Qwen3.5 occasionally writes reasoning even with thinking off; `thinking_words` records it.

## Reproduce
Any machine with a GPU and vLLM:
```bash
vllm serve Qwen/Qwen3.5-4B --reasoning-parser qwen3 --max-model-len 20480 --max-num-seqs 64 --port 8000
pip install openai==3.46.0 datasets==5.1.0 math-verify==0.9.0 numpy pandas
VLLM_URL=http://localhost:8000/v1 python run.py --config q4b_off   # then q4b_on
python grade.py results/q4b_*.jsonl
```
Python 3.11.17, openai 3.46.0, datasets 5.1.0, math-verify 0.9.0, numpy 2.4.6, pandas 3.1.1, vLLM 0.31.0 (server).
