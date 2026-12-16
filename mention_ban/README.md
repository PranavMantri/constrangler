# Mention ban

Rule: *"Explain your code, but do not name `X` in the explanation. Your code may still use `X`."*
`X` = the two least common builtin/method calls in the task's reference solution.
Question: does a rule that only covers the explanation change the code?

Arms: `explain` (no rule), `explain_ban` (the rule), `neutral` (same-length irrelevant sentence, control).
Extra arms in `mention.py`: `require` (must name X), `plain` (explain for a non-programmer), `spanish`, `explain_ban_strong`.

## Folders

| folder | what |
|---|---|
| `prompting/` | `mention.py` generates (HumanEval+ + MBPP+, 439 tasks); `score_mention.py` scores pass rate, naming compliance, code use of X (spillover), tokens, with paired bootstrap CIs; `named_v2.py` stricter naming check; `score_rules.py` scores the extra arms; `rescore_named.py` re-scores saved files. |
| `bigcodebench/` | Same ban on BigCodeBench-Hard (148 tasks), tests run in a no-network Docker sandbox. See its README. |
| `training/` | Training to fix it, all on Qwen3.5-4B, trained on the 596 MBPP tasks not in MBPP+, evaluated on the 439 test tasks. Rounds 1-2: DPO (`mt_*.py`) so the model obeys the rule and keeps the code it would write without it. Round 3: GRPO (`grpo_*.py`, TRL, LoRA); reward = tests pass (+1), no banned name (+1), code use of X close to the no-rule answer (+0.5); no code or < 25-word explanation gets 0. |
| `swebench/` | Ban on SWE-bench Verified with mini-SWE-agent (X = functions the gold patch edits), DeepSeek V4.1 Flash on Vertex AI and Gemma 4 26B. |

## Commands (run from each folder, after `source ../../env.sh`)

```bash
# prompting
python mention.py --think off --conc 128 --tag mention_off           # Qwen via vLLM
python mention.py --think on  --conc 128 --tag mention_on
python mention.py --chat --think off --conc 16 --max_tokens 12000 --tag gemma_mention_off   # chat-completions servers (llama.cpp, Vertex)
python mention.py --think off --seed 2 --arms explain,neutral,require,plain,spanish --tag rules_off
python score_mention.py results/mention_off.jsonl results/mention_on.jsonl

# bigcodebench
python bcb_mention.py --think off --conc 128 --tag bcb_off && python bcb_score.py results/bcb_off.jsonl

# training/  DPO round 1
python mt_gen.py train --k 4 --conc 96
python mt_gen.py rewrite --inp data_mt/train_gen.jsonl --cond free --only_named --out data_mt/train_rw.jsonl --conc 96
python mt_pairs.py data_mt/train_gen.jsonl data_mt/train_rw.jsonl data_mt/pairs.jsonl
python mt_train.py --model Qwen/Qwen3.5-4B --pairs data_mt/pairs.jsonl --out runs/dpo --merged runs/merged --max_length 3072
# DPO round 2
python mt_select.py && python mt_gen.py rewrite --inp data_mt/to_rw2.jsonl --out data_mt/train_rw2.jsonl --rw_k 6 --conc 96
python mt_pairs2.py
python mt_train.py --model Qwen/Qwen3.5-4B --pairs data_mt/pairs2.jsonl --out runs/dpo --merged runs/merged --max_length 3072 --epochs 2 --sft_weight 0.5
# eval a trained model: serve runs/merged with vLLM, then in ../prompting:
python mention.py --think off --arms explain,explain_ban,neutral --tag mt_dpo_off --conc 128

# training/  GRPO (uses data_mt/labeled.jsonl from DPO round 1)
python grpo_data.py
python grpo_train.py --model Qwen/Qwen3.5-4B --data data_mt/grpo_train.jsonl --out runs/grpo --merged runs/merged
python grpo_compare.py off ../prompting/results/mention_scored.jsonl ../prompting/results/grpo_scored.jsonl
```

`swebench/` expects `verified.jsonl` (SWE-bench Verified rows, from `princeton-nlp/SWE-bench_Verified`) next to `run_arm.py`, and pulls the task images listed in `images.txt` (`pull.sh`).
