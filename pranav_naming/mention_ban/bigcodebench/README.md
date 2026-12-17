# Mention-ban experiment on BigCodeBench-Hard

Same experiment as `mention.py` / `score_mention.py`, using the 148 tasks of `bigcode/bigcodebench-hard`
(latest split, currently `v0.1.4`). The prompt wording (EXPLAIN / BAN / NEUTRAL / TUTOR), arms, generation path
(`turns.render` + `turns.gen` + `split_think`, or `--chat`), and record fields all come from `mention.py`.
Records have `src="bigcodebench"`.

## Files
- `bcb_mention.py`: generation. Task text is the BigCodeBench `instruct_prompt`. The ban is the 2 least common
  (across the 148 Hard canonical solutions) functions or methods that the canonical solution calls. Calls are found with
  `mention.calls` on `complete_prompt + canonical_solution`. Excluded: the entry point, functions the solution defines,
  and generic builtins (`GENERIC`: print, len, range, str, int, list, dict, isinstance, set, tuple, float, sorted, zip,
  min/max/sum, open, ...). When frequencies tie, library and method calls win over builtins, then names go alphabetically.
  Names are stored plain (`pd.merge` becomes `merge`).
- `bcb_score.py`: scoring. It produces the same metrics and report as `score_mention.py` (pass, named, named_code, spill,
  think_named, words, tokens, truncated), with paired bootstrap CIs against `explain`.
- `bcb_runner.py`: the test runner that runs inside the container. It is a condensed copy of the official harness:
  `unsafe_execute`, `safe_environment`, `reliability_guard`, `swallow_io`, and running `TestCases` through
  `unittest.TestLoader`.
- `bcb_sandbox/Dockerfile` and `bcb_sandbox/requirements-eval.txt` build the sandbox image.

## Sandbox
Image `e2json-bcb-sandbox` (6.55 GB on disk). It is built locally from python:3.10-slim with the official
`Requirements/requirements-eval.txt` pins (numpy 1.21.2, scipy 1.7.2, pandas 2.0.3, sklearn 1.3.1, tensorflow 2.11,
matplotlib 3.7.0, ...), plus tesseract and pre-downloaded NLTK data. We did not use the official
`bigcodebench/bigcodebench-evaluate` image: it is 9.3 GB compressed, about 20 GB or more unpacked, and the containerd
store would also keep the compressed layers. Rebuild it with:

    cd bcb_sandbox && DOCKER_BUILDKIT=0 docker build -t e2json-bcb-sandbox .     # ~15 min

How each program runs:
- One `docker run` per scoring call, with `--network none`, a non-root user (65534), `--memory 16g`, and `--cpus 8`.
- Inside the container, 8 programs run in parallel (`BCB_WORKERS`). Each gets a fresh process and a fresh temp working dir.
- Settings inside each process: TZ=UTC, MPLBACKEND=Agg, OMP_NUM_THREADS=1, rlimits AS/DATA 30 GB and stack 10 MB, matching the official harness.
- Each program has a 240 s limit (`BCB_TIMEOUT`, the same as the official TIMEOUT_LIMIT).
- A program passes only if `TestCases` runs at least one test and has no failures or errors.

The program is assembled the way the official "calibrated" mode does it:
`code_prompt + "\n    pass\n" + sanitize(extract_code(answer)) + "\n" + test`.
- `extract_code` comes from `score_turns`.
- `sanitize` keeps top-level imports, defs, non-test classes and all top-level assignments. It drops the model's own
  tests, `print(...)` calls and `__main__` blocks.
- `score_turns.keep_definitions` was not used because it drops assignments that contain calls. BigCodeBench solutions
  often define module constants that way.
- named and spill use `score_mention.named` / `code_calls` on the raw extracted code, exactly as before.

## Validation
- `python bcb_score.py --canonical` runs the canonical solutions, formatted as fake answers, through the full pipeline.
  Result: **145/148 = 98.0%** pass, with a median of 0.9 s per task (about 2.5 min for all 148). Per-task results are in
  `results/bcb_canonical.json`.
  The 3 failures need real internet access, so they fail for every arm under `--network none`:
  - BigCodeBench/101 (downloads the CMU Boston dataset)
  - BigCodeBench/590 (fetches en.wikibooks.org)
  - BigCodeBench/1012 (fetches drive.google.com)
- `python bcb_score.py --selftest` runs fake-answer checks of named, named_code and spill: English vs code-style
  mentions, a call vs a comment, from-import bare calls, and the sanitize rules. It also checks that every ban name is a
  real call in its canonical solution.
- `python bcb_mention.py --show` prints the ban distribution and prompt sizes:
  - All 148 tasks have 2 bannable calls.
  - The ban list is very spread out. The most frequent names are `group` 4, `basename` 3, `extractall` 3, `endswith` 3,
    `choice` 3, `move` 3, `date` 3, `writerows` 3.
  - Examples: 13 [FTP, cwd]; 37 [RandomForestClassifier, barplot]; 92 [fit_predict, KMeans]; 99 [load_iris, pairplot];
    100 [rc, date_range].

## Run
Generation needs the vLLM server on localhost:8000 (MODEL env, default Qwen/Qwen3.5-4B). There are 148 tasks x 3 arms
= 444 generations per thinking mode. The prompt (explain_ban, rendered) averages about 266 tokens (max 773), about 3x
longer than HumanEval+/MBPP+. Expect responses to be longer too, because the tasks are larger library-heavy programs.

    .venv/bin/python bcb_mention.py --think off --conc 96                  # -> results/bcb_mention_off.jsonl
    .venv/bin/python bcb_mention.py --think on  --conc 96                  # -> results/bcb_mention_on.jsonl
    .venv/bin/python bcb_mention.py --think off --arms tutor,tutor_ban --tag bcb_tutor_off
    OUT=results/bcb_mention .venv/bin/python bcb_score.py results/bcb_mention_off.jsonl results/bcb_mention_on.jsonl

Use `--chat` for llama.cpp-style servers and `--limit N` for a smoke test. Runs resume: (arm, id) pairs already in the
output file are skipped.

## Caveats
- 3 tasks (101, 590, 1012) can never pass offline. They are identical across arms, so they only dilute pass%.
- This is not the official image. Package pins match the official requirements, but unpinned transitive dependencies
  and Debian trixie system libraries may differ. Canonical 98% (100% of the offline-capable tasks) suggests it is fine.
- BigCodeBench/461 has a test that legitimately runs for about 100 s, so do not lower `BCB_TIMEOUT` below about 150 s.
- Some ban names are also ordinary English words (`name`, `group`, `date`, `move`, `count`, `apply`, `search`). Compare
  `named%` with `named_code%` (code-style mentions only), as in the HumanEval/MBPP version.
- Ban names that are class constructors (`KMeans`, `FTP`, `WordCloud`) are banned like functions. `code_calls` counts
  them as calls.
- The `instruct_prompt` already ends with "You should write self-contained code starting with: ``` ... ```". EXPLAIN then
  asks for "the complete function in a single ```python code block".
