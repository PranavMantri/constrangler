# Running the experiments

[Project](../README.md) · [Reproduce the tables](reproduction.md) · [Data dictionary](../data/README.md)

The [analysis](../reproduce.py) is the shortest route to the paper's results. This guide is for inspecting how the experiments worked or running a new trial. Run commands from this folder (kanav_communication). Use a new directory under `runs/` or `local/` for private files. Both directories are ignored by Git.

| Goal | Entry point | Requirements |
| --- | --- | --- |
| Recompute the paper's point estimates | `python3 reproduce.py` | Python standard library |
| Recompute the probabilities for one Gemma example | `python3 -m commshift.activation --case 33` | Python standard library |
| Follow a question through eight user profiles | `python3 -m experiments.coding32.demo` | Python standard library |
| Exercise all authored 24-task references | `python3 -m experiments.coding24.grade` | Python on Linux |
| Check the two repairs on each scripted phone | `python -m experiments.diagnostics.phone` | Pinned τ² environment |
| Exercise delivery and scoring with scripted replies | `python -m experiments.telecom.run --output runs/demo` | Pinned τ² environment |
| Check the intervention masks on synthetic tokens | `python -m experiments.activation.check` | CPU PyTorch and NumPy |
| Generate complete new coding or telecom conversations | Commands below with `--live` | A compatible provider and model access |
| Run the internal intervention on a checkpoint | `python -m experiments.activation.replay` | Local weights and aligned token sequences |

## 1. Follow the two coding protocols

```bash
python3 -m experiments.coding32.demo
python3 -m experiments.coding24.grade
```

The first command considers a function that groups events into sessions. One question separates the eight possible users into two groups. Asking about all three choices separates all eight. This example uses the [actual branching code](../experiments/coding32/tree.py), fixed reader labels and a placeholder submission. It prints the groups and the maximum possible number of passes.

The second command runs the **authored references** for 24 functions, eight combinations of requirements per function and 16 inputs. Expect 3,072 results. It never reads a model submission.

- [24 functions](../experiments/coding24/tasks.py) define the requests, requirements, reference functions and inputs. [Conversation code](../experiments/coding24/chat.py) controls the timing of the writing rule, including the preplanned questions.
- [32 functions](../experiments/coding32/specs.py) define a separate experiment. A [reader](../experiments/coding32/prompts.py) sees the assistant's questions and topic names. It identifies which topics were asked about without seeing the private choices. The harness supplies the corresponding scripted answers and forks only when answers differ. Each branch shares one submission.
- [Grading](../commshift/coding.py) checks the saved test outputs against two independently written references. The [offline analysis](../reproduce.py) never executes program submissions. For fresh submissions, the optional 24-function grader requires a separate disposable environment with no credentials, host mounts or network access. The subprocess limits inside `grade.py` are insufficient to isolate untrusted code. The `isolated=True` argument acknowledges external isolation. It does not create it.

## 2. Set up τ²-bench

Use a separate checkout so the original environment stays unchanged. The commands assume Git, [uv](https://github.com/astral-sh/uv) and a POSIX shell.

```bash
git clone https://github.com/sierra-research/tau2-bench.git ../tau2-bench
git -C ../tau2-bench checkout c06b07dd7c4d4ec61ba6ff9bcdf0b15dd7ef36d4
(cd ../tau2-bench && uv sync --frozen --no-dev --python 3.12)
export TAU2_DATA_DIR="$(cd ../tau2-bench && pwd)/data"
TAU_PY="../tau2-bench/.venv/bin/python"
"$TAU_PY" -m experiments.diagnostics.phone
"$TAU_PY" -m experiments.telecom.run --condition w03 --output runs/demo
"$TAU_PY" -m experiments.telecom.run --condition s11 --output runs/notice
```

The first check reconstructs 16 scripts × two travel cues × two faults. It verifies that the visible tool responses agree with the simulated state and that only one of the two candidate switches repairs each phone. The [phone module](../experiments/diagnostics/phone.py) also constructs supplied exchanges. [Instructions](../experiments/diagnostics/instructions.py) change the workflow, and [decision scoring](../experiments/diagnostics/classify.py) converts request tags and review decisions into the first requested check.

The next two commands use the actual simulator with scripted model responses. They exercise a phone tool, message delivery and trial scoring. They create `results.json` and `scores.csv` in each output directory. Use new directory names when repeating them. **Exclude these scripted scores from empirical results.** No model endpoint is called in this mode.

### Which message does each participant see?

[The channel](../experiments/telecom/routing.py) prepares two views of the conversation. The solver retains its drafts. The customer sees the edited text when editing is enabled. The editor sees a single draft and the editor instruction. The channel caches repeated drafts within a run, retries failed edits and records fallbacks. [Outcome scoring](../experiments/telecom/outcomes.py) checks which messages reached the customer. [The scorer](../experiments/telecom/scoring.py) produces the released scalar fields. [Final-state replay](../experiments/telecom/remaining.py) applies reference actions to copies of archived states for the evaluator's diagnostic check.

| Condition | Workflow | Original manual | Revised manual |
| --- | --- | --- | --- |
| No rule | `w01` | `s01` | `s14` |
| Direct ten-word instruction | `w02` | `s02` | — |
| Silent ten-word editor | `w03` | `s03` | `s15` |
| Announced ten-word editor | `w04` | `s04` | `s16` |
| Announced ten-word editor, inactive | `w11` | `s11` | — |
| Announced spelling editor, inactive | `w12` | `s12` | — |
| Direct, silent, announced Caveman style | — | `s05`, `s06`, `s07` | — |
| Direct, silent, announced minimization | — | `s08`, `s09`, `s10` | — |
| Announced editor with prior reasoning when available | — | `s13` | — |

See the [exact instructions and editor parameters](../experiments/telecom/conditions.json), [task IDs](../experiments/telecom/tasks.json), [required transfers](../experiments/telecom/transfers.json) and [seven manual edits](../experiments/telecom/manual_edits.json). The internal name `fixed` means a local revision. The original manual remains a separate condition. The workflow uses the upstream numbered troubleshooting guide.

## 3. Collect new responses only if needed

**These commands can incur provider fees and send benchmark content to the configured service.** They require `--live` and both `OPENAI_API_BASE` and `OPENAI_API_KEY` in the environment. Keep credentials outside the repository. Use a compatible chat-completions endpoint that supports the named models, function calls and the reasoning options in the drivers. The endpoint must have access to every role's model, including the reader or editor where applicable.

```bash
"$TAU_PY" -m experiments.telecom.run --live --condition w03 \
  --solver haiku --customer sonnet --tasks H001 --wave 1 --output runs/workflow
"$TAU_PY" -m experiments.telecom.run --live --condition s11 \
  --solver gemma --customer glm --tasks T001 --trials 1 --output runs/gemma
```

For the workflow, use `H` tasks, waves 1 and 2, solvers `haiku` or `lite`, and customers `sonnet` or `glm`. For the notice study, use `T` tasks with the Gemma solver and four trials each for Sonnet and GLM. The additional Gemma customer has two trials. The [runner](../experiments/telecom/run.py) uses a single worker. The workflow solver requests temperature 0.6 and medium reasoning. The editor requests temperature zero.

For fresh coding attempts, install the OpenAI Python client in a separate environment. Each command collects one trial or one branching tree and saves a local JSON file. Neither command runs the submitted program.

```bash
python3.12 -m venv local/coding
local/coding/bin/python -m pip install openai
local/coding/bin/python -m experiments.coding_run 24 --live \
  --task format_duration --arm only_after_plain --draw 0 --output runs/plan.json
local/coding/bin/python -m experiments.coding_run 32 --live \
  --task session_sizes --arm cap10 --draw 0 --output runs/tree.json
```

The coding driver defaults to `claude-haiku-5-5`. The 32-function protocol also supports `--model claude-sonnet-5-5`. [The adapter](../experiments/coding_run.py) assigns roles to requests. The provider, model version and sampling can change the outcomes. The small examples above illustrate the procedure. They are outside the archived tables.

## 4. Inspect the Gemma intervention

[Analysis code](../commshift/activation.py) verifies the probabilities from the released full-vocabulary normalizers and logits. For a separate test of the intervention code, use a CPU environment with Python 3.12.

```bash
python3.12 -m venv local/replay
REPLAY=local/replay/bin/python
"$REPLAY" -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0
"$REPLAY" -m pip install -r experiments/activation/requirements.txt
"$REPLAY" -m experiments.activation.check
```

The synthetic test exercises the attention routing without a checkpoint. The [intervention grid](../experiments/activation/route_packet.py) defines 120 paths per case. The [engine](../experiments/activation/gem_engine.py) loads a local Gemma 4 26B A4B instruction-tuned BF16 checkpoint. [Projection code](../experiments/activation/branch_memory.py) holds the linear-layer block size fixed. [The replay](../experiments/activation/replay.py) checks five equality controls in every batch.

For checkpoint owners with compatible local stimuli, set `GEMMA_DIR` to the checkpoint directory containing the config and Safetensors shards. Allow for roughly 50 GB of weights plus working memory. The release omits both the weights and recorded private reasoning.

```bash
"$REPLAY" -m experiments.activation.replay local/input.json local/readouts.csv --threads 8
```

This is a specialized aligned replay. It expects token IDs for the exact model template. A generic pair of chat strings will not work. The JSON object contains the following fields.

- `pair` holds the spelling and ten-word prefixes in that order. Each has 7,103 tokens. They may differ only at zero-based positions 83 through 122. The experiment lengthened the spelling notice to match the 40-token window. Seventeen positions differed.
- `call` is the shared 22-token first lookup, beginning with token 48 and ending with 49.
- `rows` is a list of objects with a unique integer `case`, the same tokenized history under `pre.E` and `pre.U`, and a recorded reasoning token sequence `r`. See [the synthetic input](../experiments/activation/check.py) and the structural checks in `history` and `test_cases` in [route_packet.py](../experiments/activation/route_packet.py).

The archived run used eight CPU threads, two cases per batch and the order given by `replay_order` in [cases.csv](../data/telecom/cases.csv). Run without Python's `-O` flag. The BF16 forward pass is sensitive to execution settings. In a validation run with ten threads and different CPU affinity, the patched probability for case 33 was 34.86%. Restoring the eight-thread setup recovered 22.27%. The published scalar analysis always uses the recorded readouts.

## What the archive cannot rerun on its own

The seven-family comparison starts with scored attempts. [Measurement functions](../experiments/screen/measures.py) document how actions were counted from the upstream log formats. The repository does not redistribute seven external environments, hosted model snapshots, complete customer histories or the original label-review interface. The supplied diagnostic modules recreate the phone states and scoring logic. Exact continuation sampling would also need the selected private histories. See [sources](sources.md) for attribution and [reproduction notes](reproduction.md) for the numerical checks.
