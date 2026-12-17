# The Communication Tax

**How Brevity Instructions Change Agent Behavior**

Kanav Arora · December 2026

[Results](docs/results.md) · [Data dictionary](data/README.md) · [Experiment code](docs/experiments.md) · [Reproduction notes](docs/reproduction.md)

When a user asks for a short reply, does the model change how it solves the task?

In a phone repair study, customers read about 90 words per conversation whether Claude Haiku shortened its own replies or a separate editor did. Haiku failed **62 of 320** attempts when prompted directly and **10 of 320** with a silent editor. That difference is 16.25 percentage points in success, or an 83.9% relative reduction in failures.

![Two telecom experiments. Haiku asked for a speed test first in 53 of 80 replies without a rule and 33 under the ten-word rule. In a separate repair study a silent editor reduced failures at a similar delivered length.](docs/images/overview.png)

## Reproduce the results

From the repository root with Python 3.10 or later, run

```bash
python3 reproduce.py
```

Open `build/results.md` for the findings or inspect the CSV files in `build/`. This command uses the Python standard library. It checks the input hashes, rebuilds the matched dataset from trial scores and recomputes the tables. It runs offline without credentials, model weights or execution of model-written programs.

For the confidence intervals, statistical tests and five vector figures, use Python 3.12 in a separate environment.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python reproduce.py --all
.venv/bin/python -m unittest discover -s tests -v
```

Use `--intervals` or `--figures` separately if desired. Two examples also run with plain Python.

```bash
python3 -m commshift.activation --case 33
python3 -m experiments.coding32.demo
```

The first shows how the model scores another phone lookup before the first result arrives. The second shows how the questions a programmer asks determine which users it can distinguish.

## Follow a claim to the evidence

| Question | Evidence | Implementation |
| --- | --- | --- |
| How common is the effect? | [CommShift](data/benchmarks/CommShift.csv) covers 11 settings from seven benchmark families. The strict rule scored below both controls in nine. | [Match tasks and estimate effects](commshift/benchmarks.py) |
| Does it matter who shortens replies? | [Workflow trials](data/telecom/workflow.csv) compare task success, delivered length and adherence on the same tasks. | [Route drafts and edits](experiments/telecom/routing.py) |
| Does telling the solver matter? | [Gemma trials](data/telecom/notices.csv) vary a notice about editing independently of whether the editor runs. | [Compare the 16 conditions](commshift/telecom.py) |
| Can a private action change? | [Replay scores](data/telecom/activation.csv) hold the recorded reasoning and first tool call fixed. | [Patch attention memory](experiments/activation/route_packet.py) |
| When does the choice of a check matter? | [Paired phones](data/diagnostics/exchanges.csv) compare a supplied speed test with a Wi-Fi check. | [Construct the phone states](experiments/diagnostics/phone.py) |
| Can missing information limit even a perfect solution? | [Coding branches](data/coding/branches.csv) group users who supplied identical answers. | [Regrade outputs and compute the bound](commshift/coding.py) |

The archive supports reproducing the reported analyses from scored records. The [experiment guide](docs/experiments.md) identifies which components can run fresh trials and which require external environments or the original private inputs. The repository omits raw chats, hidden reasoning, generated submissions, model checkpoints and provider credentials.

## Citation

Kanav Arora (2026). *The Communication Tax: How Brevity Instructions Change Agent Behavior*. Research project and accompanying code. See [CITATION.cff](CITATION.cff) for software metadata and [sources](docs/sources.md) for upstream benchmarks and attribution.
