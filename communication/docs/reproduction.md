# Reproducing the paper

[Project](../README.md) · [Results](results.md) · [Data dictionary](../data/README.md) · [Run an experiment](experiments.md)

## Start with the recorded measurements

From the root of a checkout or an extracted release, run these commands with Python 3.10 or later.

```bash
python3 reproduce.py
python3 -m unittest discover -s tests -v
```

The first command checks the SHA-256 digests of the public inputs, reconstructs both CommShift panels, checks them against the released dataset, grades saved test outputs and writes the results to `build/`. Start with `build/results.md`. The tests use temporary directories. Two tests skip automatically when their optional packages are missing.

For the bootstrap intervals, workflow tests and figures, use Python 3.12 with the [pinned analysis dependencies](../requirements.txt).

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python reproduce.py --all --output build/full
.venv/bin/python -m unittest discover -s tests -v
```

On Windows use `.venv\Scripts\python.exe` in place of `.venv/bin/python`. The analysis runs on a CPU without network access after installation. For only the intervals use `--intervals`. For only the PDF figures use `--figures`. Select a separate output directory for each run to avoid mixing outputs. The optional `--skip-checksums` flag is for experiments on modified copies. It leaves the structural checks enabled.

## Find a result

The linked tables are snapshots from `--all` for reading on GitHub. The calculation starts from the records under `data/` and definitions under `experiments/`. It never reads these snapshots as inputs.

| Paper | What to inspect | Calculation |
| --- | --- | --- |
| [Table 1](tables/table1_settings.csv) | Strict and minimization panels, scores and paired intervals | [Match and weight the tasks](../commshift/benchmarks.py) |
| [Table 2](tables/table2_instructions.csv) | Six instructions on 24 functions | [Aggregate tests and word counts](../commshift/coding.py) |
| [Table 3](tables/table3_workflow.csv) | Workflow success, length, compliance and prices | [Score delivered replies](../commshift/telecom.py) |
| [Table 4](tables/table4_exchanges.csv) | Assigned first exchange by actual phone fault | [Group by history and task](../commshift/diagnostics.py) |
| [Table 5](tables/table5_programs.csv) | Original, audited and attainable successes | [Check incompatible answers](../commshift/coding.py) |
| [Table 6](tables/table6_models.csv) | Scores and actions for each solver | [Aggregate within solver](../commshift/benchmarks.py) |
| [Table 7](tables/table7_repeats.csv) | Workflow comparisons by customer and repeat | [Pair attempts](../commshift/telecom.py) |
| [Table 8](tables/table8_notices.csv) | Notices, editing and the two manuals | [Pool Sonnet and GLM separately from Gemma](../commshift/telecom.py) |
| [Table 9](tables/table9_functions.csv) | Maximum (`Q`) and audited passes (`A`) for each function | [Enumerate all eight specifications](../commshift/coding.py) |

The [drawing code](../commshift/figures.py) writes five vector PDFs under `figures/` inside the selected output directory.

| Figure | PDF | Inputs to the drawing |
| --- | --- | --- |
| [1](images/overview.png) | `overview.pdf` | Fixed-history requests and a separate comparison of editing methods |
| [2](images/told.png) | `told.pdf` | Gemma notice conditions under the default manual |
| [3](images/lookup.png) | `lookup.pdf` | Next-token probabilities for case 33 and the 154-case mean |
| [4](images/switch.png) | `switch.pdf` | Paired scripted faults with travel left implicit |
| [5](images/users.png) | `users.pdf` | Illustrative partition of eight users, also available as a [scripted example](../experiments/coding32/demo.py) |

## What is being averaged?

**CommShift.** We started with scored, reasoning-enabled runs after removing runs flagged for infrastructure or configuration problems. The released attempts begin at that point. We match within a setting, task, solver and user configuration. A triple requires a score and the selected action measure in all three conditions. An undefined handoff measure on a mandatory transfer is missing, never zero.

For each setting and instruction, retain solver–user pairs with at least 80% as many complete tasks as the best-covered pair. Intersect the task IDs of the retained pairs. This coverage threshold was chosen after inspecting the archive. [Coverage](tables/coverage.csv) includes excluded pairs. Compute the mean across repeats, then users within each solver, then solvers within each task, then tasks. Each unit at each step has equal weight. Raw trial pooling can give different numbers.

The strict comparison has 2,654 matched rows and the minimization comparison has 2,255. They share controls and sometimes differ in solver and task coverage. The 4,909 rows cannot be treated as independent draws. The generated `models_both_rules.csv` reports each panel separately. For a head-to-head comparison, first restrict `CommShift.csv` to common task, solver and customer combinations. The counts of lower scores across settings are descriptive.

**Checks without a user.** The [SQL and programming counts](tables/solo_checks.csv) use within-trial event labels. The SQL comparison in Appendix A uses the repeat that includes the spelling control. The table also gives totals across all available attempts. The LiveCodeBench calculation averages per-task means because the number of repeats varies.

**Workflow.** For Haiku there were 320 attempts per condition, including 60 mandatory transfers. The rate of short messages pools generated messages delivered to the customer, excluding the fixed greeting. Joint success requires a pass and compliance on every generated reply. The total word count is per conversation. A separate price check accepts the stated total or unit rate before a refill. It cannot establish informed consent.

**Notices.** The main Gemma panel has eight trials per task across two customer models. The separate Gemma customer has two. Count a handoff once per conversation even if the solver makes several requests. The mean reply length averages within each conversation before averaging across conversations. This earlier measure includes the fixed opening and excludes a terminal reply without a customer turn. Avoid comparing it directly to workflow words per conversation.

**Diagnosis and programming.** The fixed-history analysis keeps related tasks together. The assigned exchanges give each of 13 task IDs equal weight for inference. The scripted fault comparison uses 16 script pairs. For the programming study we keep all draws, solvers and users belonging to one function together. The guarantee that at most one user per branch can pass depends on the eight specified choices having different test targets. We check all 32 × 28 = 896 pairs. A timed-out branch receives credit in the theoretical maximum only.

## Uncertainty

[Paired contrasts](tables/contrasts.csv) give the estimated change, units, number of independent resampling groups, confidence level, draws and interval. A positive difference favors the first named condition for pass rates. For other measures check the units first.

- [General comparisons](../commshift/common.py) resample whole tasks with replacement and take percentile endpoints. The main computation uses 30,000 draws and seed 3202416.
- [Workflow notice tests](../commshift/workflow_tests.py) retain the separate original procedure with 10,000 bootstrap draws and 100,000 paired random sign flips. The six planned notice comparisons use Holm correction. The smallest adjusted p-value was 0.127. Direct versus Silent was a secondary system comparison.
- [Diagnostic comparisons](../commshift/diagnostics.py) use 19 groups for the first request and 97.5% intervals for the supplied-exchange and paired-fault contrasts. The first-request analysis uses 20,000 draws.
- The 32-function strict versus spelling contrasts use 99% intervals. The gap between unrestricted passes and the strict maximum is 6.25 points with original grades (95% interval −2.73 to 15.04) and 10.45 after audit (2.44 to 18.36).
- [Lookup readouts](../commshift/activation.py) use a paired t interval across 154 cases. The program verifies each recorded probability as `exp(open_logit / 0.6 − log_normalizer)` within numerical tolerance. The normalizer includes the full vocabulary.

These intervals reflect variation across the observed units. They do not adjust for exploring the archive or selecting models and task families.

## Differences from the manuscript

**Table 8 handoffs.** Counting conversations with a transfer request directly from the saved tool events gives three corrections to the printed last column. The original aggregate file agrees with the recount. Each row has 1,232 conversations. All 16 success counts and the comparisons between Silent, Told and the two inactive notices are unchanged.

| Condition | Manuscript | Recount |
| --- | ---: | ---: |
| `s05` Direct Caveman | 868 | 861 |
| `s06` Silent Caveman | 615 | 648 |
| `s09` Silent minimization | 724 | 687 |

**Table 1 resampling.** Appendix A states 10,000 draws. The archived analysis used 30,000 to produce the reported benchmark intervals. This release uses 30,000 for Table 1 and includes the 10,000-draw calculation in `contrasts.csv` under “Appendix A sensitivity”. Point estimates use the same records in both calculations.

**Programming grades.** The paper reports both grading passes. The first used a restrictive code checker. The audit used saved program outputs and corrected order-sensitive targets after dictionary serialization changed key order in `qualifiers`. The release retains original outcomes and the original targets. It reconstructs the audited targets with [two](../experiments/coding32/oracle.py) [implementations](../experiments/coding32/mirror.py) and reports [every changed target](tables/grading_corrections.csv). The number of distinguishable user groups is identical under both graders.

## Checks on the release

Before release, we compared the action measurements for all 26,726 eligible attempts with the archived benchmark records. We also ran the workflow scorer on all 3,840 trials, rescored all 24,640 notice trials, and repeated the remaining-action check on 22,400 copies of final phone states. These checks used the original local records. The public inputs let readers independently recompute the estimates from the resulting measurements.

The test suite compares all the linked table snapshots with a fresh calculation, checks the user partitions, tests the history each participant receives, and verifies that the coding collector and telecom driver require explicit opt-in for provider calls. The activation analysis checks all five control equalities in every case. It also checks that every saved probability agrees with its opening logit and full-vocabulary normalizer.

## Reproduction boundary

The public records support checking the calculations and the experimental logic. They exclude private histories, tokenized reasoning, submitted programs, external checkpoints and provider credentials. Some observations, such as a human-readable label for the first request, therefore start from archived labels. The fresh-run instructions in the [experiment guide](experiments.md) state which environments and inputs are required. New model draws can differ from the recorded trials.
