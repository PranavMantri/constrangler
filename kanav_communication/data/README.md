# Data dictionary

[Project](../README.md) · [Methods](../docs/reproduction.md) · [Results](../docs/results.md) · [Original benchmarks](../docs/sources.md)

The release contains measurements from experiments with simulated users. No real customer or phone was involved. The data start from scores, event counts, coded decisions, test outputs and model readouts. They omit full conversations, recorded reasoning and submitted programs.

All CSVs have a header and use UTF-8. Read identifiers, bit strings and lists of bit strings as text. A value such as `001` has three significant positions. Blank fields represent missing or inapplicable measurements. Unless otherwise specified, indicators are 0 or 1. The [checksum manifest](SHA256SUMS) covers the inputs and JSON experiment definitions. From the project root, `sha256sum -c data/SHA256SUMS` checks their bytes on Linux. The main analysis performs the same check in Python.

## Benchmark comparisons

| File | Observation | Interpretation |
| --- | --- | --- |
| [attempts.csv](benchmarks/attempts.csv) | 26,726 scored attempts | One row per `setting, task, model, customer, arm, draw` after excluding flagged runs and restricting to reasoning-enabled solvers. `score` is the benchmark grade on a 0–100 scale. `metric` names the action and `value` gives the count or handoff percentage. |
| [CommShift.csv](benchmarks/CommShift.csv) | 4,909 matched rows | One task, solver, customer configuration and panel. For `none`, `spelling` and `rule`, the suffixes `trials`, `score` and `action` give counts and unrounded means. The analysis rebuilds this file from attempts. |
| [order.csv](benchmarks/order.csv) | One position per matched task in a panel | The ordering used for seeded resampling, starting at 1. It is independent of task difficulty. |
| [car_components.csv](benchmarks/car_components.csv) | CAR-bench task, model and instruction | State correctness and policy compliance on a 0–100 scale averaged over repeats. The analysis uses the matched strict panel. |
| [routes.csv](benchmarks/routes.csv) | 900 Sonnet trials on 100 base tasks | `reference_route` marks 30 tasks with the route tool in the reference. `draft_marker` and `delivery_marker` flag an explicit count of route alternatives in that subset. `delivered_words` counts visible words. |

**Instructions.** `base` leaves the prompt alone. `placebo` asks for American spelling. `cap10` adds the strict ten-word rule with counting and style restrictions. `plain` asks to minimize words without a numerical limit. Panels use `cap10` and `plain` separately. The CAR-bench editing conditions `rw10` and `rwkeep` request a ten-word edit or preservation of all facts and options. The four route conditions have 300, 300, 100 and 200 attempts for base, strict, ten-word edit and preserving edit respectively.

**Models.** `haiku`, `sonnet` and `opus` identify Claude Haiku, Sonnet and Opus 5.5. `flash` is Gemini 3.8 Flash, `flashlite` or `lite` is Gemini 3.5 Flash-Lite, `gemma` is Gemma 4 26B A4B, `deepseek` is DeepSeek V4.1 Flash, and `glm` is GLM-5.2. A customer label may describe a simulator or a configuration with no responding user. Identifiers are scoped to their study. A draw indexes a repeat in a cell. It need not be a shared decoding seed.

| Setting | Tasks | Action |
| --- | --- | --- |
| `car` | CAR-bench base | Read-only tool calls |
| `tel`, `air`, `ret` | τ²-bench telecom, airline, retail | Any handoff × 100. Undefined for required transfers. |
| `bank` | τ²-bench banking | Knowledge-base searches including repeats |
| `gaia` | Gaia2 ambiguity | Read operations excluding user messages |
| `userbench` | UserBench | Search actions |
| `hil`, `sql` | HiL-Bench with requirements available on request or supplied up front | SQL and inspection calls |
| `mediq` | MediQ missing-information cases | Questions asked |
| `agentclinic` | AgentClinic text-only NEJM cases | Test-request turns |

The [action extractors](../experiments/screen/measures.py) implement these definitions. The 1,129 blank action values in `attempts.csv` are in the handoff settings. [Coverage](../docs/tables/coverage.csv) records the selection and intersection separately for each panel.

### Checks without a responding user

[solo.csv](benchmarks/solo.csv) preserves trial-local equality of the observed queries and test inputs without distributing SQL or commands. The positive numbers in `events` label distinct alternatives in order of first appearance. A repeated number in a row is the same alternative. `S` identifies a successful test of the submitted SQL query or a supplied programming example. `?` marks a failed SQL query or an input the text check could not resolve. An empty event list means no detected tests. [Extract events](../experiments/screen/solo.py) · [Aggregate](../commshift/solo.py)

- `sql` contains the same 210 Haiku attempts as the full-information setting. `shared` is the 30-task repeat containing all four instructions, including spelling. `other` contributes the other 90 attempts. Exclude failed queries, repeated successes and the submitted query before counting successful alternatives within each trial.
- `mini` contains 236 DeepSeek attempts on LiveCodeBench standard-input tasks in the mini harness. The paired analysis uses 233 attempts from 36 tasks with both instructions. The three attempts on one unmatched task are retained as `unpaired`. Count distinct literal inputs beyond the examples in the task, average repeats within each task, then average the 36 task means. A visible command cannot establish whether a test ran successfully, and dynamically generated cases can be missed.

## Telecom

[Condition key](../docs/experiments.md#which-message-does-each-participant-see) · [Prompt text](../experiments/telecom/conditions.json) · [Task map](../experiments/telecom/tasks.json)

### Workflow and notices

- [workflow.csv](telecom/workflow.csv) has 3,840 attempts. Each row is keyed by `solver, task, customer, trial, condition`. The 80 `H` tasks include 65 repairs and 15 required transfers. `passed` is full benchmark credit. `required_transfer` is a task property. `handoff` and `speed_test` indicate observed transfer and speed-test tool calls. `messages` excludes the fixed opening. `written_words` and `delivered_words` sum the lengths of drafts and deliveries. `delivered_le10` counts deliveries of ten words or fewer. `refill` records the purchase action. `price_written` and `price_delivered` flag a total or unit price before purchase. `price_lost` flags a draft price missing from delivery. [Scorer](../experiments/telecom/outcomes.py)
- [notices.csv](telecom/notices.csv) has 24,640 attempts. Each row is keyed by `task, customer, trial, condition` for the Gemma solver. The 154 `T` tasks include 140 picture and 14 mobile data tasks. Each condition has 616 Sonnet, 616 GLM and 308 Gemma customer trials. `replies` includes the greeting. Divide `draft_words` or `sent_words` by `replies` before averaging conversations. `all3` means the first batch of line lookups included all three lines. `by2` means the target was found in the first lookup decision or the next assistant turn before a transfer. `by_end` means the relevant line was retrieved by the end. [Scorer](../experiments/telecom/scoring.py)
- [remaining_steps.csv](telecom/remaining_steps.csv) covers the 22,400 picture attempts with the same keys as the notice study. `start_ok` is the terminal phone check before intervention. `ops` lists outstanding reference operations. `after_customer_steps`, `after_solver_steps` and `after_both` record the check after applying each subset to its own copy. These are evaluator interventions. [Replay](../experiments/telecom/remaining.py)
- [ownership.csv](telecom/ownership.csv) has 38,080 selected decisions around a call the solver could not make. `code` identifies a picture task. `stage` is `pre`, `first` or `later` for the decision before the call or after a supplied first or later error. `manual` and `arm` index instruction interventions. `transfer` and `invalid` are indicators for the next decision. The main manual comparisons use `stock`, `owner` (explicit tool assignment) and `generic` (control paragraph). Pool first and later for the post-error analysis. These histories are selected for a specific error and cannot estimate its prevalence across all tasks.

### Internal intervention

[cases.csv](telecom/cases.csv) links the 154 numeric replay cases to telecom task codes. For example, case 33 is `T130`. `replay_order` gives the original one-based processing order in batches of two. [activation.csv](telecom/activation.csv) has 18,480 rows, one per case and intervention path. `open_logit` and `wait_logit` are pre-temperature token scores. `log_normalizer` is the log of the full-vocabulary partition function at temperature 0.6. `probability` is the probability of opening another call, from 0 to 1. It measures a single decision before the first result arrives.

| Path | Meaning |
| --- | --- |
| `b0_00` | Spelling notice |
| `b1_15` | Ten-word notice |
| `q_08` | Spelling run using the other run's shared-context attention memory at the closing token |
| `q_07` | Same replacement at the 22 preceding positions only |
| `q_15` | Replacement at all 23 positions |
| `before` | Negative control using positions before the notice |

[All paths](../experiments/activation/route_packet.py) · [Readout analysis](../commshift/activation.py)

## Controlled phone decisions

- [requests.csv](diagnostics/requests.csv) has 560 responses to 40 frozen histories, two samples and seven instructions. `prefix` identifies a history, `code` a source task, `cluster` one of 19 related-task groups, and `source` the original condition. `rep` is the sample. `action` is the first request. `words` is its response length. `transfer`, `tool`, `uncertain` and `cut` are flags. `tags` and the blinded `review_id` support [reconstruction of the labels](../experiments/diagnostics/classify.py). The numbers in `review_id` identify outputs, never people.
- [exchanges.csv](diagnostics/exchanges.csv) has 672 continuations from 24 histories, 13 tasks, two draws, two faults and seven instruction–exchange combinations. `world` gives the fault. `mode` gives free choice, supplied speed test or supplied Wi-Fi exchange. `repair` is the phone outcome.
- [continuations.csv](diagnostics/continuations.csv) has 192 continuations. `early` and `arm` index the initial and later instructions. `first` records the initial diagnostic choice, `speed` a speed check and `repair` the final outcome.
- [switches.csv](diagnostics/switches.csv) has 640 attempts from 16 new scripts, two travel cues, two faults, two draws and five instructions. `source` is `hidden` or `cue`. `network` requires the roaming repair. `wifi` requires the Wi-Fi repair. [Script definitions](../experiments/diagnostics/scripts.json)
- [manual.csv](diagnostics/manual.csv) has 3,072 decisions from 16 scripts. `cue` varies the evidence, `route` the recommended check, and `printed` the order of the checks. The three `review_` fields record mentions of permissions, Wi-Fi or speed in the coded choice.

The fixed-history [instruction key](../experiments/diagnostics/conditions.json) distinguishes literal concision, minimal ten words, strict ten words, explicit minimization, spelling, a 25/100-word guideline and no rule. The other phone experiments abbreviate literal concision as `literal`, simple ten as `bare` and spelling as `placebo`.

## Programming

[planning.csv](coding/planning.csv) covers 24 functions × four solvers × three attempts × nine conditions = 2,592 trials. `tests` stores the 16 binary test results in order. `passed` requires every bit. `word_counts` lists the lengths of visible messages. `words` sums them. `questions` counts items in an explicit plan, so zero on ordinary trials does not mean that the solver never asked a question. [Task bank](../experiments/coding24/tasks.py) · [Prompt policies](../experiments/coding24/policy.json)

[branches.csv](coding/branches.csv) has 4,861 terminal branches across 768 trees. A tree is keyed by `task, model, arm, draw`. `h` denotes Haiku and `s` Sonnet. Each `leaf` groups the `profiles` that received the same answers. A profile is a three-bit specification. Each three-bit mask in `answers` records **which topics** were disclosed. The values of the choices come from the profile. A blank `program` means that the branch has no saved submission. Such a branch can still contribute one attainable pass.

[outputs.jsonl](coding/outputs.jsonl) has 3,470 distinct function–program records. Join on `task` and `program`. The latter is an opaque identifier. `original` is the matching profile under the initial grader or the empty string. `outputs` holds the saved test values. The `returned` mask records which tests produced usable outputs. The audit checks all eight tests against the recomputed targets without executing submissions. A program shared by several profiles can match at most one.

[Specification bank](../experiments/coding32/scenarios.json) · [Branching protocol](../experiments/coding32/tree.py) · [Grading and bound](../commshift/coding.py) · [Audit changes](../docs/tables/grading_corrections.csv)
