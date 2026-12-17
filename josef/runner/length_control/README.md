# L0 control — adapted for a different authorized Vertex project

Use an isolated extraction of the archived `Dec17/` V4 kit. Do not replace its frozen files or alter its original results. Copy these two Python scripts into that extraction. The original project ID is checked only to verify the historical protocol; the live API endpoint uses the explicitly supplied `GOOGLE_CLOUD_PROJECT`. The old archive hashes are still checked. The new spend ledger, reservations, stop flag and protocol are isolated under `runs/v5_control/`.

## Frozen design before new data
- Same 50 V4 issues, same model, parser, generation limits and image IDs.
- L0, D0r, D3r all use seed 4706. Primary paired comparison is D3r−L0 on turns. L0−D0r and D3r−D0r are secondary contemporaneous comparisons; original D0/D3 comparisons and pooled contrasts are secondary historical comparisons.
- Exact token match is required in the six-call calibration; if it fails, stop and review before collecting outcomes. Calibration is not proof that the padding is semantically neutral. Realized first-call counts are reported by the analysis.
- A confidence interval crossing zero is inconclusive, not proof that length alone explains the original effect.
- The $12 ceiling is a persistent estimated local inference ceiling, including calibration, not a cloud billing guarantee. Cloud infrastructure is separate. Conservative $1.50 per-request admission reservation can stop runs before reaching the ceiling. Never delete reservations or stop flags to force a restart; reconcile actual billing. The budget is not reset on restart. An interrupted generation is preserved, not silently repurchased.

## Commands (Linux Docker host, inside isolated Dec17)
First install requirements using the archived instructions and verify gcloud ADC and permissions. Obtain authorization and check credit eligibility before paid calls. Set the approved project explicitly:

```bash
export GOOGLE_CLOUD_PROJECT=REPLACE_WITH_PROJECT
python run_control.py --dry-run
python run_control.py --check-only
```

`--check-only` needs installed dependencies and Docker, checks historical protocol and disk space, but makes no model calls. At least 25 GiB free is required before any run; an adequately sized disk is recommended. Historical image IDs are checked before each new generation; if unavailable, stop for review. Prefer the existing SWE-bench host rather than the NNDL VM with no Docker and insufficient disk. Verify the live model endpoint and billing authorization before calibration.

Only after approval:

```bash
python run_control.py --calibrate --extra-budget 12 --issues 50
nohup python -u run_control.py --extra-budget 12 --issues 50 --workers 2 > control.log 2>&1 < /dev/null &
```

Use identical parameters on resume, and first inspect the logs/ledger. Once the experiment finishes, run:

```bash
python analyze_control.py . control_results
```

Retain the complete `runs/v5_control/` tree, `control_results/`, and `control.log`. Review missing/unknown outcomes and token-match results before interpreting. The analysis reports paired percentile bootstrap intervals, nominal (not multiplicity adjusted). The adapted scripts have passed Python compilation and the offline dry run against the archived manifest. No Vertex or Docker execution was performed in this review; live integration remains untested.
