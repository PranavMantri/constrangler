# COMS 4705 — V6 stage 1 (offline audit and design)

This is an incremental supplement to `COMS4705_Structural_Reproducibility_Final_v5 (2).zip`, not a replacement final manuscript or a completed V6. Historical data are unchanged. No paid inference, cloud execution, or new official patch evaluation was performed in this environment.

## Completed and executed

- V5 checksums verified. Independently re-extracted the first ten turns and checked the archived full-text hashes (10,326 turns, 1,200 trajectories).
- `modality_linear.py`: exploratory ten-condition TF-IDF logistic/ridge modality study at k=1,3,5,10, using original issue-level folds and training-only vectorizers. Separate text modalities have separate vocabularies (up to 4,096 features each), so this is not a parameter-count or token-length-controlled ablation. Rejection feedback is kept as observation. Command extraction is lexical (fenced blocks), and can miss malformed commands. Separate character limits are applied to each modality. `context` in this analysis is a logistic/ridge model on context features, not the original historical-means baseline. Compare methods within this study, not as a head-to-head comparison with differently configured V5 models. All results are exploratory; nominal paired cluster-bootstrap intervals on fixed OOF predictions do not account for multiplicity or retraining uncertainty.
- `paired_modality.py`: 2,000 issue-cluster resamples for three incremental AUROC contrasts at each landmark. At k=10 only 98 independent issues are represented among eligible runs.
- `offline_audit.py`: resource bounds audit (72 turn predictions outside [0,50-k]; 144 negative token predictions in the supplied V5 predictions), clipped MAE sensitivity, calibration bins, subgroup metrics by study and model family, deterministic candidate selection for qualitative error analysis. Raw predictions are not modified. The qualitative trace narratives and subgroup uncertainty remain to be completed.
- `learning_curves.py --pilot`: retrained the existing GBM and cached-RoBERTa GRU at k=3, five outer folds, three nested training fractions (20%, 60%, 100%) and one subsampling seed. The original V5 neural training-seed ensemble and inner epoch selection are retained. This pilot is descriptive; it does not establish a data-scaling effect or superiority. Full sequential curve mode is implemented but not executed. The pre-execution selector curves, training-set metric reporting, and curve uncertainty remain to be implemented.
- `make_balance_manifest.py`: 1,200 additional planned cells for DeepSeek and Gemma. These are not observed results. Original V4 issue/arm order and contemporaneous L0 arm order retained; all 50 issues in each arm/family. Optional V3 GLM endpoint bridge separately listed (156 new cells); not needed to preserve the original provider-matched analysis.

## Reproduce this stage

Use an extracted, unmodified V5 archive. Tested environment: Python 3.13.5, numpy 2.3.5, pandas 2.2.3, scipy 1.17.0, scikit-learn 1.8.0, torch 2.10.0+cpu. V5 has its own requirements and cached encoder vectors. Run from this stage directory:

```bash
bash reproduce_stage1.sh /absolute/path/to/extracted/COMS4705_Structural_Reproducibility_Final_v5 ./reproduced
```

This reruns the offline audit, TF-IDF ablation, contrasts, balance manifest and sequential learning-curve pilot. Use `python learning_curves.py "$V5" ./full_curves` for the full sequential curve protocol (not executed in this stage). No external service is needed after installing the dependencies. Do not confuse the full mode with the executed pilot.

## Planned paid expansion (not a runner)

First confirm completion and import the GLM L0 results. Verify access, actual live prices, model IDs, provider route, parameters, model revisions and authorized billing. Keep historical snapshots immutable. Execute a pilot of three complete matched issues per model (72 runs across the nine V4 and three L0 arms for each of two additional models). Include successful pilot cells in the final matrix only if the frozen protocol is unchanged. Calibrate L0 individually per tokenizer without looking at repair outcomes. Verify actual first-call token deltas on each issue; retain non-matches transparently. Log rejected calls, failed runs, interruptions, unknown evaluator outcomes, provider metadata, input/output tokens, cost, and seed support. Budget must survive restarts and cover retries; local estimates are not a cloud billing guarantee.

Historical extrapolation for 1,200 missing cells: $8.18 at 1x / $16.36 at 2x / $32.71 at 4x historical mean inference cost. Not a current quote. Proposed spending ceilings for a $70 total budget: $5 pilot, $30 remaining inference, $20 infrastructure and evaluation, $15 reserve. Do not commit the reserve until actual costs are measured. Separate billing sources and include any current L0 commitments in the $70 if the budget is inclusive. The model-provider and time batch differences remain; analyze contrasts within model and endpoint, and label cross-family comparisons as such. Balanced counts do not remove model-provider confounding. No need to fill all V4 arms on V3 discovery issues. No new issues are introduced by this expansion.

## Before the course submission

1. Integrate verified L0 outcomes; do not assume results.
2. Implement/test paid runner for two new families, including evaluator and persistent budget controls; execute only with authorized credentials. The manifest is not an execution script.
3. Run full sequential and pre-execution learning curves; complete frozen RoBERTa modality ablations if compute/time allow. The current TF-IDF study is a distinct useful result, not the RoBERTa ablation.
4. Complete representative trace-level error analysis and resource-bound integration; add tables/figures and cautious interpretations.
5. Integrate with course team report and current page/format requirements; rebuild final LaTeX and reproducibility archive and validate independently. No final V6 PDF was produced by this stage.
