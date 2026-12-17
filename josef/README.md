# Write More, Work Less?

Josef Sarfati Korich · COMS 4705 · [Study draft](paper/Write_More_Work_Less_Josef.pdf)

Each model writes a note before issuing a shell command. We vary the note instructions and compare repair outcomes and computation on SWE-bench Verified. For a concrete Django example see [the issue](prompts/example_input.txt), [the first reply](prompts/example_response.txt) and [the patch](prompts/example_patch.txt).

## Offline analysis

Run from the josef directory with Python 3.11 or 3.12 in an isolated environment.

```sh
python -m pip install -r requirements.txt
python analysis/build_runs_table.py
python analysis/stats.py
python analysis/make_figures.py
```

The first script rebuilds the table using the 750 discovery runs and 600 GLM records from history plus the final 1,196 DeepSeek and Gemma records. It checks the result archive, pairing, cached router choices and all 150 initial-length matches. Of 2,550 planned runs, four are missing and one recorded outcome is unknown. Empty outcomes stay missing. See [missing cells](inputs/missing.csv).

The second script checks the pooled estimates and router scores. In the nine-prompt study each complete issue contributes all three models. Comparing the mean of D1–D8 against D0 gives 32.49% fewer turns and 26.00% fewer tokens on 48 issues. Success rises by 9.49 percentage points on the 47 with complete verdicts. Bootstrap intervals resample whole issues 10,000 times and can differ slightly from the draft. Pairwise tests use separate Holm corrections for each metric. The third script generates companion charts in outputs. These scripts independently reconstruct the central results. The original manuscript source and its exact plotting scripts are unavailable here.

## Prompt routing

The saved out-of-fold choices cover 47 issues × 3 coding models. At lambda 2 the issue router solves 79 of 141 cases, against 80 for a prompt selected per model on training folds. See [the full policy table](router/results_reference/policy.csv). The utility difference is uncertain. Repeated runs show variability, but cannot determine what fraction of oracle performance is learnable. The last prompt descriptor in train.py codes granularity as 0, 0.6 or 1. The length control supports shorter runs, with a pooled token interval that includes zero.

For an optional refit, install PyTorch and scikit-learn. This uses cached issue embeddings and has no inference charges. Neural results may vary by environment.

```sh
python -m pip install torch scikit-learn
python router/train.py --archive inputs/stageA_results_only.tar.gz --embeddings router/results_adapt/issue_embeddings.npz --out outputs/refit
```

The matched frozen, last-block and low-rank experiments use router/adapt.py and the spaCy en_core_web_trf 3.8.0 checkpoint. The earlier forecasting study used a smaller cohort. Its source is under monitor. Historical collection code in runner depends on the original VM setup, external images and paid endpoints. Cloud project names are placeholders. Those scripts are provenance only and are unnecessary for offline analysis. No VM credentials, billing ledger or individual model sessions are required.
