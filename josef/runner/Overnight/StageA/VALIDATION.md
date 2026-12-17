# Independent checks · 12 December 2026

All handoff input checksums, V5 and Stage 1 inventories checked. Frozen study.py and protocol.py match both V4 and GLM control. Core manifest checked against base commits, issue order, V4 permutations and reconstructed L0 RNG. V3 archived response providers counted separately in history/routes.json. No new outcomes collected.

Recovered NLP_L0_FINAL.tar.gz, SHA-256 ee6d5d76612112b2e34e9ea258a17d46ef8d03f8f87819ff3e32bc92d156b9c1. Extract privately and run python audit_glm.py /path/to/Dec17 check.csv with normal Python, no -O. Compare check.csv with history/glm.csv. Archived run_control.py matches control_budget.json but contains only four original candidates. The saved calibration includes eight. Do not use that script to reconstruct round two. The actual chosen text is preserved in both frozen JSON records and checked against every trajectory.

| GLM seed 4706 | Turns per issue | Total tokens | Estimated USD | Patches scored | Resolved / 50 |
|---|---:|---:|---:|---:|---:|
| D0r |30.74|12,815,614|3.5910|34|28|
| L0 |29.56|11,423,515|3.1960|35|26|
| D3r |17.02|6,193,011|2.0819|45|28|

150 observed. All 114 nonempty patches cross-checked against harness reports. 36 empty submissions count as failures. First-call counts identical for 50/50 D3r and L0 pairs. Mean paired change −12.54 turns, nominal percentile 95% CI [−16.44, −8.90], 20,000 paired issue resamples. L0 vs D0r −1.18 [−5.44, 3.02]. Five-topic guidance reduced turns against similar-length format restatement. This wording contrast cannot isolate length alone. Resolution equivalence remains unproven. Same V4 issues, new seed. Estimated spend including calibration USD 8.87041224, not a provider invoice.

11 offline tests passed with Python 3.12 and archived package versions. Real mini-swe-agent text parsing and historical play loop, temporary Git repo, mocked API, shell fixture and evaluator. All twelve arms in a single model block, rejected response, patch capture, evaluator timeout and retry, idempotent resume, 36 simulated calls. Also checked reservation races, missing usage, failed transport, drift, cap, lost ledger, duplicate lock, interruption, calibration replay, manifest and synthetic fresh design. No live Docker, ADC, API, real fresh issue fetch or new official benchmark scoring tested. The CLI and host paths still require operator validation. Optional jobs are unexecuted.
