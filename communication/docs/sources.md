# Source and attribution notes

[Project](../README.md) · [Data dictionary](../data/README.md) · [How to reproduce](reproduction.md)

## Study

Kanav Arora. 2026. *The Communication Tax: How Brevity Instructions Change Agent Behavior*. Research manuscript and accompanying code. [Machine-readable citation](../CITATION.cff)

CommShift is a matched dataset built from runs on existing benchmarks. The study also includes controlled phone experiments, two new Python task collections, a separate editor for user-facing messages, and an intervention on Gemma's attention memory. The experiment drivers here have been organized for local use. They omit the original batch scheduling and provider infrastructure.

All users in these experiments were simulated. AI assistants contributed to study design, task construction, implementation, analysis of saved traces, literature review, drafting and figure preparation. Model judgments about questions and conversations should be distinguished from human usability evidence.

## Benchmarks

Cite the upstream work for each environment you use. The release includes measurements, task identifiers and the study's adaptations. Obtain upstream environments and their data separately under their respective terms.

| Source | Use in this study |
| --- | --- |
| [τ²-bench](https://arxiv.org/abs/2506.07982v1) | Telecom repairs, banking, airline and retail. The controlled phone code uses [revision c06b07d](https://github.com/sierra-research/tau2-bench/tree/c06b07dd7c4d4ec61ba6ff9bcdf0b15dd7ef36d4). See the [upstream MIT notice](licenses/tau2-bench.txt) for the telecom materials. |
| [CAR-bench](https://aclanthology.org/2026.acl-long.1886/) | Base tasks, state and policy components, route disclosures |
| [Gaia2](https://arxiv.org/abs/2602.11964) | Ambiguity tasks and information retrieval |
| [UserBench](https://arxiv.org/abs/2507.22034v1) | User preferences and searches |
| [HiL-Bench](https://arxiv.org/abs/2604.09408) | SQL tasks with requirements available on request or supplied initially |
| [MediQ](https://arxiv.org/abs/2406.00922) | Question asking with missing information |
| [AgentClinic](https://arxiv.org/abs/2405.07960) | Test requests in text-only clinical simulations |

The separate no-user coding check uses a sample of [LiveCodeBench](https://arxiv.org/abs/2403.07974) problems in a mini coding harness. It is outside the eleven CommShift settings.

## Instructions and interventions

- The 25/100-word condition uses a guideline described in [Anthropic's Claude Code report](https://www.anthropic.com/research/april-23-postmortem). The study evaluates that wording in its own task environments.
- The Caveman condition uses the [Caveman](https://github.com/JuliusBrussee/caveman) style instruction by Julius Brussee, © 2026. The direct instruction is stored in [conditions.json](../experiments/telecom/conditions.json). The study adapted the wording for the separate editor and notices. Upstream materials include the [license](licenses/caveman-LICENSE.txt), [notice](licenses/caveman-NOTICE.txt) and [earlier MIT terms](licenses/caveman-LICENSE-MIT.txt). Only the style instructions are used here.
- The internal experiment follows the general intervention method described in [Towards Best Practices of Activation Patching in Language Models](https://arxiv.org/abs/2309.16042). The implementation targets a locally supplied Gemma checkpoint. Model weights are excluded.

The files under `docs/licenses/` apply to the corresponding upstream materials. This archive does not grant rights to third-party model weights, data or services.
