# Constrangler: code for the COMS 4705 final project

**Say Less, Do Less? Measuring, Explaining and Mitigating What Output Rules Cost LLM Agents**
Kanav Arora, Josef Sarfati Korich and Pranav Y Mantri

Each study lives in its own folder with its own README, requirements and data.

| folder | study |
|---|---|
| [`kanav_communication/`](kanav_communication/) | Communication tax: brevity rules on tau2-bench telecom and other CommShift settings, Solver–Communicator. Offline reproduction: `python3 reproduce.py`; report figures: `python figures.py`. |
| [`josef_work_notes/`](josef_work_notes/) | Work-note instructions for coding agents on SWE-bench Verified: note-instruction runners, length control, prompt router, offline analysis. |
| [`pranav_naming/`](pranav_naming/) | Naming restriction in code explanations (prompting, BigCodeBench, SWE-bench, DPO/GRPO training), plus concision DPO, word-ban/resource code rules and the JSON rule. |
