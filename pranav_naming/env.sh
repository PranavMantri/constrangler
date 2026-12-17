# Source from the repo root: makes the shared modules importable from every folder.
R="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="$R/json_rule:$R/code_rules:$R/mention_ban/prompting:$R/concision_dpo${PYTHONPATH:+:$PYTHONPATH}"
