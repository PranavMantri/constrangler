#!/usr/bin/env bash
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
cd ~/Overnight/StageA
source ~/swebench/.venv/bin/activate
export GOOGLE_CLOUD_PROJECT=REPLACE_WITH_PROJECT
export GOOGLE_CLOUD_QUOTA_PROJECT=REPLACE_WITH_PROJECT
unset OPENROUTER_API_KEY
# Only add new files, never overwrite the frozen V1 bundle.
for f in v2.py v2_routes.py test_v2.py test_v2_agent.py; do
  if [[ -e "$f" ]]; then cmp "$src/$f" "$f"; else cp "$src/$f" "$f"; fi
done
python run.py dry
python test_v2.py
python test_v2_agent.py
# A real error is not an intentional stop; leave V1 untouched if blocked.
[[ ! -e state/HOLD && ! -e state/STOP ]]
echo 'V2 tests passed. Draining V1 at cell boundaries.'
python run.py stop
while pgrep -f '[p]ython(3(\.[0-9]+)?)? .*run\.py (expand|pilot|audit|export)' >/dev/null; do
  sleep 10
done
sleep 5
[[ ! -e state/HOLD && -e state/STOP ]]
# Verify ledger is settled and all partial generations are in resumable form.
python - <<'PY'
import design,ledger,runtime
with ledger.lock(design.S/'controller.lock'):
    ledger.clean()
    assert not (design.S/'HOLD').exists()
    assert design.read(design.S/'target.json')['issues']==37
    for r in design.core():runtime.guard(runtime.dest(r))
PY
python run.py unlock 'Intentional V1 drain for V2 concurrency upgrade; settled ledger and no interrupted cells checked.'
python -u v2.py PAID
