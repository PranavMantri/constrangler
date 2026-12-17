#!/usr/bin/env bash
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
cd ~/Overnight/StageA
source ~/swebench/.venv/bin/activate
export GOOGLE_CLOUD_PROJECT=REPLACE_WITH_PROJECT
export GOOGLE_CLOUD_QUOTA_PROJECT=REPLACE_WITH_PROJECT
unset OPENROUTER_API_KEY
for f in v3.py test_v3.py; do
  if [[ -e "$f" ]]; then cmp "$src/$f" "$f"; else cp "$src/$f" "$f"; fi
done
python run.py dry
python test_v3.py
python test_v2_agent.py
[[ ! -e state/HOLD && ! -e state/STOP ]]
pgrep -f '^([^ ]*/)?python(3(\.[0-9]+)?)? -u v2\.py PAID$' >/dev/null || { echo 'V2 not active; inspect status, no switch'; exit 1; }
# Require a fresh successful V2 export before removing our intentional STOP.
old=$(find "$HOME" -maxdepth 1 -name 'stageA-*.tar.gz.sha256' -printf '%f\n' | sort | tail -1)
echo 'V3 tests passed; draining V2 at cell boundaries.'
python run.py stop
while pgrep -f '^([^ ]*/)?python(3(\.[0-9]+)?)? -u v2\.py PAID$' >/dev/null; do sleep 5; done
[[ ! -e state/HOLD && -e state/STOP ]]
new=$(find "$HOME" -maxdepth 1 -name 'stageA-*.tar.gz.sha256' -printf '%f\n' | sort | tail -1)
[[ -n "$new" && "$new" != "$old" ]] || { echo 'No fresh V2 snapshot; STOP preserved for review'; exit 1; }
(cd "$HOME" && sha256sum -c "$new")
python - <<'PY2'
import design,ledger,runtime,v2
with ledger.lock(design.S/'controller.lock'):
    ledger.clean()
    assert not (design.S/'HOLD').exists()
    assert design.read(design.S/'target.json')['issues']==37
    for r in design.core():v2.archive_count(r);runtime.guard(runtime.dest(r))
PY2
python run.py unlock 'Intentional V2 drain for V3 scheduling; fresh V2 export verified and ledger settled.'
python -u v3.py PAID
