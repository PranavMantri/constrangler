#!/bin/bash
# Run 3: ENFORCED naming ban (arm ban_enf) on run-2 issues, appended to runs/ds2 to pair with note/ban/neutral. Pre-registered: report whatever comes out; primary = resolved ban_enf vs note.
cd $(dirname "$0")/../swe
.venv/bin/python run_arm.py --workers 8 --out runs/ds2 --arms ban_enf --budget ${BUDGET:-16} --repeat --config swe_note_r2.yaml --issues issues50_run2.json --model openai/deepseek-ai/deepseek-v4.1-flash-maas \
  --api_base https://aiplatform.googleapis.com/v1/projects/${GCP_PROJECT:?}/locations/global/endpoints/openapi \
  --gcloud_account ${GCLOUD_ACCOUNT:?} --temp 0.6 --top_p 0.95 2>&1 | grep --line-buffered -E "^[0-9]{2}:[0-9]{2} |budget|jobs|Traceback|Error" 
docker ps -q --filter name=minisweagent- | xargs -r docker rm -f >/dev/null 2>&1
echo DONE
