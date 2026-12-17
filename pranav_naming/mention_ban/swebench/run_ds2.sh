#!/bin/bash
# DeepSeek V4.1 Flash via Vertex AI (Vertex AI MaaS), 50 issues x 3 arms. Run 2: rule repeated every step, harder issues not naming fn. Budget guard $18.
# Resume 19:21Z: BUDGET=19 for remaining ~68 runs (run2 total ~$38).
cd $(dirname "$0")/../swe
.venv/bin/python run_arm.py --workers 8 --out runs/ds2 --budget ${BUDGET:-18} --repeat --config swe_note_r2.yaml --issues issues50_run2.json --model openai/deepseek-ai/deepseek-v4.1-flash-maas \
  --api_base https://aiplatform.googleapis.com/v1/projects/${GCP_PROJECT:?}/locations/global/endpoints/openapi \
  --gcloud_account ${GCLOUD_ACCOUNT:?} --temp 0.6 --top_p 0.95 2>&1 | grep --line-buffered -E "^[0-9]{2}:[0-9]{2} |budget|jobs|Traceback|Error" 
docker ps -q --filter name=minisweagent- | xargs -r docker rm -f >/dev/null 2>&1
echo DONE
