#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
unset OPENROUTER_API_KEY
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p out
exec 9>out/offline.lock
flock -n 9 || exit 1
if [[ ! -f env/bin/activate ]]; then python3 -m venv env; fi
source env/bin/activate
if [[ ! -f env/ready ]]; then
 pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
 grep -v '^torch' v5/requirements.txt >out/deps.txt
 pip install -r out/deps.txt
 touch env/ready
fi
dojob(){
 local id=$1
 shift
 if [[ -f out/$id.done ]];then return;fi
 echo "$(date) $id"
 if "$@" >"out/$id.log" 2>&1;then touch "out/$id.done";else echo "$id FAILED see out/$id.log";fi
}
python StageA/audit_glm.py glm out/glm.csv
cmp out/glm.csv StageA/history/glm.csv
python collect.py "${STATE:-StageA/state}"
python report.py
dojob reproduce bash s1/reproduce_stage1.sh v5 out/reproduced
dojob selector python selector.py
dojob transfer python neural.py transfer
dojob curves python s1/learning_curves.py v5 out/curves
if [[ "${ROBERTA:-1}" == 1 ]];then
 mkdir -p raw
 tar xzf v5/inputs/NLP_V4_FINAL.tar.gz -C raw
 if pip install 'spacy>=3.8,<3.9' spacy-curated-transformers https://github.com/explosion/spacy-models/releases/download/en_core_web_trf-3.8.0/en_core_web_trf-3.8.0-py3-none-any.whl;then
 dojob modalities python neural.py modal
 fi
fi
python collect.py "${STATE:-StageA/state}"
python report.py
ls out/*.done
