# COMS 4705 · Stage A | December 12
Review before launch. Zero new model calls or cloud jobs by the author of this package. The historical GLM control was recovered. Do not restart it. Use one private persistent directory and one billing owner. Do not clone or reset state. No grade, price, availability or completion guarantees.

## 1 · WSL, read only first
```bash
P=REPLACE_WITH_PROJECT
Z=us-central1-a
VM=swebench-v4
gcloud compute instances describe "$VM" --project="$P" --zone="$Z" --format='value(status)'
```
If stopped, leave it stopped until compute is approved. For an already running authorized host, inspect before touching the old run.
```bash
gcloud compute ssh "$VM" --project="$P" --zone="$Z" --tunnel-through-iap --command='cd ~/nlp_l0_control/Dec17 && (ps -eo pid,etime,stat,args | grep "[r]un_control.py" || true) && tail -10 control.log && ls -la runs/v5_control && find runs/v5_control -name result.json | wc -l && ls -la runs/v5_control/parallel-reservations && wc -l runs/v5_control/spend.jsonl'
```
Keep logs private. If anything is active or reserved, investigate before running any experiment. The archive already covers 150 cells. No need to start a VM for GLM retrieval alone.

## 2 · Stage the code
```bash
gcloud compute scp /mnt/c/Users/USERNAME/Downloads/COMS4705_StageA.zip "$VM":~/COMS4705_StageA.zip --project="$P" --zone="$Z" --tunnel-through-iap
gcloud compute ssh "$VM" --project="$P" --zone="$Z" --tunnel-through-iap
```
On the VM, first install only. For an existing installation skip unzip.
```bash
cd ~
test ! -e StageA && unzip -n COMS4705_StageA.zip
cd ~/StageA
source ~/swebench/.venv/bin/activate
sha256sum --quiet -c SHA256SUMS && python run.py dry
df -h .
docker system df
python run.py host
python test_runner.py
```
If environment versions differ use a separate venv, never change the old one.
```bash
python3 -m venv ~/v6env
source ~/v6env/bin/activate
pip install -r requirements.txt
python run.py host && python test_runner.py
```
Host checks Linux x86 Docker daemon architecture, memory, disk and all 50 archived image IDs. Resolve missing tags from the frozen cache before proceeding. No automatic replacement by latest. Offline checks cannot verify live model support.

Optional historical export after the GLM job has stopped, only if comparing the VM to the archive. This locks the idle controller and writes a new private tarball in HOME. No generation.
```bash
python snapshot.py ~/nlp_l0_control/Dec17
python audit_glm.py ~/nlp_l0_control/Dec17 ~/glm-check.csv
```

## 3 · Read metadata before spending
Use a private terminal. For long jobs start tmux before entering the key and reactivate your environment inside it. Avoid shell tracing and public logs.
```bash
tmux new -s balance
cd ~/StageA
source ~/swebench/.venv/bin/activate
read -rsp 'OpenRouter key ' OPENROUTER_API_KEY
export OPENROUTER_API_KEY
echo
python run.py billing
python run.py prices
```
These GETs inspect key-wide usage and eligible endpoints. No inference. p, cache and o are USD per token. Compare with the dashboard. Only previously observed provider names with explicit tag and advertised seed, temperature, max_tokens qualify. Verify reasoning disabled is supported and prices are flat. Confirm exact tag including any suffix. No automatic substitute. Missing fields or no eligible endpoint require review. For equal suitability prefer the most frequent historical route in history/routes.json. Historical routes were mixed, so fixed provider is a new batch. Seeds are requests, not determinism guarantees.
```bash
read -rp 'Approved DeepSeek tag: ' DS
read -rp 'Approved Gemma tag: ' GM
python run.py select "$DS" "$GM"
```

## 4 · Budget and approvals
| Envelope | USD | Enforcement |
|---|---:|---|
| Prior GLM commitment |12|Held in full, including estimated 8.8704. No automatic release|
| Calibration + 72 pilot cells |5|SQLite|
| All other new inference, including optional |18|SQLite|
| VM, disk and evaluation |20|Owner monitors externally|
| Reserve |15|Unavailable to runner|
| Total |70|Planning ceiling|

The 12 comes out of the proposed 30 remaining inference. Verify actual charges before use. Historical 1×, 2×, 4× projections for the core alone were 8.18, 16.36, 32.71. The last exceeds the available inference allocation. The ledger reserves 110% of full context at the input price plus capped output at the output price and a small buffer. OpenRouter settles from response usage.cost. Vertex uses approved rates with cached usage. Unknown charges remain held. No shared accounting with any external jobs. SQLite cannot cap VM bills, background consumption or provider adjustments. Verify OpenRouter activity and GCP Billing reports by project and SKU before each batch. Confirm course credit eligibility separately. Compute forecast = elapsed VM hours × approved hourly rate + disk, network and other charges. Include evaluator runtime in VM hours once. Stop early if actual commitments, storage or time threaten the ceiling. No release without approval.

## 5 · Paid only after review
Each command below is a separate decision. Run calibration first. It uses Hello and a one-token cap, stops at the first exact D3 count, and freezes each model independently. If no match, stop. Check both locks and provider charges.
```bash
python run.py calibrate PAID
```
Pilot, two workers at most, serial evaluation. Detach with Ctrl-B then D. Use one worker on smaller machines.
```bash
python run.py pilot 2 PAID 2>&1 | tee -a pilot.log
```
Monitor from another terminal.
```bash
cd ~/StageA
source ~/swebench/.venv/bin/activate
python run.py status
python run.py audit core
df -h .
```
After pilot, inspect official reports, first-call counts, charge reconciliation, time and failures. Require 72 complete outcomes including empty patch failures, no unresolved evaluations and valid protocol. Include unchanged pilot cells regardless of results. Use the 2× forecast printed by audit plus measured wall time per issue block × remaining blocks and disk headroom. Freeze a feasible prefix before expansion. No effect-based decisions. 50 is the full target. An approved smaller prefix uses the same command with 4–49 instead of 50 and is locked. Pilot cells are skipped. Re-run the same command to resume.
```bash
python run.py expand 50 2 PAID 2>&1 | tee -a main.log
```
Order follows the original issue list, both models per issue. Different completion times can produce short temporary imbalances. No other job should use these tags concurrently.

## 6 · Recovery
```bash
python run.py stop
python run.py status
```
Stop drains the current cells. Wait for controller exit. A transport interruption, missing usage or route error blocks continuation. Review provider receipts and actual billing, including possible duplicate charges. Only for an outstanding reservation, record confirmed USD and a nonsecret receipt reference.
```bash
read -rp 'Reservation ID: ' ID
read -rp 'Confirmed USD: ' USD
read -rp 'Receipt reference: ' NOTE
python run.py reconcile "$ID" "$USD" "$NOTE"
```
After fixing evaluator issues, retry only saved generations, no API calls. Evaluation consumes VM time. Valid patches invoke the archived official harness in isolated attempts. Empty patches count as failures. Unscored evaluator failures remain unknown. Audit prints worst/best counts including unfinished cells.
```bash
python run.py evaluate core
python run.py audit core
```
For an interrupted generation with no generation.json, preserve it. A replacement generation costs money and needs separate approval. Only after reconciliation, supply the exact path relative to state, e.g. runs/core/DeepSeek/django__django-13568/D7. This archives the attempt and preserves ledger spend. Report replacements separately. Never archive valid outcomes. A failed calibration with a charged but missing receipt requires manual review, never delete state.
```bash
read -rp 'Interrupted cell path: ' CELL
read -rp 'Approved replacement reason: ' REASON
python run.py archive-interrupted "$CELL" "$REASON"
```
After investigating the stop and clearing outstanding reservations, unlock, then repeat the original stage command. Do not unlock on model, pricing or protocol drift.
```bash
python run.py unlock 'Reviewed stop, usage and protocol'
```

## 7 · Optional, only after core
Fresh IDs require the full pinned 500-row dataset on the host. Lock one size 10/15/20/25/40/50 before outcomes. Append any additional known debug IDs to prepare-fresh. The default 105 exclusions give 395 eligible issues, uniform sampling without replacement, probability n/395, no weights. fresh_ranks.json gives zero-based ranks for this default sorted pool. The host writes the actual IDs and separate gold file. Image pulls can cost money and space. Check disk first.
```bash
python run.py prepare-fresh 25
python run.py images
```
Vertex GLM optional only. Independently verify authorization, ADC, model availability, context and pricing in the original inference project. Do not use this project without approval. Rates are USD per million tokens in input, cached input, output order. The runner does not discover Vertex pricing. Confirm existing GLM anchors and weight version compatibility before panel use. If incompatible, defer the panel.
```bash
export GOOGLE_CLOUD_PROJECT=REPLACE_WITH_PROJECT
read -rp 'Input cached output context: ' P_IN P_CACHE P_OUT CTX
python run.py vertex "$P_IN" "$P_CACHE" "$P_OUT" "$CTX" AUTHORIZE-GLM
```
Each extension requires its own feasibility decision. All share the remaining 18. Use evaluate and audit with fresh or panel instead of core. Keep fresh outcomes separate from any model tuning. The panel reuses archived GLM and new D0r/D3r anchors, together with seven new arms on ten frozen issues. No missing anchor imputation.
```bash
python run.py fresh 2 PAID
python run.py audit fresh
```
Only after fresh completes and separate approval
```bash
python run.py panel 2 PAID
python run.py audit panel
```

## 8 · Private export after jobs stop
```bash
python run.py audit core
python run.py export
unset OPENROUTER_API_KEY
```
Review contents privately before sharing. Allowlisted files and common secret pattern screening cannot guarantee that arbitrary logs are secret-free. Keep this original ZIP with the export. In WSL use the printed filename and original shell variables.
```bash
read -rp 'Exact tar.gz filename: ' FILE
gcloud compute scp "$VM":~/"$FILE" "$VM":~/"$FILE.sha256" . --project="$P" --zone="$Z" --tunnel-through-iap
sha256sum -c "$FILE.sha256"
```
Only after retrieval and confirming no other active users/jobs, if authorized
```bash
gcloud compute instances stop "$VM" --project="$P" --zone="$Z"
```
Disk costs may continue. Do not delete the disk or controller state.
