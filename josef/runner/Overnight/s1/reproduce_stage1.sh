#!/usr/bin/env bash
set -euo pipefail
V5=$(realpath "$1")
OUT=$(realpath -m "${2:-./reproduced}")
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$OUT"
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
(cd "$V5" && sha256sum -c SHA256SUMS.txt > "$OUT/v5_integrity.log")
tar -xzf "$V5/inputs/NLP_V4_FINAL.tar.gz" -C "$TMP"
python "$HERE/offline_audit.py" "$V5" "$OUT"
python "$HERE/modality_linear.py" "$V5" "$TMP/Dec17" "$OUT"
python "$HERE/paired_modality.py" "$OUT"
python "$HERE/make_balance_manifest.py" "$V5" "$OUT"
python "$HERE/learning_curves.py" "$V5" "$OUT" --pilot
