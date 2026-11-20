#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
read -r rev rel digest < <(python -c 'import json; d=json.load(open("configs/dataset.json")); print(d["revision"], d["path"], d["sha256"])')
url="https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/$rev/$rel"
dest="data/raw/${rel##*/}"
mkdir -p data/raw
exec 9>"$dest.lock"
flock 9
verify() { echo "$digest  $1" | sha256sum --check; }
if [[ -f "$dest" ]]; then verify "$dest"; exit; fi
if [[ -f "$dest.part" ]] && verify "$dest.part"; then mv "$dest.part" "$dest"; exit; fi
curl --location --fail --retry 4 --continue-at - --output "$dest.part" "$url"
verify "$dest.part"
mv "$dest.part" "$dest"
