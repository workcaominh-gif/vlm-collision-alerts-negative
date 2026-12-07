#!/bin/bash
# GPU-box launcher: fresh single-GPU rented GPU box (PyTorch image), /content paths like the other launchers. Resumable: every step skips finished work.  Usage:  bash run_box.sh <step>
#   steps: deps | pull | data | cache224 | probe | extract | train | eval | push | test | all     (all = everything except `test`)
#   `test` scores the official Nexar test ONCE with the checkpoint locked on dev: run it by hand after looking at the dev numbers.
# Drive (rclone remote `gdrive`, token JSON in ./work/.drive_token.json as in queue_jepa_self.sh): reads remote:data/split.json (optional: the repo copy eval/results/fcw/split.json is used
#   if absent), writes remote:data/vlm_alert/<tag>/ (checkpoint, json, logs; features are NOT uploaded). Nexar videos are NOT on Drive: they come from HF (HF_TOKEN).
# Env: MODEL (default SmolVLM2-500M-Video-Instruct; fallback HuggingFaceTB/SmolVLM2-2.2B-Instruct), RES (224), GRID (4), HF_TOKEN (data only; never echoed),
#      R (work dir, default /content), REPO (repo subset copied to the box, default ./work/repo: needs eval/fcw/*.py and eval/results/fcw/split.json).
set -euo pipefail
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
R=${R:-/content}; REPO=${REPO:-./work/repo}; PY=${PY:-python3}
MODEL=${MODEL:-HuggingFaceTB/SmolVLM2-500M-Video-Instruct}; RES=${RES:-224}; GRID=${GRID:-4}
TAG=$(echo "$MODEL" | tr '/' '_' | tr -c 'A-Za-z0-9_\n-' '_')_r${RES}g${GRID}
export VLM_CLIPS224=${VLM_CLIPS224:-$R/clips224} VLM_SOLUTION=${VLM_SOLUTION:-$R/nexar/solution.csv}
export VLM_FEAT=${VLM_FEAT:-$R/vlm_feat_$TAG} VLM_OUT=${VLM_OUT:-$R/vlm_out_$TAG}
V=$REPO/eval/fcw/vlm_alert; mkdir -p "$R" "$VLM_OUT"; cd "$V"
log(){ echo "$(date +%H:%M:%S) $*"; }
step=${1:-all}

pull(){   # optional Drive copy of split.json (same split R3 used); falls back to the repo copy
  command -v rclone >/dev/null && [ -f ./work/.drive_token.json ] && RCLONE_DRIVE_TOKEN="$(cat ./work/.drive_token.json)" rclone copyto remote:data/split.json "$R/split.json" --tpslimit 4 || true
  [ -s "$R/split.json" ] || cp "$REPO/eval/results/fcw/split.json" "$R/split.json"
  $PY -c "import json;d=json.load(open('$R/split.json'));print('split',len(d),{k:list(d.values()).count(k) for k in set(d.values())})"
}
push(){   # results only (small): checkpoint, eval jsons, logs
  RCLONE_DRIVE_TOKEN="$(cat ./work/.drive_token.json)" rclone copy "$VLM_OUT" "remote:data/vlm_alert/$TAG" --tpslimit 4 --include "*.json" --include "*.pt" --include "*.log"
}
deps(){ $PY -m pip install -q -U "transformers>=4.50" accelerate scikit-learn pandas opencv-python-headless huggingface_hub tabulate; }
data(){   # ~31 GB of Nexar videos + solution.csv (skipped when present). HF_TOKEN must be in the environment.
  [ -f "$R/nexar/solution.csv" ] && [ -d "$R/nexar/test-public" ] && { log "nexar present"; return; }
  : "${HF_TOKEN:?set HF_TOKEN to download nexar-ai/nexar_collision_prediction}"
  $PY - <<PY
import os
from huggingface_hub import snapshot_download
snapshot_download(repo_id='nexar-ai/nexar_collision_prediction', repo_type='dataset', local_dir='$R/nexar', token=os.environ['HF_TOKEN'],
                  allow_patterns=['train/**','test-public/**','test-private/**','*.csv','*.py'], max_workers=8)
PY
}
cache224(){   # the SAME clips224 cache R3 was trained/scored on (fcw_student.build_cache); skipped clips are not re-decoded
  $PY - <<PY
import sys, json
sys.path.insert(0, '$REPO/eval/fcw'); import fcw_student as S
split = json.load(open('$R/split.json'))
S.build_cache(S.train_rows('$R/nexar', split), '$VLM_CLIPS224', workers=8)
S.build_cache(S.test_rows('$R/nexar'), '$VLM_CLIPS224', workers=8)
PY
}
probe(){   # gate: the tower must load and give finite features on 2 real clips before the long run
  $PY extract.py --model "$MODEL" --clips224 "$VLM_CLIPS224" --out "$R/probe_$TAG" --parts val --limit 2 --res "$RES" --grid "$GRID"
  $PY -c "import numpy as np,glob; f=sorted(glob.glob('$R/probe_$TAG/val_*.npy'))[0]; a=np.load(f); print('probe',f,a.shape,a.dtype,float(np.abs(a).mean())); assert np.isfinite(a.astype('f4')).all()"
}
extract(){ $PY extract.py --model "$MODEL" --clips224 "$VLM_CLIPS224" --out "$VLM_FEAT" --res "$RES" --grid "$GRID" 2>&1 | tee -a "$VLM_OUT/extract.log"; }
train(){ $PY train.py --feat-dir "$VLM_FEAT" --out "$VLM_OUT" --name vlm_head ${TRAIN_ARGS:-} 2>&1 | tee -a "$VLM_OUT/train.log"; }
eval_dev(){ $PY evaluate.py --ckpt "$VLM_OUT/vlm_head.pt" --feat-dir "$VLM_FEAT" --out "$VLM_OUT/eval_dev.json"; }
test_(){ $PY evaluate.py --ckpt "$VLM_OUT/vlm_head.pt" --feat-dir "$VLM_FEAT" --test --out "$VLM_OUT/eval_test.json"; }

case $step in
  deps) deps;; pull) pull;; push) push;; data) data;; cache224) cache224;; probe) probe;; extract) extract;; train) train;; eval) eval_dev;; test) test_;;
  all) log start; deps; pull; data; cache224; probe; extract; train; eval_dev; push; log "dev done; run: bash run_box.sh test";;
  *) echo "unknown step $step"; exit 2;;
esac
log "$step done"
