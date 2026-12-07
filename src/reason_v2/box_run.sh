#!/bin/bash
# Reasoning v2 box launcher. NOT RUN (audit first). One RTX 4090, fresh pytorch 2.5.1 / CUDA 12.4 image, layout ./work. Everything marked (U) is unverified on a GPU.
#   STAGE=deps         pinned pip installs (checks Qwen3-VL imports)
#   STAGE=data         rclone the frame pack from Drive -> ./work/work/reason2/data, check counts   (pack is built on the Mac, see README: r2_data.py x3 + tar)
#   STAGE=model        download Qwen/Qwen3-VL-4B-Instruct (public, no HF token; ~9 GB bf16 (U))
#   STAGE=zeroshot     base model, same prompt, VN val + test       -> $O/eval_{val,test}_zeroshot
#   STAGE=train        QLoRA r16, 3 epochs max, early stop            -> $O/adapter_best, train_log.json
#   STAGE=eval_val     fine-tuned on full VN val                      -> $O/eval_val_ft
#   STAGE=test         fine-tuned on VN test (ONCE, after reading val); both eval stages run --mark both and --mark none, zero-shot only --mark both
#   STAGE=all          deps data model zeroshot train eval_val test
# Env: MODEL_ID (default Qwen/Qwen3-VL-4B-Instruct), FAMILY (qwen3vl|smolvlm2; fallback: FAMILY=smolvlm2 MODEL_ID=HuggingFaceTB/SmolVLM2-2.2B-Instruct), IMG_SIDE (448; 640 = 2x tokens), MARK (both|box|crop|none),
#      DRIVE_PACK (remote:data/reason2/frames_v2.tar  (U: path is where the pack SHOULD be uploaded)), RCLONE_CONF (./work/.config/rclone/rclone.conf), TRAIN_ARGS (extra r2_train args).
set -e
set -o pipefail
ulimit -n 65536
export OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 HF_HOME=./work/hf
cd "$(dirname "$0")"
PY=${PY:-$(command -v python)}; STAGE=${STAGE:?set STAGE}; W=./work/work/reason2; D=$W/data; O=${R2_OUT:-./work/out/reason2}; mkdir -p $W $O ./work/hf
MODEL_ID=${MODEL_ID:-Qwen/Qwen3-VL-4B-Instruct}; FAMILY=${FAMILY:-qwen3vl}; IMG_SIDE=${IMG_SIDE:-448}; MARK=${MARK:-both}
DRIVE_PACK=${DRIVE_PACK:-remote:data/reason2/frames_v2.tar}; export RCLONE_CONFIG=${RCLONE_CONF:-./work/.config/rclone/rclone.conf}
log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a $O/progress.log; }
COMMON="--family $FAMILY --model-id $MODEL_ID --root $D --mark $MARK --img-side $IMG_SIDE"
run() {
case $1 in
  deps)
    # versions: torch 2.5.1/cu124 comes with the image. transformers 4.57.1 = first line with Qwen3-VL (checked on the Mac: `from transformers import Qwen3VLForConditionalGeneration` works, with huggingface_hub 0.36.2, peft 0.17.1).
    # huggingface_hub: v1 needed ==0.26.5 (httpx bug); transformers 4.57 REQUIRES >=0.34,<1.0, so the v1 pin is dropped (0.34+ talks through requests, not httpx; U that v1's bug is gone on the box -> the gate below imports + resolves a file).
    pip uninstall -y opencv-python opencv-contrib-python >/dev/null 2>&1 || true
    $PY -m pip install -q "transformers==4.57.1" "peft==0.17.1" "accelerate>=1.1,<2" "huggingface_hub>=0.34,<1.0" "bitsandbytes==0.45.5" "torchvision==0.20.1" "numpy<2.1" pillow opencv-python-headless safetensors scikit-learn 2>&1 | tail -3
    $PY - <<'PYEOF'
import torch, transformers, peft, bitsandbytes, huggingface_hub, cv2
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), "| transformers", transformers.__version__, "| peft", peft.__version__, "| bnb", bitsandbytes.__version__, "| hub", huggingface_hub.__version__, "| cv2", cv2.__version__)
assert torch.cuda.is_available()
from huggingface_hub import hf_hub_download; print("hub ok:", hf_hub_download("Qwen/Qwen3-VL-4B-Instruct", "config.json", cache_dir="./work/hf"))
PYEOF
    $PY test_r2.py ;;
  data)
    if [ ! -f $D/samples_train.jsonl ]; then mkdir -p $D $W/dl; rclone copy "$DRIVE_PACK" $W/dl --progress --stats 30s; tar -xf $W/dl/$(basename $DRIVE_PACK) -C $D; fi
    for s in train val test; do $PY -c "
import json,sys; sys.path.insert(0,'.'); import r2_common as C
rows=C.K.read_jsonl('$D/samples_$s.jsonl'); import os
miss=[p for r in rows for p in r['frames']+([r['crop']] if r['crop'] else []) if not os.path.exists('$D/'+p)]
print('$s', len(rows), 'rows,', len({r['clip'] for r in rows}), 'clips, missing files:', len(miss)); assert not miss
"; done
    cat $D/stats_*.json | grep -E '"(split|v2_rows|bytes_mb|with_box)"' ;;
  model)
    $PY -c "from huggingface_hub import snapshot_download; print(snapshot_download('$MODEL_ID', cache_dir='./work/hf'))"; du -sh ./work/hf ;;
  zeroshot)
    for s in val test; do $PY r2_eval.py --name zeroshot $COMMON --mark both --samples $D/samples_$s.jsonl --split $s --train-samples $D/samples_train.jsonl --out $O/eval_${s}_zeroshot; done ;;
  train)
    $PY r2_train.py $COMMON --train $D/samples_train.jsonl --dev $D/samples_val.jsonl --out $O --mark-dropout 0.3 --epochs 3 --micro-batch 2 --accum 8 --lr 2e-4 --max-minutes 150 $TRAIN_ARGS ;;
  eval_val|test)
    sp=${1/eval_val/val}; sp=${sp/test/test}
    for mk in both none; do
      $PY r2_eval.py --name ft_$mk $COMMON --mark $mk --adapter $O/adapter_best --samples $D/samples_$sp.jsonl --split $sp --train-samples $D/samples_train.jsonl --out $O/eval_${sp}_ft_$mk
    done
    $PY r2_report.py --run zeroshot_both=$O/eval_${sp}_zeroshot --run ft_both=$O/eval_${sp}_ft_both --run ft_nohint=$O/eval_${sp}_ft_none --v1 v1_samples/v1_val_metrics.json --out $O/report_$sp.md --n 20 ;;
esac
}
if [ "$STAGE" = all ]; then STAGES="deps data model zeroshot train eval_val test"; else STAGES=$STAGE; fi
for s in $STAGES; do log "START $s"; run $s 2>&1 | tee -a $O/$s.log; log "DONE $s"; done
