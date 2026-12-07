#!/bin/bash
# Stage-1 ablations on cached features (dev-only selection). usage: bash sweep.sh   (env: PY, VLM_FEAT, SWEEP_OUT)
PY=${PY:-python3}; FEAT=${VLM_FEAT:?}; OUT=${SWEEP_OUT:-./work/sweep}; mkdir -p $OUT; cd "$(dirname "$0")"
REG="--drop 0.3 --in-drop 0.3 --wd 0.2 --ls 0.1"
run(){ n=$1; shift; [ -f $OUT/$n.json ] || $PY train.py --feat-dir $FEAT --out $OUT --name $n --epochs 30 --patience 6 "$@" > $OUT/$n.log 2>&1; tail -1 $OUT/$n.log | cut -c1-150; }
run c01_lr3e-4 --lr 3e-4
run c02_lr1e-4 --lr 1e-4
run c03_lr3e-4_reg --lr 3e-4 $REG
run c04_lr1e-4_reg --lr 1e-4 $REG
run c05_small_reg --lr 3e-4 $REG --d 128 --layers 1
run c06_mean_only --lr 3e-4 $REG --token-sel mean
run c07_grid_only --lr 3e-4 $REG --token-sel grid
run c08_alert5s --lr 3e-4 $REG --alert-window 5
run c09_cw1 --lr 3e-4 $REG --cw-power 1.0
run c10_rank --lr 3e-4 $REG --rank-w 0.5
echo SWEEP DONE
