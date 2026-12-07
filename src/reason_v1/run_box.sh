#!/bin/bash
# Arm R box launcher. NOT run (audit first). Single RTX 4090 (<= $0.56/h), layout ./work like the culprit box. No Nexar videos, no HF token (all models public).
#   STAGE=deps     pip + fetch VideoMAEv2 modeling_finetune.py (public GitHub raw) -> ./work/code
#   STAGE=data     build_data.py train/val/test sample files (CPU); needs ./work/data/culprits.json for WHERE + culprit class (without it WHERE=unknown for ~90% of events)
#   STAGE=cache    r_cache.py: decode only the needed VN clips to 224 / 8 fps (CPU, ~10 min U)
#   STAGE=teacher_probe  2 windows through Qwen2.5-VL-7B (class names U) - run this before the full teacher
#   STAGE=teacher  teacher gen (<= 40 min) + clean (prints keep rate + distinct ratio) + rebuild train samples with teacher text
#   STAGE=train    heat ON (default) ;  STAGE=train_noheat  same data/seed, heat OFF (the ablation)
#   STAGE=eval     VN val for both checkpoints (test is run ONCE by hand after reading val: STAGE=test)
set -e
export FV_BOX=1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
cd ./work/repo/eval/fcw/reason
PY=${PY:-/venv/main/bin/python}; STAGE=${STAGE:?}; W=./work/work/reason; O=${R_OUT:-./work/out/reason}; mkdir -p $W $O
TRUNK=${TRUNK:-./work/data/ckpt/student_vits_kd_vn.pt}     # the culprit-heat retrain drops in here: TRUNK=./work/out/kdvn_culprit_A.pt
NORM=${NORM_PER_SPLIT:-300}
case $STAGE in
  deps) $PY -m pip install -q "transformers>=4.57" accelerate pillow opencv-python-headless scikit-learn timm einops 2>&1 | tail -2
        mkdir -p ./work/code && wget -q -O ./work/code/modeling_finetune.py https://raw.githubusercontent.com/OpenGVLab/VideoMAEv2/master/models/modeling_finetune.py ;;
  data) for s in train val test; do $PY build_data.py --split $s --max-normals $([ $s = train ] && echo $NORM || echo 100) --out $W/samples_$s.jsonl | tail -45 > $W/stats_$s.json; done; cat $W/stats_train.json | head -30 ;;
  cache) $PY r_cache.py --samples $W/samples_train.jsonl $W/samples_val.jsonl $W/samples_test.jsonl ;;
  teacher_probe) $PY teacher.py gen --samples $W/samples_train.jsonl --out $W/teacher_probe.jsonl --probe --batch 2; cat $W/teacher_probe.jsonl ;;
  teacher) $PY teacher.py gen --samples $W/samples_train.jsonl --out $W/teacher_raw.jsonl --max-minutes 40 --normals 300
        $PY teacher.py clean --raw $W/teacher_raw.jsonl --out $W/teacher_clean.jsonl | tee $W/teacher_stats.json
        $PY build_data.py --split train --max-normals $NORM --teacher $W/teacher_clean.jsonl --out $W/samples_train_teacher.jsonl | tee $W/stats_train_teacher.json | head -40 ;;
  train) $PY r_train.py --samples $W/samples_train_teacher.jsonl --dev $W/samples_val.jsonl --trunk-ckpt $TRUNK --out $O --name armR_heat ;;
  train_noheat) $PY r_train.py --samples $W/samples_train_teacher.jsonl --dev $W/samples_val.jsonl --trunk-ckpt $TRUNK --out $O --name armR_noheat --no-heat ;;
  eval) for n in heat noheat; do $PY r_evaluate.py --ckpt $O/armR_$n.pt --samples $W/samples_val.jsonl --split val --train-samples $W/samples_train_teacher.jsonl --out $O/eval_val_$n; done ;;
  test) for n in heat noheat; do $PY r_evaluate.py --ckpt $O/armR_$n.pt --samples $W/samples_test.jsonl --split test --train-samples $W/samples_train_teacher.jsonl --out $O/eval_test_$n; done ;;
esac
