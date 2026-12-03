#!/bin/bash
# In-domain + cross-domain experiments. Pick one with EXPERIMENT=...
#
# EXPERIMENT=dme2  (default)  binary DME vs NORMAL, OCT2017 <-> OCTDL
#   train oct2017(train,val) -> eval oct2017(test)            [in-domain]
#   train oct2017(train,val) -> eval octdl(train+val+test)    [cross, whole OCTDL]
#   train octdl(train,val)   -> eval octdl(test)              [in-domain]
#   train octdl(train,val)   -> eval oct2017(test)            [cross]
#
# EXPERIMENT=neh3  3-class CNV / DRUSEN / NORMAL, NEH_UT <-> Kermany OCT2017
#   train neh_ut(train,val)   -> eval neh_ut(test)            [in-domain]
#   train neh_ut(train,val)   -> eval kermany3(test)          [cross]      (needs kermany3)
#   train kermany3(train,val) -> eval kermany3(test)          [in-domain]  (needs kermany3)
#   train kermany3(train,val) -> eval neh_ut(train+val+test)  [cross, whole NEH_UT]
#   SETS controls which datasets are used. Default "neh_ut" = NEH_UT in-domain only.
#   Add kermany3 (SETS="neh_ut kermany3") for the full 4-pair experiment.
#
# Each for both adaptation = lp (linear probe) and finetune. One run (seed 0) each.
#
# Prerequisites for neh3:
#   python prepare_neh_ut.py --src "<Labeled Retinal OCT Dataset dir>" --out ./neh_ut
#   python make_class_subset.py --src "<Kermany OCT2017/OCT2017>" --dst ./kermany3 \
#          --classes CNV DRUSEN NORMAL                  (only if SETS includes kermany3)
#
# Usage:  bash run_cross_domain.sh                       # dme2: train (skips finished) + evaluate + summarize
#         EXPERIMENT=neh3 bash run_cross_domain.sh       # NEH_UT in-domain only
#         EXPERIMENT=neh3 SETS="neh_ut kermany3" bash run_cross_domain.sh
#         SKIP_TRAIN=1 bash run_cross_domain.sh          # evaluation + summary only
#         ADAPTATIONS="lp" bash run_cross_domain.sh      # subset
set -e

MODEL="RETFound_dinov2"
MODEL_ARCH="retfound_dinov2"
FINETUNE="RETFound_dinov2_meh"
OUT="output_dir"
ADAPTATIONS="${ADAPTATIONS:-lp finetune}"   # lp first: it is much faster
EXPERIMENT="${EXPERIMENT:-dme2}"

case "${EXPERIMENT}" in
  dme2)
    NCLS=2
    CLASSES="DME NORMAL"
    SETS="${SETS:-oct2017 octdl}"
    declare -A DPATH=( [oct2017]="./OCT2017" [octdl]="./octdl" )
    ;;
  neh3)
    NCLS=3
    CLASSES="CNV DRUSEN NORMAL"
    SETS="${SETS:-neh_ut}"
    declare -A DPATH=( [neh_ut]="./neh_ut" [kermany3]="./kermany3" )
    ;;
  *) echo "unknown EXPERIMENT=${EXPERIMENT} (use dme2 or neh3)"; exit 1 ;;
esac
EVAL_OUT="${OUT}/cross_domain_${NCLS}cls"

UNAME_S="$(uname -s 2>/dev/null || echo Unknown)"
if [ "$OS" = "Windows_NT" ] || echo "$UNAME_S" | grep -Eq "(MINGW|MSYS|CYGWIN)"; then
  LAUNCH="python -u"
else
  LAUNCH="torchrun --nproc_per_node=1 --master_port=48766"
fi

has_set() { [[ " ${SETS} " == *" $1 "* ]]; }

train() {  # $1=dataset tag, $2=adaptation
  local task="${MODEL_ARCH}_${1}_${NCLS}cls_${2}"
  if [ -f "${OUT}/${task}/checkpoint-best.pth" ]; then
    echo "[train] ${task}: checkpoint exists, skipping"; return
  fi
  echo "[train] ${task}"
  $LAUNCH main_finetune.py \
    --model "${MODEL}" --model_arch "${MODEL_ARCH}" --finetune "${FINETUNE}" \
    --savemodel --global_pool --batch_size 24 --world_size 1 --epochs 50 \
    --nb_classes "${NCLS}" --data_path "${DPATH[$1]}" --input_size 224 \
    --task "${task}" --adaptation "$2" --output_dir "${OUT}"
}

evaluate() {  # $1=train tag, $2=adaptation, $3=test set tag, $4=test name, $5...=splits
  local task="${MODEL_ARCH}_${1}_${NCLS}cls_${2}"
  local path="${DPATH[$3]}" name="$4"; shift 4
  python cross_domain_eval.py \
    --checkpoint "${OUT}/${task}/checkpoint-best.pth" \
    --data_path "${path}" --splits "$@" --classes ${CLASSES} \
    --test_name "${name}" --out_root "${EVAL_OUT}"
}

for ADAPT in ${ADAPTATIONS}; do
  if [ -z "${SKIP_TRAIN}" ]; then
    for S in ${SETS}; do train "${S}" "${ADAPT}"; done
  fi
  if [ "${EXPERIMENT}" = "dme2" ]; then
    evaluate oct2017 "${ADAPT}" oct2017 oct2017_test test
    evaluate oct2017 "${ADAPT}" octdl   octdl_all    train val test
    evaluate octdl   "${ADAPT}" octdl   octdl_test   test
    evaluate octdl   "${ADAPT}" oct2017 oct2017_test test
  else
    evaluate neh_ut "${ADAPT}" neh_ut neh_ut_test test
    if has_set kermany3; then
      evaluate neh_ut   "${ADAPT}" kermany3 kermany3_test test
      evaluate kermany3 "${ADAPT}" kermany3 kermany3_test test
      evaluate kermany3 "${ADAPT}" neh_ut   neh_ut_all    train val test
    fi
  fi
done

python summarize_cross_domain.py "${EVAL_OUT}"
