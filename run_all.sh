#!/bin/bash
# 完整流程：由原始影像與標註出發，依原始執行順序產生最終提交檔。
# 用法（在本資料夾執行，先啟用 conda 環境）：
#   bash run_all.sh            # 依序執行全部階段
#   bash run_all.sh A B        # 只執行指定階段（A B C D E F G H）
# 各階段的輸入、輸出、時間與驗證狀態見 docs/pipeline_steps.md。
# 已完成的步驟多數會自動略過；submissions/ 內已存在的檔案不會被覆寫。
set -uo pipefail
cd "$(dirname "$0")"
mkdir -p logs outputs submissions
SITES="G01 G02 G03 G04 G05 G06 G07 G08 G09 G10 G11 G12"
TM2=data/external/teammate/20261203_v42_sam2-sam3_latest-localization.json
QWEN="--model weights/qwen_reason --candidates outputs/sft_data/candidates.json --mode snap"
MEAS=$PWD/tools/measure.py
# 設定環境變數 MEASURE_LOG=<檔案> 時，每個 Python 步驟的時間與 GPU 記憶體峰值會記錄到該檔（tools/measure.py）
run() {
  echo "+ $*"
  if [ -n "${MEASURE_LOG:-}" ] && [ "$1" = python ]; then
    shift; [ "$1" = "-u" ] && shift
    python -u "$MEAS" "$(basename "$1" .py)" "$@" || { echo "FAILED: $*"; exit 1; }
  else
    "$@" || { echo "FAILED: $*"; exit 1; }
  fi
}
reason() { (cd baseline && run python reason/infer_submission.py --dets ../outputs/$1/detections.json $QWEN --out ../outputs/$1/submission.json); }

stage_setup() {      # baseline 需要的連結（資料放在 data/，見 README）
  for n in train test; do [ -e baseline/data/$n ] || ln -s ../../data/$n baseline/data/$n; done
  for n in test_images.csv make_submission.py sample_submission.json; do [ -e baseline/data/$n ] || ln -s ../../data/evaluation_kit/$n baseline/data/$n; done
}

stage_T() {          # （可略過）重新訓練本隊的模型；略過時使用權重包內的權重
  run python analysis/crack_crops.py
  run python analysis/crack_cls.py --fold all                      # 裂紋 ResNet-18            -> outputs/crack_cls/resnet18_foldall.pt
  run bash analysis/detect_train.sh
  run python analysis/hs_crops.py
  run python analysis/hs_cls.py --fold all                         # 早期熱斑 ResNet-18        -> outputs/hs_cls/hs_all.pt
  PYTHONHASHSEED=0 run python analysis/p0_resnet_folds.py          # 留一群組交叉驗證的 12 次訓練（非決定性）
  run python analysis/p0_validation.py                             # -> outputs/p0/validation/oof_scores.npz
  run python analysis/p0_audit_removed.py
  run bash analysis/dr_run.sh "E4" "$SITES" "0 1 2"                # 鄰近模組比較網路，留一群組 36 次訓練（非決定性）
  run python analysis/dr_collect.py all                            # -> outputs/domain_representation/oof_runs_all.npz
  for s in 0 1 2; do run python analysis/dr_train.py --exp E4 --fold all --seed $s --test; done   # -> runs/E4/all_s{0,1,2}.pt
}

stage_A() {          # 官方 baseline -> v11（2026-11-29 與 2026-12-16 已在空白輸出資料夾重跑驗證，見 docs/pipeline_steps.md）
  stage_setup
  (cd baseline && run python pipeline.py all --reason-model weights/qwen_reason)          # 偵測 + Qwen：v01
  run python analysis/v3_contrast_filter.py test --thr 35
  run python analysis/crack_crops.py
  run python analysis/predict_weights.py --only crack
  run python analysis/v4_crack_relabel.py --drop 0.5 --add 0.75
  reason v4
  run bash analysis/detect_train.sh
  run python analysis/hs_crops.py
  run python analysis/predict_weights.py --only hs
  run python analysis/dino_feats.py
  run python analysis/dino_cls.py --mod IR --predict
  run python analysis/v6_ensemble_relabel.py --out outputs/v6
  reason v6
  run python analysis/v7_domain_relabel.py
  reason v7
  run python analysis/v8_polygons.py --src outputs/v6/submission.json --out outputs/v8/submission.json
  run python analysis/v8_polygons.py --src outputs/v7/submission.json --out outputs/v9/submission.json
  cp -n outputs/v9/submission.json submissions/20261126_v09_v06-domain-hotspots-plus-polygons.json
  run python analysis/v10_build.py
  cp -n outputs/v10/submission.json submissions/20261127_v10_v06-polygons-corrected.json
  cp -n outputs/v11/submission.json submissions/20261127_v11_v10-plus-domain-hotspots-reasons-fixed.json
}

stage_B() {          # 四個熱斑分數的第一版（v13a -> v16）
  mkdir -p outputs/p0/validation outputs/domain_representation     # 兩個留一群組交叉驗證的分數檔：未重新訓練時使用 cache/ 內的檔案
  [ -f outputs/p0/validation/oof_scores.npz ] || cp cache/oof_scores.npz outputs/p0/validation/
  [ -f outputs/domain_representation/oof_runs_all.npz ] || cp cache/oof_runs_all.npz outputs/domain_representation/
  run python analysis/dr_cpu.py hand
  run python analysis/dr_test_fusion.py
  run python analysis/p0_audit_removed.py
  run python analysis/predict_weights.py --only e4
  run python analysis/dr_candidate.py                                   # v13a, v13b
  run python analysis/dr_candidate.py --net E4                          # v14
  run python analysis/dr_candidate.py --net E4 --colour-thr 0.22 0.18   # v15, v16
  run python analysis/dr_test_fusion.py                                 # 再執行一次：把鄰近模組比較網路的測試分數加入 test_scores.npz（後面的階段讀取）
}

stage_C() {          # DINOv3 測試時增強（10 個視角）
  run python analysis/emb_store.py                 # 各組模組的列表 outputs/emb/<組>/meta.json（後面的步驟讀取 IR_test 的列表）
  run python analysis/test_consistency.py
  run python analysis/tta_views.py --set gt
  run python analysis/tta_eval.py --stage label
  run python analysis/tta_eval.py --stage combo
  run python analysis/tta_views.py --set test --views t0 s+ s- tx- tx+ ty- ty+ fh fv r180
  run python analysis/tta_eval.py --stage test --variant A7 --agg logit --ver v28 --match-fc
  run python analysis/tta_eval.py --stage test --variant G9 --agg logit --ver v29 --match-fc
  run python analysis/ironbow.py --stage lut        # 以下四行的結果未用於最終檔，但後面的腳本會讀取 v32
  run python analysis/ironbow.py --stage label
  run python analysis/ironbow.py --stage test
  run python analysis/ironbow.py --stage tta
}

stage_D() {          # 裂紋：多視角一致性與解析度條件（v38、v41）
  for seed in 0 1 2; do
    for fold in G04 G01 G07 G02 G03 G05 G06 G08 G09 G10 G11 G12 all; do run python analysis/ck_resnet.py --fold $fold --seed $seed; done
  done
  for seed in 3 4; do run python analysis/ck_resnet.py --fold all --seed $seed; done
  run python analysis/ck_resnet2.py --prep
  for variant in nb ts; do for seed in 0 1 2; do
    for fold in G04 G01 G07 G02 G03 G05 G06 G08 G09 G10 G11 G12 all; do run python analysis/ck_resnet2.py --variant $variant --fold $fold --seed $seed; done
  done; done
  for s in train_native test train_ts; do run python -u analysis/ck_feats.py --set $s; done
  run python analysis/ck_tracks.py
  run python analysis/dino_cls.py --mod EO --predict   # 早期 EO 分類器在測試 panel 上的分數 outputs/dino/EO_test_scores.json（ck_eval.py 用來核對特徵）
  run python analysis/ck_eval.py
  run python analysis/ck_register.py --stage train
  run python analysis/ck_register.py --stage test
  run python analysis/roof_match.py
  run python analysis/ck_multiview.py
  run python analysis/cand_crack.py
  run python analysis/ck_rule_train.py
  run python analysis/cand_crack.py --min-frames 2
}

stage_E() {          # ResNet（3 個亂數種子，決定性訓練）與 v45
  run python analysis/p17_ironbow.py --stage prep
  run python analysis/p17_ironbow.py --stage feat
  run python analysis/p17_ironbow.py --stage eval
  python analysis/p17_resnet.py --jobs | xargs -P 4 -L 1 sh -c 'python analysis/p17_resnet.py --variant "$0" --fold "$1" --seed "$2" 2>&1 | grep -v Warning | tail -n 1'
  run python analysis/p17_resnet.py --stage eval
  run python analysis/p17_candidate.py                                  # v44, v45, v46
}

stage_F() {          # EO–IR 對位、反光區域、v50
  run python analysis/xm_align.py
  run python analysis/xm_align_modes.py
  run python analysis/xm_assoc.py
  run python analysis/mv_hotspot.py --stage train
  run python analysis/mv_hotspot.py --stage test                        # v47（未採用；其連結檔由後續步驟讀取）
  run python analysis/eo_hint.py
  run python analysis/eo_glare_region.py
  run python analysis/eo_gate.py                                        # v48, v49（未採用；其對位檔由後續步驟讀取）
  run python analysis/eo_glare2.py
  run python analysis/eo_glare_learned.py                               # v50
  run python analysis/box_risk.py                                       # outputs/boxrisk/per_image.csv
}

stage_G() {          # SAM 外框（隊友的流程，另一套環境，見 outline_sam/README.md）
  if [ ! -f "$TM2" ]; then
    echo "請先依 outline_sam/README.md 產生外框檔，或由權重包取得，放到 $TM2"; exit 1
  fi
  sha256sum "$TM2"   # 預期 b02eb8bc1ca18613ee5c5ff78c42156b790e391f6dcc048ccc35f1fabf4cfb7d
}

stage_H() { bash run_inference.sh; }   # 最終階段：外框選擇 -> 四個分數 -> 判定 -> 提交檔

if [ $# -eq 0 ]; then set -- A B C D E F G H; fi
for s in "$@"; do echo "===== stage $s  $(date +%F\ %T)"; stage_$s; done
echo "ALL DONE $(date +%F\ %T)"
