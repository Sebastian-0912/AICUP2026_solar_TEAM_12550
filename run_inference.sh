#!/bin/bash
# 最終階段的推論：外框選擇 -> 熱斑四個分數（在最終外框上重新計算）-> 判定與後處理 -> 最終提交檔。
# 用法（在本資料夾執行，先啟用 conda 環境）：bash run_inference.sh
# 前置條件（見 README 第 3、4 節）：
#   1. data/、官方權重、DINOv3、本隊權重已放到指定位置
#   2. outputs/ 與 submissions/ 內已有前面階段的結果：由 run_all.sh 的階段 A–G 產生，或解壓縮中間結果包
# 輸出：submissions/20261203_v57_v56-plus-veto-gray-thermal-box-in-eo-glare-region.json
#       預期 SHA-256 e99f30f61fd3792178028b198fff684ee9e7dbd04bd9914d08f4135ca6a0450c
# 設定 MEASURE_LOG=<檔案> 可記錄每一步的時間與 GPU 記憶體峰值。
set -uo pipefail
cd "$(dirname "$0")"
mkdir -p logs outputs/p0/validation outputs/domain_representation submissions
# 兩個留一群組交叉驗證的分數檔（訓練非決定性，以快取提供；決定灰階影像的兩個門檻）
[ -f outputs/p0/validation/oof_scores.npz ] || cp cache/oof_scores.npz outputs/p0/validation/
[ -f outputs/domain_representation/oof_runs_all.npz ] || cp cache/oof_runs_all.npz outputs/domain_representation/
TM2=data/external/teammate/20261203_v42_sam2-sam3_latest-localization.json
N54=20261203_v54_v50-labels-on-teammate-sam2-sam3-outlines-where-error-area-lower.json
N57=20261203_v57_v56-plus-veto-gray-thermal-box-in-eo-glare-region.json
MEAS=$PWD/tools/measure.py
run() {
  echo "+ python $*"
  if [ -n "${MEASURE_LOG:-}" ]; then python -u "$MEAS" "$1" "${@:2}"; else python -u "${@:2}"; fi || { echo "FAILED: $*"; exit 1; }
}
# 1. 外框選擇：逐張影像比較本隊外框與 SAM 外框的誤差面積（不需標註），誤差面積低 0.5 個百分點以上才改用 SAM 外框
run outline_select analysis/tm_outlines.py --base v50 --tm $TM2 --name $N54
# 2. 檢查用流程：以原本的外框重算全部特徵與分數，必須與先前的結果一致，之後才會寫出最終檔
run rows_check     analysis/nb_boxes.py --mode old --out outputs/nb_check
run feats_check    analysis/nb_feats.py --out outputs/nb_check --check --stage crops domain eo e4 dino
# 3. 最終外框上的特徵與分數
run rows_final     analysis/nb_boxes.py --mode new --out outputs/nb2 --tm $TM2 --sel outputs/v54/per_image.json
run feats_final    analysis/nb_feats.py --out outputs/nb2 --stage crops domain eo e4
run resnet         analysis/nb_feats.py --stage resnet --outs outputs/nb_check outputs/nb2
run dino_final     analysis/nb_feats.py --out outputs/nb2 --stage dino
run eobright_check analysis/nb_feats.py --out outputs/nb_check --check --stage eobright
run eobright_final analysis/nb_feats.py --out outputs/nb2 --stage eobright
run boxglare_final analysis/nb_feats.py --out outputs/nb2 --stage boxglare
# 4. 判定、後處理與提交檔
run build          analysis/nb_build.py --out outputs/nb2 --bright --veto --name $N57
python data/evaluation_kit/make_submission.py --check submissions/$N57 || { echo "FAILED: format check"; exit 1; }
sha256sum submissions/$N57
echo "預期：e99f30f61fd3792178028b198fff684ee9e7dbd04bd9914d08f4135ca6a0450c"
