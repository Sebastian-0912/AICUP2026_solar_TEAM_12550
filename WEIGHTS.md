# 權重與中間檔

repo 內不含任何權重。**我們提供的權重只有本隊自己訓練的模型**（第 2、3 節）；主辦單位與第三方的權重請依第 1 節的來源自行取得，本隊不轉發。
下載連結：<https://github.com/Sebastian-0912/AICUP2026_solar_TEAM_12550/releases/tag/v1.0>（本隊上傳的三個壓縮檔：`TEAM_12550_weights_ours.zip`、`TEAM_12550_outline_assets.zip`、`TEAM_12550_intermediate_cache.zip`）。

## 1. 官方與公開的權重（請依來源取得）

| 放置位置 | 大小 | SHA-256 | 來源 |
|---|---|---|---|
| `baseline/prb/runs/train/pv/weights/best.pt` | 117.6 MiB | `5d714cefbd37fb8622945eb0833696a77713ee9d20e66cd533c51d22bcddd7b7` | 主辦單位的官方 baseline 壓縮檔（PRB-FPN 偵測器；未重新訓練） |
| `baseline/weights/qwen_reason/`（`model.safetensors` 等 11 個檔） | 942.3 MiB | `model.safetensors`：`1cf45c0014fa1af4528b741e179bdf185cdedd37f2d4992f1521f48c4267862c` | 主辦單位的官方 baseline 壓縮檔（Qwen2.5-0.5B-Instruct 微調權重；未重新訓練） |
| `dino_weight/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth` | 1156.9 MiB | `8aa4cbddda325040fc78db2c272754af6ebe8ff2c55f6ec4f1964d8890f66035` | Meta DINOv3 ViT-L/16（LVD-1689M 預訓練）。依 <https://github.com/facebookresearch/dinov3> 的說明申請並下載 |
| `third_party/dinov3/`（程式） | — | git commit `6876159a11b4df116f30f667f8c9888617df0751` | `git clone https://github.com/facebookresearch/dinov3 third_party/dinov3 && git -C third_party/dinov3 checkout 6876159` |
| `resnet18-f37072fd.pth`（torch 快取） | 44.7 MiB | `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec` | torchvision 的 ImageNet 預訓練 ResNet-18（`IMAGENET1K_V1`），第一次執行時自動下載 |
| `outline_sam/outputs/localization_refine_20261201/weights/sam2.1_hiera_large.pt` | — | `2647878d5dfa5098f2f8649825738a9345572bae2d4350a2468587ece47dd318` | Meta SAM 2.1 Hiera Large，<https://github.com/facebookresearch/sam2>（程式版本 commit `2b90b9f`） |
| `outline_sam/outputs/localization_refine_20261201/weights/sam3.pt` | — | `9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e` | Meta SAM 3，<https://huggingface.co/facebook/sam3>（需申請存取；程式版本 commit `31cb7e6`） |

DINOv3 的載入方式：`torch.hub.load("third_party/dinov3", "dinov3_vitl16", source="local", weights="dino_weight/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth")`。

## 2. 本隊自行訓練的權重：`TEAM_12550_weights_ours.zip`

壓縮檔 321.5 MiB，SHA-256 `a5a03eed70b01fce30db41cde3f4344eda4bdf1039f2d4a3b6e0c4e8298f53a0`。在 repo 根目錄解壓縮。

| 路徑 | 大小 | SHA-256 | 內容 |
|---|---|---|---|
| `outputs/nb_models/resnet_R0d_all_s0.pt` | 43.0 MiB | `0745dd978d58ed65522ff2b083982236cb6c05432a4cd3629d48ba22fbc790e9` | ResNet-18 hotspot 分類器，random seed 0 |
| `outputs/nb_models/resnet_R0d_all_s1.pt` | 43.0 MiB | `6dc8cb37205ab5415b55ec8a85c43d3b0a17d59062c7a7af1f5bc314c9dd8d08` | 同上，random seed 1 |
| `outputs/nb_models/resnet_R0d_all_s2.pt` | 43.0 MiB | `5712f8745d73f6f4ba03c7e5e3d00cacbd339c7b2b1851d658b06aed66785730` | 同上，random seed 2（三個分數取平均） |
| `outputs/domain_representation/runs/E4/all_s0.pt` | 43.7 MiB | `48a15e5b00745aa625003d8085df45d5f18423ce7554bb8da14042077b0bbbad` | 鄰近 panel 比較網路，random seed 0 |
| `outputs/domain_representation/runs/E4/all_s1.pt` | 43.7 MiB | `555cc447f52490479a465e0bf600355c89319495c89a376e607ab74c1f9b8e1f` | 同上，random seed 1 |
| `outputs/domain_representation/runs/E4/all_s2.pt` | 43.7 MiB | `95f3bb3992de7a8e3dfa2aab61c57ab90f2cafce47ab98b775af5f86bf3f0de3` | 同上，random seed 2（三個分數取平均） |
| `outputs/hs_cls/hs_all.pt` | 43.0 MiB | `6ee01c99ee8c54daa111bf7b8836a9352e8a0f575dc79f8f75ae54e4ae583ccb` | 早期 hotspot ResNet-18（用於基礎檔 v11） |
| `outputs/crack_cls/resnet18_foldall.pt` | 42.7 MiB | `1f396fd240fbd067f3da2bbda10c9c8479a8ca2b855851adfe53b3178f5f080b` | crack ResNet-18（EO 裁切） |

DINOv3 的 linear classifier 與手工特徵的 logistic regression 不需要權重檔：兩者每次執行時都由訓練資料重新擬合（決定性）。

## 3. 外框流程的權重與中間結果：`TEAM_12550_outline_assets.zip`

壓縮檔 46.6 MiB，SHA-256 `16e73685d73c20413669df78cd7ed617249205c29a181d00d3f4deecb670c8c8`。在 `outline_sam/` 內解壓縮（見 `outline_sam/README_TEAM_12550.md`）。
不含 SAM 2、SAM 3 的程式與權重，請依第 1 節與 `outline_sam/README_TEAM_12550.md` 取得。

| 路徑（相對於 `outline_sam/`） | 大小 | SHA-256 | 內容 |
|---|---|---|---|
| `outputs/localization_round2_20261201/edges/foldall.pt` | 0.9 MiB | `8c4218e808e27c45651e4589c9d20edc12095e773c964f4a68ee3964c0b5b305` | 邊線 CNN（基本型） |
| `outputs/localization_round2_20261201/edges/position/foldall.pt` | 0.9 MiB | `b2e8bf48f10b042bdb55b5948e196591c659344e14ea2ff4b65b14d5dcac0688` | 邊線 CNN（加入位置特徵） |
| `outputs/localization_round2_20261201/edges/position_long/foldall.pt` | 0.9 MiB | `5d58854024d54d377ac6fac8db98b4ff0d00a91ae9ac2c0a3704bc752deebfd2` | 邊線 CNN（加入位置特徵，長時間訓練） |
| `outputs/localization_ensemble_20261202/selector.joblib` | 0.4 MiB | `f235299d4ebcb693878a1479de85056d61228c101939b81774bbebe9be641746` | 輪廓選擇器（HistGradientBoosting） |
| `reference/physical.json` | 15.7 MiB | `6ed64d645f24dbeb5b44c46101056b33249ee11470890afead488e460c85d937` | 中間結果：修正前的輪廓 |
| `reference/ensemble.json` | 12.0 MiB | `afbcc1cfcc92b9701803f10e1ca3bdbf8e6dd29d08912b111a6c359e8d23fe4a` | 中間結果：輪廓選擇後 |
| `reference/geometry.json` | 15.7 MiB | `3281285fd9a8f822099c47e4ec2222b96edf5f9a52f7c51508d51f62ca6a6c18` | 中間結果：最後一輪幾何修正後 |
| `reference/sam3_shared.zip` | 16.2 MiB | `e451fbc5ea09ee0d21d82b4086bab3c92d7f1a6af86b0badbbef7308d1a353b2` | 中間結果：保存的 SAM 3 遮罩 |
| `reference/20261203_v42_sam2-sam3_latest-localization.json` | 7.2 MiB | `b02eb8bc1ca18613ee5c5ff78c42156b790e391f6dcc048ccc35f1fabf4cfb7d` | 外框流程的最終輸出（主流程的輸入） |
| `reference/boxes_v42.csv` | 5.1 MiB | `3cff678c7ab5f1b941546363ecbd0590372fa1c2d3ad7ec5d212443d22a8b471` | 最終輸出的外接框表 |
| `training/weights/edges/foldall.pt` | 0.9 MiB | `8c4218e808e27c45651e4589c9d20edc12095e773c964f4a68ee3964c0b5b305` | 訓練補充包內的邊線 CNN（基本型）；與 `outputs/localization_round2_20261201/edges/foldall.pt` 相同（SHA-256 一致） |
| `training/weights/edges/position/foldall.pt` | 0.9 MiB | `b2e8bf48f10b042bdb55b5948e196591c659344e14ea2ff4b65b14d5dcac0688` | 訓練補充包內的邊線 CNN（加入位置特徵）；與外框流程使用的同名權重相同（SHA-256 一致） |
| `training/weights/edges/position_long/foldall.pt` | 0.9 MiB | `5d58854024d54d377ac6fac8db98b4ff0d00a91ae9ac2c0a3704bc752deebfd2` | 訓練補充包內的邊線 CNN（加入位置特徵，長時間訓練）；與外框流程使用的同名權重相同（SHA-256 一致） |
| `training/weights/selector.joblib` | 0.4 MiB | `f235299d4ebcb693878a1479de85056d61228c101939b81774bbebe9be641746` | 訓練補充包內的輪廓選擇器；與 `outputs/localization_ensemble_20261202/selector.joblib` 相同（SHA-256 一致） |
| `training/train_inputs.zip` | 11.6 MiB | `18d0cd2cef6aa3d4c0b207649598829c40fc0944eb94722435d87335eae8e0e6` | 四個外框模型的訓練輸入：2,092 張訓練影像的上游預測輪廓、候選篩選紀錄與 303 份候選特徵檔（由官方訓練資料衍生，不含官方影像與標註） |

外框流程的最終輸出請複製到主流程的 `data/external/teammate/20261203_v42_sam2-sam3_latest-localization.json`。

## 4. 前段階段的中間結果：`TEAM_12550_intermediate_cache.zip`

壓縮檔 1,240.5 MiB（不壓縮儲存），SHA-256 `5ebe8894f9a00be587854a0a6e7d917c8dadbfcf6429594019ea29a8fd5d767e`，共 73 個檔案。在 repo 根目錄解壓縮。
內容是最終階段（`run_inference.sh`）讀取的前段結果中，由階段 B–F 產生的部分：分數、特徵、對位參數與版本檔。
為了不轉發競賽影像，影像裁切與轉灰階的影像不放在包內；這些檔案由 `bash run_all.sh A`（約 27 分鐘）從官方資料重新產生。包內的檔案也都可以由階段 B–F 重新產生。

| 路徑 | 檔案數 | 大小 | 內容 |
|---|---|---|---|
| `outputs/boxrisk/per_image.csv` | 1 | 0.0 MiB | 每張測試影像的外框檢查表（含影像傾斜角） |
| `outputs/crack_bench/candidates_2frames.npz` | 1 | 0.0 MiB | 多視角一致性新增的 crack |
| `outputs/crack_bench/tracks.npz` | 1 | 0.0 MiB | 測試影像中重複拍到的 panel 與 crack 判定 |
| `outputs/domain_representation/oof_hand.npz` | 1 | 1.5 MiB | 手工特徵模型的 leave-one-group-out cross-validation 分數 |
| `outputs/domain_representation/runs/E4/all_s*_test.npz` | 3 | 0.1 MiB | 鄰近 panel 比較網路原本的測試分數（檢查用） |
| `outputs/domain_representation/test_scores.npz` | 1 | 2.0 MiB | 第一版四個分數（測試） |
| `outputs/eo_hint/align_test_gray.npy` | 1 | 0.0 MiB | 灰階測試熱影像的 EO–IR 對位參數 |
| `outputs/eo_hint/feat_test.npz` | 1 | 63.3 MiB | EO panel 的亮度量測（測試） |
| `outputs/eo_hint/feat_train.npz` | 1 | 49.0 MiB | EO panel 的亮度量測（訓練） |
| `outputs/eo_hint/glare_test.npy` | 1 | 0.1 MiB | EO panel 落在反光區域的比例（測試） |
| `outputs/eo_hint/glare_train.npy` | 1 | 0.1 MiB | EO panel 落在反光區域的比例（訓練） |
| `outputs/hs_domain/feat_gt.npz` | 1 | 15.7 MiB | 手工特徵（訓練） |
| `outputs/hs_domain/feat_test.npz` | 1 | 2.3 MiB | 手工特徵（測試） |
| `outputs/ironbow_plan17/resnet/R0d_*.npz` | 39 | 0.3 MiB | ResNet-18 在 leave-one-group-out cross-validation 下的分數（12 個群組 × 3 個 random seed）與原本的測試分數 |
| `outputs/ironbow_plan17/rows_test_fc.npy` | 1 | 0.1 MiB | 偽彩色測試 panel 的列號 |
| `outputs/p0/audit/palette_lut.npy` | 1 | 0.0 MiB | 偽彩色色盤對照表 |
| `outputs/plan16/feat/test` | 10 | 1,089.3 MiB | 測試裁切 10 個視角的 DINOv3 特徵 |
| `outputs/plan16/gt_variants.npz` | 1 | 1.7 MiB | DINOv3 linear classifier 在 leave-one-group-out cross-validation 下的分數（含 TTA） |
| `outputs/plan16/test_scores_G9_logit.npz` | 1 | 1.0 MiB | DINOv3 TTA 的測試分數 |
| `outputs/plan20_multiview/align_train.npy` | 1 | 0.1 MiB | 訓練影像的 EO–IR 對位參數 |
| `outputs/xmodal/align_modes.npy` | 1 | 0.0 MiB | 偽彩色測試熱影像的 EO–IR 對位參數 |
| `outputs/xmodal/eo_of.npy` | 1 | 0.2 MiB | 每個熱影像 panel 對應的 EO panel |
| `submissions/20261201_v45_v41-plus-resnet-3seeds-dino-tta-G9.json` | 1 | 6.7 MiB | 前段階段的結果檔 v45（檢查用） |
| `submissions/20261202_v50_v45-reflection-feature-in-J-plus-detector-gate.json` | 1 | 6.7 MiB | 前段階段的結果檔 v50（檢查用：最終階段必須先重現它） |

## 5. repo 內的小型快取檔（`cache/`）

| 路徑 | 大小 | SHA-256 | 內容 |
|---|---|---|---|
| `cache/oof_scores.npz` | 0.6 MiB | `7778af944b59e1d338eff17641062c96030331a38cf453dd891a6d3d8ef8cf62` | ResNet、DINOv3、手工特徵模型在 leave-one-group-out cross-validation 下的分數（決定門檻用）；由 `analysis/p0_validation.py` 產生 |
| `cache/oof_runs_all.npz` | 0.3 MiB | `edab1ba0c091819574cd7dc16dc16aad0fad341466bce08723aa229b2d4e882d` | 鄰近 panel 比較網路在 leave-one-group-out cross-validation 下的分數（3 個 random seed 平均）；由 `analysis/dr_collect.py all` 產生 |
| `cache/ironbow_ramp.npy` | 9,512 bytes | `ff307ac78e6aa04c8e7a3e3d8b7b448b482e81c4d4ba9223cb58c5696f87c37f` | Ironbow 色盤的 391 個顏色值，由 FLIR 公開的色盤範例影像量得（來源見 README 第 9 節；影像本身不轉發）；只有未採用的色盤實驗讀取，`run_all.sh` 的階段 C、E 會用到 |
