# 流程步驟表

`run_all.sh` 依原始執行順序列出全部指令；本表說明每個階段做什麼、主要輸入輸出、花多少時間，以及這次整理時實際驗證到哪裡。
名詞：類別沿用資料集的名稱 panel（solar_panel 類別）、hotspot、crack；群組指訓練資料的 G01–G12；cross-validation 一律是 leave-one-group-out cross-validation。

## 階段總覽

| 階段 | 內容 | 主要輸出 | 時間 | 時間來源 | 驗證狀態 |
|---|---|---|---|---|---|
| T（可略過） | 重新訓練本隊模型：crack ResNet-18、早期 hotspot ResNet-18、cross-validation 分數、鄰近 panel 比較網路 | `outputs/crack_cls/resnet18_foldall.pt`、`outputs/hs_cls/hs_all.pt`、`outputs/domain_representation/runs/E4/all_s{0,1,2}.pt`、兩個 cross-validation 分數檔 | 每個模型約 2 分鐘；cross-validation 12 + 36 次訓練 | 原始執行的 log | 權重以權重包提供；重新訓練不會得到完全相同的權重（見 README 第 8 節） |
| A | 官方 baseline（PRB-FPN 偵測 + Qwen2.5-0.5B 根因文字）→ 熱影像對比過濾 → crack 分類 → 早期 hotspot 分數 → 多邊形外框 → 基礎檔 v11 | `baseline/outputs/`、`outputs/crops/`、`outputs/dino/`、`submissions/…_v11_….json` | 1,643 秒（約 27.4 分鐘） | 本次實測 | 已驗證：輸出資料夾清空後重跑，v01、v09、v10、v11 與原檔檔案完全相同（SHA-256 一致）；2026-11-29 也曾完整重跑一次，結果相同 |
| B | 四個 hotspot 分數的第一版與門檻（v13a → v16） | `outputs/domain_representation/test_scores.npz`、`submissions/…_v16_….json` | 92 秒 | 本次實測 | 已驗證：接續階段 A 重跑，v13a、v13b、v14、v15、v16 與原檔檔案完全相同（SHA-256 一致）；兩個 cross-validation 分數檔使用 `cache/` 內的檔案，沒有重新訓練 |
| C | 各組 panel 的列表（`emb_store.py`）；DINOv3 test-time augmentation（TTA）：訓練裁切 18 個視角、測試裁切 10 個視角 | `outputs/plan16/feat/`、`gt_variants.npz`、`test_scores_G9_logit.npz` | 4,816 秒（約 80 分鐘）：訓練裁切 18 個視角 2,175 秒、測試裁切 10 個視角 1,244 秒、色盤實驗約 21 分鐘 | 本次實測 | 已驗證：接續階段 A、B 重跑，v28–v32、`gt_variants.npz`、`test_scores_G9_logit.npz` 與原檔完全相同 |
| D | crack：影像配準（ORB + RANSAC）、多視角一致性、解析度條件（v38、v41） | `outputs/crack_bench/tracks.npz`、`candidates_2frames.npz` | 約 4.4 小時：ResNet 訓練與評估約 33 + 78 分鐘、DINOv3 特徵約 55 分鐘、屋頂比對約 73 分鐘（CPU）、多視角約 10 分鐘、規則檢查約 11 分鐘 | 本次實測 | 已驗證：接續階段 C 重跑，這個階段寫出的各版本結果檔（含 v38、v41）與原檔完全相同。執行中發現缺少一個步驟（`dino_cls.py --mod EO --predict`），已補入 `run_all.sh`，並由該步驟接續執行 |
| E | ResNet（3 個 random seed，決定性訓練；留一群組 12 × 3 次 + 全部群組 3 次）與 v45 | `outputs/ironbow_plan17/resnet/R0d_*`、`submissions/…_v45_….json` | 7,722 秒（約 2.1 小時）：特徵 463 秒、評估 122 秒，其餘為 234 次訓練（同時 4 個） | 本次實測 | 已驗證：接續階段 D 重跑，234 個分數檔與 v44、v45、v46 都與原檔完全相同 |
| F | EO–IR 對位、多視角連結、反光區域、含反光特徵的手工特徵模型（v50）、外框檢查表 | `outputs/xmodal/`、`outputs/plan20_multiview/`、`outputs/eo_hint/`、`submissions/…_v50_….json`、`outputs/boxrisk/per_image.csv` | 1,328 秒（約 22 分鐘）：多視角連結約 17 分鐘、其餘約 5 分鐘 | 本次實測 | 已驗證：接續階段 E 重跑，v47–v50 與原檔完全相同 |
| G | SAM 外框（`outline_sam/`，另一套環境） | `data/external/teammate/20261203_v42_sam2-sam3_latest-localization.json` | 各階段分別記錄（RTX 4090）：PRB-FPN 偵測 EO 25.3 秒、IR 19.6 秒；初期輪廓精修 649.7 秒；候選輪廓特徵約 396 秒（420 張，三路並行）；套用選擇器約 9 秒；實體 panel 處理約 402 秒；最後的共用邊與歸屬檢查約 110 秒。各階段含並行與快取，不能相加；沒有量到由零開始的完整總時間，GPU 記憶體峰值也沒有記錄 | 負責隊員的執行紀錄（`outline_sam/training/REPORT.md` 第四節、`evidence/runtime.json`） | 以保存的中間結果重跑最後一個階段，64,737 個輪廓與原本的 `geometry.json` 檔案完全相同（見 `outline_sam/VERIFICATION.md`）；由原始影像開始、經過全部 GPU 階段的完整推論沒有驗證 |
| H | 最終階段（`run_inference.sh`）：外框選擇 → 在最終外框上重算四個分數 → 判定與後處理 → 最終提交檔 | `submissions/20261203_v57_….json` | 1,079 秒（約 18.0 分鐘） | 本次實測 | 已驗證：全新的資料夾（repo ＋ 權重包 ＋ 中間結果包）執行後，輸出與原提交檔檔案完全相同（SHA-256 一致），官方格式檢查通過。接續階段 A–F 重跑後再執行一次（1,244 秒），輸出同樣完全相同 |

## 最終階段（階段 H）各步驟的實測結果

量測方式：`tools/measure.py`（每個步驟的時間，以及該步驟自己的 PyTorch 行程的 GPU 記憶體峰值 `torch.cuda.max_memory_allocated` / `max_memory_reserved`）。
硬體：2 × Intel Xeon Silver 4416+、62 GB 記憶體、NVIDIA RTX 5000 Ada Generation × 1。測試集 1,392 張影像（EO 696、IR 696）。

| 步驟 | 時間（秒） | 該步驟行程的 GPU 記憶體峰值：配置 / 保留（MiB） | 整張 GPU 的使用量峰值（MiB） |
|---|---|---|---|
| 外框選擇（`tm_outlines.py`） | 12.3 | 未使用 GPU | 332 |
| 檢查用流程：panel 列表（`nb_boxes.py --mode old`） | 3.7 | 未使用 GPU | 332 |
| 檢查用流程：裁切、手工特徵、EO 對應、鄰近 panel 比較網路、DINOv3（抽樣 100 張影像重算） | 258.8 | 4,405 / 4,934 | 5,673 |
| 最終外框：panel 列表（`nb_boxes.py --mode new`） | 8.1 | 未使用 GPU | 332 |
| 最終外框：裁切、手工特徵、EO 對應、鄰近 panel 比較網路 | 52.9 | 905 / 1,208 | 1,945 |
| ResNet-18（3 個 random seed）在兩組 panel 上的推論 | 27.5 | 804 / 1,076 | 1,813 |
| 最終外框：DINOv3 ViT-L/16，10 個視角（15,291 個外框改變的 panel） | 664.3 | 4,405 / 4,906 | 5,643 |
| 檢查用流程：EO 亮度特徵 | 2.7 | 未使用 GPU | 332 |
| 最終外框：EO 亮度特徵 | 2.7 | 未使用 GPU | 332 |
| 最終外框：熱影像外框對應到 EO 反光區域的比例 | 3.8 | 未使用 GPU | 332 |
| 判定、後處理、寫出提交檔（`nb_build.py --bright --veto`） | 42.4 | 483 / 484 | 1,245 |
| **合計** | **1,079.2** | 最大 4,934（保留） | 最大 5,673 |

合計 1,079 秒（約 18.0 分鐘），平均每張影像 0.78 秒。整張 GPU 的使用量以 `tools/gpu_poll.py` 每 0.5 秒取樣（`torch.cuda.mem_get_info`），含執行前已被其他行程占用的 332 MiB。

## 前段階段（A、B）的實測結果

量測方式與硬體同上。執行方式：輸出資料夾清空，只放入權重與 `cache/` 的兩個分數檔，執行 `bash run_all.sh A B`；執行時系統的其餘部分掛載為唯讀。

| 步驟 | 時間（秒） | 該步驟行程的 GPU 記憶體峰值：配置 / 保留（MiB） | 整張 GPU 的使用量峰值（MiB） |
|---|---|---|---|
| 官方 baseline（`pipeline.py all`）：熱影像轉灰階 → PRB-FPN 偵測 EO 696 張與灰階熱影像 696 張 → Qwen2.5-0.5B 產生根因文字（v01）；偵測與文字模型在子行程執行 | 91.7 | 子行程，未記錄 | 2,191 |
| 熱影像對比過濾（`v3_contrast_filter.py`） | 1.6 | 未使用 GPU | 332 |
| crack 裁切（`crack_crops.py`） | 82.9 | 未使用 GPU | 332 |
| crack ResNet-18 推論（`predict_weights.py --only crack`） | 8.6 | 577 / 780 | 1,493 |
| crack 重新標記（`v4_crack_relabel.py`） | 0.7 | 未使用 GPU | 332 |
| Qwen2.5-0.5B 根因文字（v4） | 14.8 | 1,346 / 1,466 | 2,177 |
| PRB-FPN 偵測訓練影像（`detect_train.sh`，子行程；時間由前後步驟的時間差得到） | 52.9 | 子行程，未記錄 | 2,177 |
| hotspot 裁切（`hs_crops.py`） | 115.9 | 未使用 GPU | 332 |
| 早期 hotspot ResNet-18 推論（`predict_weights.py --only hs`） | 5.5 | 778 / 1,076 | 1,789 |
| DINOv3 ViT-L/16 特徵：熱影像 4 組、EO 2 組（`dino_feats.py`） | 975.9 | 4,381 / 4,908 | 5,621 |
| DINOv3 特徵上的分類器（`dino_cls.py`） | 80.7 | 837 / 2,408 | 3,121 |
| 分數合併與重新標記（`v6_ensemble_relabel.py`） | 0.8 | 未使用 GPU | 332 |
| Qwen2.5-0.5B 根因文字（v6） | 11.1 | 1,346 / 1,500 | 2,211 |
| 手工特徵 hotspot 分數（`v7_domain_relabel.py`） | 22.6 | 未使用 GPU | 332 |
| Qwen2.5-0.5B 根因文字（v7） | 12.5 | 1,346 / 1,504 | 2,215 |
| 多邊形外框（`v8_polygons.py`，v6） | 50.5 | 未使用 GPU | 332 |
| 多邊形外框（`v8_polygons.py`，v7 → v09） | 54.0 | 未使用 GPU | 332 |
| 外框修正與根因文字修正（`v10_build.py` → v10、v11） | 55.0 | 未使用 GPU | 332 |
| **階段 A 小計** | **1,637.7** | 最大 4,381 / 4,908 | 最大 5,621 |
| 手工特徵模型（`dr_cpu.py hand`） | 14.3 | 未使用 GPU | 332 |
| 測試集分數合併（`dr_test_fusion.py`） | 2.8 | 未使用 GPU | 332 |
| 熱影像色表檢查（`p0_audit_removed.py`） | 31.3 | 未使用 GPU | 332 |
| 鄰近 panel 比較網路推論（`predict_weights.py --only e4`） | 13.9 | 881 / 952 | 1,665 |
| 門檻與輸出（`dr_candidate.py` → v13a、v13b） | 11.3 | 未使用 GPU | 332 |
| 門檻與輸出（→ v14） | 5.8 | 未使用 GPU | 332 |
| 門檻與輸出（→ v15、v16） | 10.2 | 未使用 GPU | 332 |
| **階段 B 小計** | **89.6** | 最大 881 / 952 | 最大 1,665 |

階段 A 由開始到結束 1,643 秒（各步驟合計 1,637.7 秒），階段 B 由開始到結束 92 秒，兩個階段合計 1,735 秒（約 28.9 分鐘）。
官方 baseline 的步驟內容：熱影像轉灰階（偽彩色 200 張轉換，其餘原樣複製）→ PRB-FPN 偵測 EO 696 張與灰階熱影像 696 張 → 整理偵測結果 → 建立根因文字的候選句 → 略過 Qwen 微調（使用官方提供的微調權重）→ 在驗證資料 133 筆上評估 → 對測試集 664 個瑕疵物件產生根因文字。
偵測與文字模型由 `pipeline.py` 以子行程執行，`tools/measure.py` 量不到子行程的 GPU 記憶體，因此該列只有整張 GPU 的使用量。

## 各階段之間傳遞的檔案

最終階段實際讀取的前段結果如下（以系統呼叫追蹤工具記錄所有被開啟的檔案得到；不含原始影像與公開權重）。其中 `baseline/outputs/`、`outputs/crops/`、`outputs/dino/`、`outputs/v7/` 與 v10、v11 由階段 A 重新產生（內含或直接取自競賽影像，不放在下載包）；其餘檔案收錄在中間結果包。

| 路徑 | 檔案數 | 大小 | 內容 |
|---|---|---|---|
| `baseline/outputs/test_IR_gray` | 696 | 40.6 MiB | 偽彩色熱影像轉灰階後的測試熱影像（官方 baseline 的 `ir-norm` 步驟） |
| `outputs/boxrisk/per_image.csv` | 1 | 0.0 MiB | 每張測試影像的外框檢查表（含影像傾斜角） |
| `outputs/crack_bench/candidates_2frames.npz` | 1 | 0.0 MiB | 多視角一致性新增的 crack |
| `outputs/crack_bench/tracks.npz` | 1 | 0.0 MiB | 測試影像中重複拍到的 panel 與 crack 判定 |
| `outputs/crops/EO/index.csv` | 1 | 8.4 MiB | EO panel 裁切的索引 |
| `outputs/crops/IR/det.npz` | 1 | 487.2 MiB | 訓練熱影像上偵測框的 panel 裁切 |
| `outputs/crops/IR/gt.npz` | 1 | 484.1 MiB | 訓練熱影像標註框的 panel 裁切（26,698 個） |
| `outputs/crops/IR/test.npz` | 1 | 504.9 MiB | 測試熱影像偵測框的 panel 裁切 |
| `outputs/dino/IR_gt.npz` | 1 | 119.1 MiB | 訓練裁切的 DINOv3 特徵 |
| `outputs/dino/IR_gt_iron.npz` | 1 | 119.1 MiB | 訓練裁切經亮度重映射後的 DINOv3 特徵 |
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
| `outputs/v7/domain_scores.json` | 1 | 4.2 MiB | 早期手工特徵模型的測試分數 |
| `outputs/xmodal/align_modes.npy` | 1 | 0.0 MiB | 偽彩色測試熱影像的 EO–IR 對位參數 |
| `outputs/xmodal/eo_of.npy` | 1 | 0.2 MiB | 每個熱影像 panel 對應的 EO panel |
| `submissions/20261127_v10_v06-polygons-corrected.json` | 1 | 6.7 MiB | 前段階段的結果檔 v10（多邊形外框） |
| `submissions/20261127_v11_v10-plus-domain-hotspots-reasons-fixed.json` | 1 | 6.7 MiB | 基礎檔 v11：panel、標籤與根因文字（階段 A 的輸出） |
| `submissions/20261201_v45_v41-plus-resnet-3seeds-dino-tta-G9.json` | 1 | 6.7 MiB | 前段階段的結果檔 v45（檢查用） |
| `submissions/20261202_v50_v45-reflection-feature-in-J-plus-detector-gate.json` | 1 | 6.7 MiB | 前段階段的結果檔 v50（檢查用：最終階段必須先重現它） |

## 檢查機制

- 最終階段先用原本的外框重算一次全部特徵與分數（`outputs/nb_check`），並要求由它組出的檔案與 v50 檔案完全相同（SHA-256 一致），通過後才寫出最終檔。任何一個前段結果不一致，最終檔就不會產生。
- 每個會寫入 `submissions/` 的步驟都不覆寫已存在的檔案；要重新產生請先移走舊檔。
- 部分步驟的輸出檔名含執行日期（例如 v50）；後續步驟以版本代號（`*_v50_*`）尋找檔案，不受日期影響。
