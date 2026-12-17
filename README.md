# AI CUP 2026 太陽能板瑕疵檢測與根因分析｜TEAM_12550 程式碼

本 repo 是 TEAM_12550 最終提交檔的完整程式：由官方訓練、測試資料出發，產生
`submissions/20261203_v57_v56-plus-veto-gray-thermal-box-in-eo-glare-region.json`
（Public 0.8635989、Private 0.8729395）。

- 程式碼連結：<https://github.com/Sebastian-0912/AICUP2026_solar_TEAM_12550>
- 權重與中間結果下載連結：<https://github.com/Sebastian-0912/AICUP2026_solar_TEAM_12550/releases/tag/v1.0>（檔案清單與 SHA-256 見 [WEIGHTS.md](WEIGHTS.md)）

名詞：類別沿用資料集的名稱 panel（solar_panel 類別）、hotspot、crack；群組指訓練資料的 G01–G12（`data/supplement/train_groups.csv`）；
驗證方式是 leave-one-group-out cross-validation。

## 1. 系統概要

| 步驟 | 做法 | 程式 |
|---|---|---|
| 前處理 | 偽彩色熱影像轉灰階；EO 與 IR 逐張估計縮放與平移做對位 | `baseline/tools/ir_gray.py`、`analysis/xm_align*.py` |
| panel 定位 | 官方 PRB-FPN 偵測器（官方權重，未重新訓練）→ 多邊形精修 → 重疊框清理 → 逐張影像選擇是否改用 SAM 2 + SAM 3 外框 | `baseline/`、`analysis/poly_refine.py`、`analysis/box_cleanup.py`、`outline_sam/`、`analysis/tm_outlines.py` |
| hotspot 判定 | 每個熱影像 panel 四個分數取平均：ResNet-18（3 個 random seed）、DINOv3 ViT-L/16 + linear classifier（10 個視角的 TTA）、手工特徵 + logistic regression、鄰近 panel 比較網路（3 個 random seed）；再套用反光過濾規則與反光排除規則 | `analysis/nb_feats.py`、`analysis/nb_build.py` 及其引用的模組 |
| crack 判定 | EO 裁切的 ResNet-18 分類器 → 多視角一致性 → 解析度條件 | `analysis/crack_cls.py`、`analysis/ck_*.py`、`analysis/cand_crack.py` |
| 根因文字 | 官方 Qwen2.5-0.5B-Instruct 微調權重（未重新訓練）；新增的 hotspot 依熱影像量測結果選擇根因句 | `baseline/reason/`、`analysis/sub_build.py` |

資料夾：

```
README.md  WEIGHTS.md  environment.yml
run_inference.sh     最終階段的推論（產生最終提交檔）
run_all.sh           完整流程（階段 A–H；階段 T 為重新訓練）
baseline/            官方 baseline 程式（PRB-FPN 偵測器、Qwen 推論）
analysis/            本隊的程式（只收錄產生最終提交檔的流程會用到的檔案）
                     另含產生報告圖表的程式：report_ablation.py（消融實驗表）、report_diagrams.py（架構圖與訓練流程圖）、report_figs.py（其餘的圖，案例的選擇寫在 report_figs_cases.json；需要完整流程的輸出）。圖檔寫到 final_report/report/figs/
outline_sam/         panel 外框流程（SAM 2 + SAM 3；獨立環境，說明見該資料夾；訓練程式在 outline_sam/training/）
cache/               兩個留一群組交叉驗證的分數檔（決定灰階影像的門檻）；Ironbow 色盤的顏色值（未採用的色盤實驗使用）
tools/               計時與 GPU 記憶體量測工具
docs/                流程步驟表（各階段的輸入輸出、時間、驗證狀態）
```

## 2. 環境

主流程：Ubuntu 22.04、Python 3.12.12、PyTorch 2.9.1+cu128、torchvision 0.24.1，單張 GPU。

```bash
conda env create -f environment.yml
conda activate aicup_solar_team12550
```

外框流程使用另一套環境（Python 3.10、PyTorch 2.14.1+cu130），見 [outline_sam/README.md](outline_sam/README.md)。

## 3. 資料與權重的放置位置

所有路徑都相對於本資料夾。

```
data/
├── train/{EO,IR}/{image,label}/         官方訓練資料
├── test/{EO,IR}/image/                  官方測試資料（各 696 張）
├── evaluation_kit/                      官方評分工具（make_submission.py、test_images.csv、sample_submission.json）
├── supplement/train_groups.csv          官方補充資料（群組 G01–G12）
└── external/teammate/20261203_v42_sam2-sam3_latest-localization.json   外框流程的輸出（見 outline_sam/）
baseline/prb/runs/train/pv/weights/best.pt   官方 PRB-FPN 權重（官方 baseline 壓縮檔）
baseline/weights/qwen_reason/                官方 Qwen2.5-0.5B 微調權重（官方 baseline 壓縮檔）
third_party/dinov3/                          DINOv3 程式（git clone，見 WEIGHTS.md）
dino_weight/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth   DINOv3 ViT-L/16 權重
outputs/                                     本隊權重（解壓縮權重包）與各步驟的輸出
```

本隊權重包在本資料夾解壓縮即可：

```bash
unzip TEAM_12550_weights_ours.zip
```

ImageNet 預訓練的 ResNet-18（`resnet18-f37072fd.pth`）由 torchvision 在第一次執行時自動下載。

DINOv3 與 SAM 系列、主辦單位的權重都不在本 repo 或下載包內，請依 [WEIGHTS.md](WEIGHTS.md) 第 1 節的來源取得（DINOv3 與 SAM 3 需要先在網頁上申請）。兩種執行方式都需要 DINOv3；SAM 2.1、SAM 3 只在重新執行外框流程時需要。

## 4. 重現最終提交檔

### 方式一：使用中間結果包（約 45 分鐘）

最終階段會在最終外框上重新裁切所有熱影像 panel、重新計算四個分數（實際執行 ResNet、DINOv3、鄰近 panel 比較網路的推論），再做判定與後處理。
它需要前段階段的結果：請先解壓縮中間結果包（階段 B–F 的結果），再執行階段 A，由官方影像重新產生影像裁切與基礎檔（競賽影像不放在下載包內）。

```bash
unzip TEAM_12550_weights_ours.zip
unzip TEAM_12550_intermediate_cache.zip      # 階段 B–F 的結果（清單見 WEIGHTS.md 第 4 節）
unzip TEAM_12550_outline_assets.zip -d outline_sam        # 外框流程的自訓權重與最終外框檔
mkdir -p data/external/teammate
cp outline_sam/reference/20261203_v42_sam2-sam3_latest-localization.json data/external/teammate/
bash run_all.sh A                            # 約 27 分鐘
bash run_inference.sh                        # 約 18 分鐘
```

結果：`submissions/20261203_v57_v56-plus-veto-gray-thermal-box-in-eo-glare-region.json`，
SHA-256 `e99f30f61fd3792178028b198fff684ee9e7dbd04bd9914d08f4135ca6a0450c`，並通過官方格式檢查
（`python data/evaluation_kit/make_submission.py --check <檔案>`）。

### 方式二：完整流程

```bash
bash run_all.sh                 # 階段 A–H，使用權重包內的權重
bash run_all.sh T               # （可略過）重新訓練本隊的模型
```

各階段的內容、時間與驗證狀態見 [docs/pipeline_steps.md](docs/pipeline_steps.md)。完整流程保留了開發過程的執行順序，
其中少數步驟產生的檔案沒有用在最終提交檔，但後面的步驟會讀取，因此一併保留。

### 外框流程

panel 外框由 `outline_sam/` 產生（PRB-FPN 候選框 → SAM 2.1 補齊缺角 → 邊線 CNN 修正邊線 → SAM 2 / SAM 3 候選輪廓 →
gradient boosting 選擇輪廓 → 相鄰 panel 共用邊的修正）。操作方式見 [outline_sam/README.md](outline_sam/README.md) 與
[outline_sam/README_TEAM_12550.md](outline_sam/README_TEAM_12550.md)。

## 5. 驗證結果

2026-12-16 在原開發機器上，用本 repo 的程式做了下列檢查。執行時把系統的其餘部分掛載為唯讀，確認程式只寫入自己的資料夾。

| 檢查項目 | 做法 | 結果 |
|---|---|---|
| 最終階段（方式一） | 全新的資料夾：本 repo ＋ 權重包 ＋ 中間結果包 ＋ 官方資料與官方權重，執行 `bash run_inference.sh` | 輸出與原提交檔檔案完全相同（SHA-256 `e99f30f61fd3792178028b198fff684ee9e7dbd04bd9914d08f4135ca6a0450c`）；官方格式檢查通過；流程內建的檢查（以原本的外框重算後必須重現 v50）也通過 |
| 階段 A、B | 輸出資料夾清空，只放入權重與兩個快取檔，執行 `bash run_all.sh A B` | 全部步驟完成，沒有錯誤；產生的 9 個檔案（v01、v09、v10、v11、v13a、v13b、v14、v15、v16）都與原檔檔案完全相同（SHA-256 一致）。官方 baseline 的步驟在這次執行中實際重跑：熱影像轉灰階、PRB-FPN 對 EO 696 張與灰階熱影像 696 張的偵測、Qwen2.5-0.5B 對 664 個瑕疵物件產生根因文字；Qwen 使用官方提供的微調權重，沒有重新微調 |
| 階段 C–F 與最終階段（2026-12-17） | 接續階段 A、B 的輸出，執行階段 C、D、E、F、H；使用權重包的權重與最終外框檔。階段 D 中途發現缺少一個步驟，補入 `run_all.sh` 後由該步驟接續 | 各階段寫出的版本檔（v28–v50 中由本流程產生者）與最終提交檔都與原檔完全相同 |
| 方式一，全新的 conda 環境（2026-12-17） | 以 `environment.yml` 建立新環境，在新資料夾解壓縮三個下載包，依第 4 節方式一執行 `run_all.sh A` 與 `run_inference.sh`（合計約 45 分鐘） | 輸出與原提交檔檔案完全相同（SHA-256 一致），官方格式檢查通過。第一次執行時發現缺少 `torchmetrics`、`termcolor` 兩個套件，已補入 `environment.yml` 後重跑通過 |
| 階段 G（外框流程） | 負責隊員的驗證紀錄（`outline_sam/VERIFICATION.md`） | 以保存的中間結果重跑最後一個階段，結果與原檔完全相同；由原始影像開始的完整推論沒有驗證 |

另外，階段 A 到早期版本 v19 的完整流程曾在 2026-11-29 以空白的輸出資料夾重跑過一次，當時所有檔案都與原檔完全相同。

## 6. 硬體與執行時間

硬體：2 × Intel Xeon Silver 4416+（40 執行緒）、62 GB 記憶體、NVIDIA RTX 5000 Ada Generation × 1、Ubuntu 22.04.5。

### 最終階段（`run_inference.sh`）：本次實測

測試集 1,392 張影像（EO 696、IR 696）。全部步驟合計 **1,079 秒（約 18.0 分鐘），平均每張影像 0.78 秒**。
GPU 記憶體峰值：單一行程的 `torch.cuda.max_memory_allocated` 最大 **4,405 MiB**、`max_memory_reserved` 最大 **4,934 MiB**（DINOv3 ViT-L/16 的步驟）；
以 `torch.cuda.mem_get_info` 每 0.5 秒取樣的整張 GPU 使用量最大 5,673 MiB（含執行前已被其他行程占用的 332 MiB）。這台機器的 `nvidia-smi` 無法使用，因此以 PyTorch 的數值為準。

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

說明：「檢查用流程」的三個步驟（合計約 265 秒）是為了確認前段結果一致而做的重算，不影響預測內容。
DINOv3 的步驟只重算外框有改變的 15,291 個 panel，其餘 13,069 個 panel 沿用階段 C 已算好的特徵。

### 其他階段

- 階段 A、B：本次實測（輸出資料夾清空後執行 `bash run_all.sh A B`）。階段 A **1,643 秒（約 27.4 分鐘）**、階段 B **92 秒**，合計 1,735 秒（約 28.9 分鐘）。
  GPU 記憶體峰值：階段 A 單一行程 `max_memory_allocated` 4,381 MiB、`max_memory_reserved` 4,908 MiB（DINOv3 特徵的步驟），整張 GPU 使用量最大 5,621 MiB（含執行前已占用的 332 MiB）；
  階段 B 單一行程 881 / 952 MiB，整張 GPU 使用量最大 1,665 MiB。其中官方 baseline 的步驟（熱影像轉灰階、PRB-FPN 偵測 1,392 張影像、Qwen2.5-0.5B 產生根因文字）共 91.7 秒，
  偵測與文字模型在子行程執行，只有整張 GPU 的使用量（最大 2,191 MiB）。各步驟的數值見 [docs/pipeline_steps.md](docs/pipeline_steps.md)。

- 階段 C–F：本次實測。階段 C 4,816 秒、階段 D 約 4.4 小時、階段 E 7,722 秒、階段 F 1,328 秒；階段 D、E 的時間大部分是 cross-validation 的模型訓練。
  單一行程的 GPU 記憶體峰值 4,477 / 6,144 MiB（階段 C），整張 GPU 使用量最大 9,731 MiB（階段 E 同時訓練 4 個模型）。細節見 [docs/pipeline_steps.md](docs/pipeline_steps.md)。
- 階段 G（外框流程）：負責隊員在 RTX 4090 上的分段紀錄見 `outline_sam/training/REPORT.md` 第四節；沒有由零開始的完整總時間，GPU 記憶體峰值沒有記錄。
- 階段 A–F 與最終階段（機器 A）各階段時間合計約 9.1 小時；不含階段 G，因此沒有包含外框流程的完整總時間。

## 7. 訓練

所有自行訓練的模型都只使用官方訓練資料，以 leave-one-group-out cross-validation 評估，最終權重取最後一輪，用全部 12 個群組訓練。

| 模型 | 程式與指令 | 權重 |
|---|---|---|
| ResNet-18 hotspot 分類器（3 個 random seed） | `python analysis/p17_resnet.py --variant R0d --fold all --seed {0,1,2}`；最終階段的 `nb_feats.py --stage resnet` 在權重不存在時會以相同設定訓練 | `outputs/nb_models/resnet_R0d_all_s{0,1,2}.pt` |
| DINOv3 ViT-L/16 + linear classifier | backbone 凍結，linear classifier 每次執行時由訓練特徵重新擬合（`analysis/tta_eval.py::fit_params`） | 不需權重檔 |
| 手工特徵 + logistic regression | 每次執行時由訓練量測值重新擬合（`analysis/hs_domain.py`、`analysis/nb_build.py`） | 不需權重檔 |
| 鄰近 panel 比較網路（3 個 random seed） | `python analysis/dr_train.py --exp E4 --fold all --seed {0,1,2} --test` | `outputs/domain_representation/runs/E4/all_s{0,1,2}.pt` |
| crack ResNet-18 | `python analysis/crack_cls.py --fold all` | `outputs/crack_cls/resnet18_foldall.pt` |
| 早期 hotspot ResNet-18（基礎檔 v11 使用） | `python analysis/hs_cls.py --fold all` | `outputs/hs_cls/hs_all.pt` |
| 外框流程的 3 個邊線 CNN 與輪廓選擇器 | 在 `outline_sam/training/` 執行 `python train.py --data ../data --model all --work runs/full`；單一模型：`--model selector`、`--model plain`、`--model position`、`--model position_long`（`--model prepare` 只重建訓練樣本）。說明見 [outline_sam/training/README.md](outline_sam/training/README.md) | 外框資產包（`outline_sam/outputs/…` 與 `outline_sam/training/weights/`） |

官方 PRB-FPN 偵測器與 Qwen2.5-0.5B 都直接使用官方 baseline 提供的權重，沒有重新訓練。

## 8. 可重現性與隨機差異

- **推論**：在相同的機器、驅動程式與套件版本下，最終階段的輸出與原提交檔檔案完全相同（SHA-256 一致）。換用不同的 GPU 或 PyTorch 版本時，
  偵測器與網路輸出可能有極小的數值差異，個別 panel 的判定可能不同，不保證檔案完全相同。
- **ResNet-18 hotspot 分類器**：訓練已設為決定性（固定 random seed、`torch.use_deterministic_algorithms`）。重新訓練後，測試 panel 的分數與原本的分數最大相差不超過 0.0005。
- **鄰近 panel 比較網路、crack ResNet-18、早期 hotspot ResNet-18**：訓練不是決定性的，重新訓練無法得到完全相同的權重；重現最終提交檔請使用權重包內的權重。
- **兩個 leave-one-group-out cross-validation 的分數檔**（`cache/oof_scores.npz`、`cache/oof_runs_all.npz`）：由非決定性的訓練產生，用來決定灰階影像的兩個門檻，
  以快取檔提供。重新產生的指令在 `run_all.sh` 的階段 T。
- **外框流程的四個模型**（依負責隊員 2026-12-16 的核對）：輪廓選擇器重新訓練後的檔案與原檔完全相同（SHA-256 一致）；3 個邊線 CNN 的訓練設定了 random seed，
  但沒有強制所有 CUDA 運算為決定性，這次也沒有重跑完整的 GPU 訓練。
- **外框流程的推論**：以保存的中間結果重跑最後一個階段，得到 64,737 個輪廓，與原本的 `geometry.json` 檔案完全相同（SHA-256 一致）；
  由原始影像開始、經過全部 GPU 階段的完整推論沒有驗證。
- **測試影像的使用**：提交檔由程式對全部測試影像自動產生，沒有逐張手動修改，也沒有用測試影像訓練任何模型。開發過程中曾以視覺化工具檢視系統在測試影像上的輸出，部分觀察促成了對全部影像一致套用的後處理規則（詳見報告「肆」之六）。

## 9. 外部資源

| 名稱 | 用途 | 來源 |
|---|---|---|
| PRB-FPN（YOLOv7 架構）偵測器與權重 | panel 定位 | 主辦單位提供的官方 baseline |
| Qwen2.5-0.5B-Instruct 微調權重 | 根因文字 | 主辦單位提供的官方 baseline |
| DINOv3 ViT-L/16 | hotspot 與 crack 的特徵 | Meta，<https://github.com/facebookresearch/dinov3> |
| ResNet-18（ImageNet 預訓練） | 分類器的起始權重 | torchvision |
| SAM 2.1 Hiera Large、SAM 3 | panel 外框 | Meta，見 `outline_sam/README.md` |
| FLIR 的 Ironbow 色盤範例影像（`e95_ironbow.jpg`） | 只用於未採用的色盤實驗；repo 只附由影像量得的 391 個顏色值（`cache/ironbow_ramp.npy`），不附影像；不影響最終系統的模型 | FLIR，<https://www.flir.com/globalassets/industrial/discover/industrial/e95_ironbow.jpg> |
