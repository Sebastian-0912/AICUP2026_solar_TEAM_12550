# v42 外框模型訓練補充包

[最終報告六項條列](REPORT.md) · [三個邊線 CNN](analysis/localization_edges.py) · [輪廓選擇器](analysis/localization_ensemble_select.py) · [原權重](weights/) · [重跑核對](evidence/verification.json)

本包可從**官方訓練資料及隨附的訓練集候選**重建監督目標、訓練四個模型。原 v42 推論套件可繼續使用。此包只處理 v42 外框，未涵蓋分類、異常原因文字或 v57。

## 1. 準備資料和環境

Linux、Python 3.10。以下指令在 `v42_training/` 執行。原機使用 Python 3.10.22、PyTorch 2.14.1+cu130、torchvision 0.29.1+cu130。CNN 原始訓練程式需要支援 BF16 的 CUDA GPU。選擇器和 CNN 樣本準備可用 CPU。

```bash
python3 verify.py
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

請使用主辦單位提供的 `train` 和補發的 `supplement/train_groups.csv`。預設讀取 `../data`，可用 `--data` 指定其他位置。程式只讀取下列官方檔案，不需要測試集。

```text
data/
├── train/
│   ├── EO/
│   │   ├── image/train_0001.jpg ...
│   │   └── label/train_0001.json ...
│   └── IR/
│       ├── image/train_0001.jpg ...
│       └── label/train_0001.json ...
└── supplement/train_groups.csv
```

`train_inputs.zip` 可直接保留壓縮狀態，內有 2,092 張訓練圖的上游預測輪廓、候選篩選紀錄與 303 份候選特徵檔。未附官方影像、原始標註或測試集候選。入口在本地讀取官方標註，重新配對並計算位移或 IoU 增益。四個模型重訓不需下載 SAM 權重。要另行重做上游推論，請參照原 `v42_bbox/README.md` 的公開權重申請與環境說明。隨附的研究程式可供查閱上游候選生成邏輯，`train.py` 使用已保存的候選。

## 2. 重訓

一次訓練四個模型，三個 CNN 共用一份資料快取。建議預留至少 2 GB 工作空間。每次選新的 `--work` 目錄，避免覆蓋既有結果。程式會將分組表、必要的候選及程式複製到該目錄，並建立指向原始 `train` 目錄的連結。

```bash
python train.py --data ../data --model all --work runs/full
```

也可單獨執行以下任一項。`prepare` 只重建邊線影像帶及其目標，個別 CNN 指令會自行準備資料。

```bash
python train.py --data ../data --model selector      --work runs/selector
python train.py --data ../data --model prepare       --work runs/prepare
python train.py --data ../data --model plain         --work runs/plain
python train.py --data ../data --model position      --work runs/position
python train.py --data ../data --model position_long --work runs/position_long
```

| `--model` | 原始訓練入口 | 產出位置，相對於 `--work` |
|---|---|---|
| `selector` | `analysis/localization_ensemble_select.py` | `outputs/localization_ensemble_20261202/selector.joblib` |
| `plain` | `analysis/localization_edges.py train --variant plain --folds all --epochs 8` | `outputs/localization_round2_20261201/edges/foldall.pt` |
| `position` | `analysis/localization_edges.py train --variant position --folds all --epochs 8` | `outputs/localization_round2_20261201/edges/position/foldall.pt` |
| `position_long` | `analysis/localization_edges.py train --variant position_long --folds all --epochs 32` | `outputs/localization_round2_20261201/edges/position_long/foldall.pt` |

- `elapsed_seconds.json` 記錄本次各步驟耗時。CNN 逐輪紀錄在各權重旁的 `foldall_history.json`。選擇器自行執行場域三折、門檻選擇及全量重訓。
- `foldall` 指最終全場域重訓。原始碼檔頭的 8 輪是預設值，`position_long` 以命令列指定 32 輪。三個 CNN 的最終重訓沿用已選設定，沒有再跑篩選 16 個候選方案的實驗。
- `weights/` 是原 v42 的四份最終權重。`train.py` 從頭擬合四個模型，不讀取此目錄。原始訓練日誌、各場域折別、門檻比較與核對值在 `evidence/`。

## 3. 核對

```bash
# 驗證補充包內容
python verify.py
# 對應已完成的執行目錄，按實際執行項目檢查 SHA-256
python verify.py --work runs/selector
python verify.py --work runs/prepare
```

2026-12-16 在原機既有環境、獨立目錄實測，未在全新虛擬環境逐項重裝依賴。

- CPU 重訓選擇器，`selector.joblib`、樣本摘要、校準比較、模型選擇檔的 SHA-256 與歷史檔相同。
- CNN 全量重建的 `profiles.npy`、`targets.npy`、`valid.npy`、`objects.json` 及 `gt.json` 與原始檔逐位元組相同。另核對位置特徵並以各原權重在 CPU 做 16 筆樣本前向與反向傳播測試。
- 本次未重跑三個 CNN 的完整 GPU 訓練。原訓練碼設定種子，未強制所有 CUDA 運算具決定性。跨硬體或套件版本可能出現雜湊差異，`verify.py` 僅比較檔案內容。
- 上述測試驗證訓練程式。原圖到最終外框的推論驗證範圍見 [報告第五節](REPORT.md) 與原套件 `VERIFICATION.md`。

## 4. 檔案出處

- [train.py](train.py) 和 [verify.py](verify.py) 是本次新增入口與核對工具。`analysis/` 維持原始研究檔名和內容，請從 `train.py` 啟動以建立原程式需要的相對目錄。
- 兩個訓練入口及其相依檔出自 `v42_bbox/analysis/localization/frozen_sources.zip`。原 `v42_bbox/reference/originals.zip` 沒有這兩個訓練入口。
- [候選特徵準備](analysis/localization_ensemble_prepare.py) 從 `archives/analysis_before_cleanup_20261203.tar.gz` 復原，已核對當時發佈清單 SHA-256。另附 [候選產生](analysis/localization_ensemble_generate.py)、[特徵定義](analysis/geometry_ensemble.py)、[尺寸分段選擇](analysis/localization_gate.py) 與 [來源清單](evidence/source_manifest.json)。
