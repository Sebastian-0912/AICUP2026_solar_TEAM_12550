# AI CUP 太陽能板定位｜v42

這個資料夾整理了 **v42 從 EO／IR 原圖產生太陽能板輪廓與水平外接框的推論程式**，並保留分類、原因文字及官方格式檢查工具。所有指令都從本資料夾執行。

**直接拿框**可開啟 [boxes_v42.csv](reference/boxes_v42.csv)。**從原圖推論**使用 [predict.py](predict.py)。[方法與架構](ARCHITECTURE.md) 說明每個模型的輸入、輸出、採用條件，以及程式碼所在位置。

| 目標 | 入口 | 需要準備 |
|---|---|---|
| 把 v42 或其他提交檔轉成 bbox CSV、JSON | [boxes.py](boxes.py) | Python 3 標準庫 |
| 從已保存的定位、分類和原因紀錄重建 v42 | [reproduce.py](reproduce.py) | Python 3 標準庫 |
| 從原圖找框、修正輪廓 | [predict.py](predict.py) | 模型環境、影像、公開權重。CPU 可試跑初始偵測 |
| 重算官方測試集最後一輪幾何 | [analysis/solar.py](analysis/solar.py) | 模型環境、原始 test、公開權重，可用隨附的 SAM3 遮罩 |
| 從完整幾何檔重跑分類與原因生成 | [submission/export_submission.py](submission/export_submission.py) | 模型環境、原始 test、隨附任務權重 |

## 1. 確認版本和座標

依據 [v42 原始執行紀錄](reference/20261203_v42_sam2-sam3_latest-localization.manifest.json)，[原提交檔](reference/20261203_v42_sam2-sam3_latest-localization.json) 共 1,392 張圖、64,737 個物件。最初指定的 v57 有 64,790 個物件，兩版有部分輪廓與標籤差異。這份套件以 v42 為準。需要 v57 原框時可直接把 v57 檔案傳給 `boxes.py`。

| 影像 | solar_panel | crack | hotspot | 合計 |
|---|---:|---:|---:|---:|
| 可見光 EO，696 張 | 36,542 | 50 | 0 | 36,592 |
| 熱影像 IR，696 張 | 28,040 | 0 | 105 | 28,145 |
| 合計 | 64,582 | 50 | 105 | **64,737** |

```bash
python3 boxes.py
python3 reproduce.py
```

- `outputs/boxes_v42/boxes.csv` 每列一個物件。`index` 從 0 開始，對應影像陣列的原始順序。
- `outputs/boxes_v42/boxes.json` 保留 `points`、標籤和原有原因句，另加 `bbox`。原圖左上角為原點，x 向右、y 向下。每個框都取所有頂點的 `[xmin, ymin, xmax, ymax]`，保留原始精度。做整數切圖時可將左上取 floor，右下取 ceil，再限制於影像尺寸內。
- `outputs/rebuilt_v42.json` 由三份保存紀錄組裝。程式會確認定位檔 SHA-256、比對原始 v42 全部位元組，再執行官方格式檢查。該指令不會執行模型。
- 輸出採新檔寫入。再次執行時可分別指定 `--out 新目錄` 或 `--output 新檔.json`。

在原專案資料夾下也能匯出最初指定的 v57 框。此指令只讀取既有輪廓。

```bash
python3 boxes.py ../20261203_v57_v56-plus-veto-gray-thermal-box-in-eo-glare-region.json \
  --out outputs/boxes_v57
```

## 2. 準備推論環境

### 本機已經有完整原專案

```bash
conda activate lps
python prepare.py --local ..
python analysis/solar.py doctor --weights
```

`--local` 指向原專案根目錄，會連結本機既有的三個公開模型、`data/test` 和已安裝的 `third_party/localization_deps`，並核對雜湊。若資料夾移至別處，請將 `..` 改為原專案的實際路徑。程式不覆蓋同名檔。這些符號連結只供本機使用，交付給另一台機器時使用乾淨的資料夾或壓縮檔。

### 換一台 Linux 主機

原推論環境為 Python 3.10.22、PyTorch 2.14.1+cu130、torchvision 0.29.1、OpenCV 5.0、NumPy 2.2.6、Shapely 2.1.2，使用 RTX 4090。完整 SAM 路徑使用 CUDA 與 BF16，建議起始用單一 worker。套件沿用 Linux 的 `fcntl` 檔案鎖。

```bash
conda create -n solar-v42 python=3.10 -y
conda activate solar-v42
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.is_bf16_supported())"
python prepare.py
```

[requirements.txt](requirements.txt) 引用原環境的[版本清單](analysis/localization/requirements.txt)。如需特定 CUDA wheel，先依 [PyTorch 安裝頁](https://pytorch.org/get-started/locally/) 選擇與驅動相容的 PyTorch 和 torchvision。新環境若更換版本，尤其是讀取 `selector.joblib` 的 scikit-learn，請重新驗證結果。SAM 原始碼請依 [README_TEAM_12550.md](README_TEAM_12550.md) 以 `git clone` 取得到 `third_party/`，無需另裝同名的 sam2 或 sam3 套件。

單張推論可指定自己的原圖。重算完整官方 test 或重跑分類時，請將競賽提供的原始影像放到以下結構，或在 `data/test` 建立指向該目錄的連結。套件不含測試照片與訓練標註。

```text
data/test/
├── EO/image/test_001.jpg … test_696.jpg
└── IR/image/test_001.jpg … test_696.jpg
```

## 3. 公開權重的申請與下載

三個檔案都放在 `outputs/localization_refine_20261201/weights/`。已有原專案並完成 `prepare.py --local` 的使用者可跳過本節。以下指令供新環境使用。

### SAM 2.1 Hiera Large 與 ResNet-18

兩者可直接下載。來源為 [Meta SAM 2.1 官方權重清單](https://github.com/facebookresearch/sam2#download-checkpoints) 與 [torchvision ResNet-18 的 ImageNet 權重](https://github.com/pytorch/vision/blob/main/torchvision/models/resnet.py)。這裡的 ResNet-18 負責比對鄰近板片外觀，跟瑕疵分類的兩份任務權重用途不同。

```bash
W=outputs/localization_refine_20261201/weights
mkdir -p "$W"
curl -fL --retry 3 https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt \
  -o "$W/sam2.1_hiera_large.pt"
curl -fL --retry 3 https://download.pytorch.org/models/resnet18-f37072fd.pth \
  -o "$W/resnet18-f37072fd.pth"
```

### SAM 3 需要申請存取

1. 在瀏覽器登入自己的 Hugging Face 帳號，開啟 [facebook/sam3 模型頁](https://huggingface.co/facebook/sam3)。
2. 閱讀使用條款，依頁面填寫要求的資料並送出存取申請。待該帳號可在 **Files and versions** 開啟 `sam3.pt` 後，再執行下載。[Meta 官方說明](https://github.com/facebookresearch/sam3) 和 [Hugging Face 受限模型說明](https://huggingface.co/docs/hub/models-gated) 有列出授權流程。
3. 使用同一帳號到 [Access Tokens](https://huggingface.co/settings/tokens) 建立可讀取此模型的 token。執行下方登入指令，在互動提示中貼上 token。請勿把 token 寫進程式或交付資料夾。
4. 確認登入帳號，依 [Hugging Face CLI 用法](https://huggingface.co/docs/huggingface_hub/guides/cli) 下載 [SAM 3 原版 checkpoint](https://github.com/facebookresearch/sam3/blob/main/sam3/model_builder.py)。程式讀取檔名為 `sam3.pt`，SAM 3.1 影片權重與 Transformers 格式無法直接替代。

```bash
hf auth login
hf auth whoami
hf download facebook/sam3 sam3.pt --local-dir outputs/localization_refine_20261201/weights
python prepare.py --public
python analysis/solar.py doctor --weights
```

若收到 401 或 403，請核對網頁核准的帳號、CLI 登入帳號和 token 的讀取範圍。也可以用獲准帳號從網頁直接下載相同檔案。若雜湊不符，請核對檔案版本與下載完整性。三個公開檔案和隨附權重的完整 SHA-256 見 [assets.json](assets.json)。

## 4. 從原圖產生框

```bash
# EO 原圖，完整定位
python predict.py --image data/test/EO/image/test_395.jpg --modality EO --out outputs/eo395

# IR 原圖，完整定位
python predict.py --image data/test/IR/image/test_635.jpg --modality IR --out outputs/ir635

# CPU 僅跑 PRB、前景輪廓與去重，無需三個公開權重
python predict.py --image data/test/IR/image/test_635.jpg --modality IR \
  --stage initial --cpu --out outputs/ir635_initial
```

`--image` 也接受同一模態的影像目錄，每張影像的主檔名須唯一。用 `--stage ensemble` 可停在候選融合階段。預設 `--stage final` 會再做完整精修。每次指定本套件 `outputs/` 下的新目錄以免混到舊偵測結果。

| 輸出 | 用途 |
|---|---|
| `detector/labels/*.txt` | PRB 保存的低門檻候選，含類別、正規化中心與寬高、信心值 |
| `work/<模態>/<檔名>/` | 初始框、各階段輪廓與處理紀錄，內容依選定階段而定 |
| `geometry.json` | 以 `EO/test_395` 等名稱為鍵的定位結果 |
| `boxes.json`、`boxes.csv` | 用當次最終 `points` 算出的外接框與原物件索引 |

這條指令完成定位。新補的物件可能有 `needs_classification=true` 或暫無標籤。若只需要框，請使用 `points` 或 `boxes.csv`。官方提交仍需補齊分類和原因句。完整精修需要至少一個可用的初始實例，若沒有候選會明確報錯。

## 5. 重算 v42 測試集最後一輪

以下為本次實測的重現方式。先依第 2、3 節準備原始圖片與權重。隨附的 `physical.json` 是進入最後一輪前的全量輪廓，`sam3_shared.zip` 保存當時模型產生的遮罩及提示紀錄。解壓到新的輸出目錄後，CPU 即可重算共享邊和板片歸屬。原程式仍會核對公開權重、圖片及遮罩的 SHA-256。

```bash
python prepare.py --public
python -m zipfile -e reference/sam3_shared.zip outputs/replay/cache
python analysis/solar.py batch --predictions reference/physical.json \
  --input-stage physical --split test --threads 2 --workers 1 --output outputs/replay
python reproduce.py --geometry outputs/replay/refined_test_all.json \
  --output outputs/from_masks.json
```

- 中斷後重跑相同的 `batch` 指令即可續跑。程式會驗證先前逐張紀錄，無需再解壓。
- 若要重算這一輪的 SAM3 遮罩，使用新的空輸出目錄，略過解壓步驟並使用 GPU。
- 若要從更早的融合結果開始，使用下方指令。這會重新建立所需的分割證據，耗時與顯存需求較高。

```bash
python analysis/solar.py batch --predictions reference/ensemble.json \
  --input-stage ensemble --split test --threads 2 --workers 1 --output outputs/from_ensemble
```

`reproduce.py` 只接受與原 v42 相同的幾何檔，避免新框引用錯誤的舊標籤。如果重新定位後幾何有差異，請對完整測試集執行下一節的分類流程。

## 6. 選用的分類與原因生成

若要用隨附的分類器與微調過的 Qwen 重跑完整測試集，可指定 `reference/geometry.json` 或完整批次產生的 `refined_test_all.json`。這個階段維持原有幾何，只對待分類物件補標籤，再為異常物件產生原因句。

```bash
python submission/export_submission.py --source reference/geometry.json \
  --device cuda --out outputs/submit_run
python data/evaluation_kit/make_submission.py --check outputs/submit_run/submission.json
```

沒有 CUDA 時可用 `--device cpu`，生成文字會較慢。不同硬體與浮點精度可能改變分類分數或文字。需要精確比對歷史提交檔時請用 `reproduce.py`。

## 7. 交付與核對

- [架構與權重對照](ARCHITECTURE.md) 包含演算法、各階段程式位置和歷史檔案來源。
- [驗證紀錄](VERIFICATION.md) 區分本次實際重跑的範圍與使用既有快取的範圍。
- `outputs/` 內有必要的模型和設定，請保留。搬移時請連同 `baseline/prb/runs/`、`baseline/weights/`、`outputs/`、`analysis/localization/frozen_sources.zip` 一起複製，單靠 Git 追蹤檔案可能漏掉權重。
- 只載入可信的模型檔。原 PRB 載入程式需讀取完整 PyTorch 模型，選擇器使用 joblib。執行前先以 `python prepare.py` 核對隨附資產。
