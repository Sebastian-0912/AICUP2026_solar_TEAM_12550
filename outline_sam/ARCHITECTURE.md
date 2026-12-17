# v42 方法與架構

[回到操作說明](README.md) · [檢視驗證結果](VERIFICATION.md)

## 先看一個框

第一張 EO 影像 `test_001.jpg` 的第 0 個物件，在 v42 的四個角點為下列座標。

```json
{
  "label": "solar_panel",
  "points": [[1580.264, 488.152], [1579.671, 343.701], [1491.567, 343.829], [1492.416, 489.332]],
  "bbox": [1491.567, 343.701, 1580.264, 489.332]
}
```

`points` 表示可見輪廓。原提交檔只存輪廓、類別和異常物件的原因句。上例的 `bbox` 是 [boxes.py](boxes.py) 額外計算的水平外接框，適合裁切影像。計算多邊形 IoU 或繪製斜板時應使用原始 `points`。v42 有 17,412 個物件的頂點數不等於四，強制四邊形會失去裁切或轉角資訊。

上游物件的 `box` 可能是偵測器提示框，也可能已由中間階段更新。匯出時統一從最後的 `points` 重算。EO 與 IR 分別使用各自的原圖座標，兩個模態的同名影像不能直接共用座標。

## 資料流

```mermaid
flowchart TD
    A["EO 或 IR 原圖"] --> B["PRB-FPN-CSP 三尺度偵測"]
    B --> C["0.25 篩選、前景凸包、重複框清理"]
    B --> R["保存 0.05 以上的原始候選"]
    C --> D["SAM 2.1 小幅補角、邊線 CNN 與前景擬合"]
    D --> E["補回漏框、修正斜板及邊界窄片"]
    R --> E
    E --> F["獨立 SAM2 遮罩與 SAM3 候選"]
    F --> G["梯度提升樹依預測 IoU 增益選輪廓"]
    G --> H["實例歸屬、重疊、物理邊線與相片裁切"]
    H --> I{"EO 且有可疑共邊？"}
    I -->|是| J["SAM3 驗證共邊與邊界板片歸屬"]
    I -->|否| K["最終 points"]
    J --> K
    K --> L["逐物件取 xy 最小值與最大值，產生 bbox"]
    K --> M["選用：補分類與異常原因句"]
    M --> N["v42 提交格式 JSON"]
```

## 1. 從原圖產生候選

入口為 [predict.py](predict.py) 的 `detect()` 和 `initial()`，偵測實作見 [detect.py](baseline/prb/detect.py)。

1. **PRB-FPN-CSP** 使用 YOLOv7 系列的多尺度特徵融合。實際 checkpoint 的三個偵測頭步距為 8、16、32，類別順序為 `crack`、`hotspot`、`solar_panel`。輸入尺寸參數為 1280。這一版兩個模態都直接讀原始影像，IR 偵測沿用當時的色盤。
2. **兩個信心門檻**。PRB 用 0.05 保留低信心框，非極大值抑制的 IoU 門檻為 0.45。初始實例採信心值至少 0.25 的框。EO 只保留正常板和裂紋，IR 只保留正常板和熱點。正常板框與同圖異常框 IoU 達 0.5 時，優先保留異常框。低門檻的候選另外留給補框步驟。
3. **從矩形取得前景輪廓**。在偵測框外多查看一圈像素，任一通道值大於 8 視為前景。以最大連通區的凸包建立候選，EO 補 0.5 像素位移，IR 補 0，再與原框取交集。缺少可靠邊界資訊時保留矩形。使用 [poly_refine.py](analysis/poly_refine.py) 的同版演算法。
4. **去重**。由 [box_cleanup.py](analysis/box_cleanup.py) 的函式判斷多板共框、板內小碎片和同一片板的雙重框。只移除 `group`、`fragment`、`double`，避免單憑尺寸把一片板切成多片。可重用函式由封存的 `train_geometry_eval.load_cleanup()` 讀取。

## 2. 修正輪廓和漏框

前段程式封存在 [frozen_sources.zip](analysis/localization/frozen_sources.zip)，由 [legacy.py](analysis/localization/legacy.py) 驗證檔案與成員的雜湊後載入。這個 ZIP 是執行時相依檔。閱讀程式時可將它解到另一個目錄。

```bash
python -m zipfile -e analysis/localization/frozen_sources.zip outputs/source_view
```

先讀 `refine_auto.py`。其中 `refine_boxes.py` 以原框提示 SAM 2.1 Hiera Large，將可採用的遮罩與原輪廓取凸聯集。面積最多增長 3%，同時檢查遮罩重疊和對鄰板的侵入。接著用預測多邊形面積的平方根作為尺寸，按 [gate_selection.json](outputs/localization_round2_20261201/gate_selection.json) 選擇下一步。

| 模態 | 尺寸，像素 | 方法 |
|---|---:|---|
| EO | 小於 128 | position_long 邊線 CNN，位移係數 0.5 |
| EO | 128 以上 | position 邊線 CNN，係數 1.0 |
| IR | 小於 32 | 前景連通區擬合 |
| IR | 32 至未滿 64 | plain 邊線 CNN，係數 0.25 |
| IR | 64 至未滿 128 | 保留上一步的輪廓 |
| IR | 128 以上 | 前景連通區擬合 |

**邊線 CNN** 位於 `localization_edges.py`。沿每片板的四邊分別取 32 × 65 的條帶。RGB、標準化 RGB 和兩個座標通道合為 8 通道，經三層 stride 2 的卷積、GroupNorm 與 SiLU，通道依序為 16、32、48。含位置的版本再接上 6 維幾何與模態特徵。全連接層預測每條邊兩端的位移，再用透視變換同步更新輪廓頂點。幾何無效或面積改變太大就沿用原形。

`refine_shape_boxes.py` 處理相片切邊。`complete_boxes.py` 使用前景、暗縫、低信心候選和鄰板尺度補找未覆蓋物件。`rotation_refine.py` 與 `tail_refine.py` 針對傾斜、暗板及窄片產生裁圖提示，依格線和可見區域採用修正。補框物件標記為待分類。

## 3. 從多個遮罩選出一個實例輪廓

`refine_auto_ensemble.py` 先透過場景特徵判斷要不要增加候選。必要時由 `independent_sam.py` 以網格提示產生獨立 SAM2 遮罩，再由 `sam_auto_fusion.py` 做實例融合。SAM3 的互動分割分支接受框提示，每片可產生多個候選。

`geometry_ensemble.py` 計算 36 個特徵，涵蓋尺寸、角度、邊緣支援、面積改變、遮罩品質、移除的亮區及鄰板重疊等。直方圖梯度提升回歸模型預測「候選相對舊輪廓的 IoU 增益」。`localization_ensemble_select.py` 保留預測增益大於 0.02 的候選，排除移除過多明亮區域者，再取同一物件中增益最高的一個。模型和特徵順序見 [selector_selection.json](outputs/localization_ensemble_20261202/selector_selection.json)。

模型訓練利用有標註的訓練場站，依場站切分並用 G02、G07、G10 選擇設定。推論以影像和預測框建立特徵。測試集沒有真值，無法由這些數值推斷測試集 IoU。

## 4. v42 的實例和共享邊修正

主入口為 [pipeline.py](analysis/localization/pipeline.py) 的 `refine()`。函式先驗證影像與輪廓，再依輸入階段決定從哪裡接續。

| 輸入階段 | 輸入內容 | 會執行的主要步驟 |
|---|---|---|
| `ensemble` | [已融合輪廓](reference/ensemble.json) | 遮罩盤點、實例修正、共邊和相片裁切 |
| `current` | 已完成前段盤點的輪廓 | 局部實體板片修正、共邊和裁切 |
| `physical` | [歷史最後一輪的輸入](reference/physical.json) | EO 的 SAM3 共邊與歸屬確認、最後裁切和有效性檢查 |

- [scene.py](analysis/localization/scene.py) 由可見前景、全圖格線、照片邊緣和局部遮罩建立場景資訊。
- [geometry.py](analysis/localization/geometry.py) 和 [instances.py](analysis/localization/instances.py) 處理重疊、殘餘區域、裁切板片、碎片歸屬、熱像暗縫及實體角點。SAM3 的背景語意證據可搭配 ImageNet ResNet-18 比對同張影像的鄰板，外觀相異本身不足以刪框。
- 最後的 `sam3_shared_repairs()` 只在符合條件的 EO 圖運作。以外擴框和物件內部正點取樣。遮罩品質至少 0.95、與舊框 IoU 至少 0.60、前景比例至少 0.97 才進入後續判斷。共享邊候選另要求品質至少 0.97，裁切板片歸屬支援要求 IoU 至少 0.88。實際採用還要通過鄰板與可見面積檢查。
- [最終定位檔](reference/geometry.json) 在這一步完成。從保存的 `physical` 輸入到最終定位，共有 **78 張 EO** 的頂點序列改變，IR 全數維持，總數仍為 64,737。這個統計只涵蓋最後一輪。

## 5. 框完成後的選用流程

[export_submission.py](submission/export_submission.py) 會保留已有分類和全部頂點，補足 1,033 個待分類實例。EO 取 160 × 160 的 RGB 裁圖，以 ResNet-18 判斷裂紋，門檻 0.75。IR 取 96 × 96 灰階裁圖，與同張影像最多 30 個鄰板的中位參考比較；[hs_cls.py](analysis/hs_cls.py) 將相對亮度、鄰板差值和熱點圖送入 ResNet-18，再接上四個熱分布統計特徵判斷熱點，門檻 0.95。

Qwen2.5-0.5B 的任務微調版接收位置、尺寸、鄰板和配對影像的文字描述。它生成異常原因，再由 [reasoner.py](baseline/reason/reasoner.py) 的 `snap` 選擇最相近的合法候選句。這兩個後段都維持已完成的幾何座標。

## 權重和程式索引

| 模組 | 套件內相對路徑 | 來源 |
|---|---|---|
| PRB 偵測器 | `baseline/prb/runs/train/pv/weights/best.pt` | 隨附競賽任務權重 |
| 邊線 CNN | `outputs/localization_round2_20261201/edges/`、其下的 `position/`、`position_long/` 各有一個 `foldall.pt` | 隨附三個全訓練集模型 |
| 輪廓選擇器 | `outputs/localization_ensemble_20261202/selector.joblib` | 隨附任務回歸模型 |
| SAM 2.1、SAM 3、鄰板 ResNet-18 | `outputs/localization_refine_20261201/weights/` | 另行取得，見 [README 第 3 節](README.md) |
| EO 裂紋、IR 熱點 | `outputs/crack_cls/resnet18_foldall.pt`、`outputs/hs_cls/hs_all.pt` | 隨附任務分類器 |
| 文字生成 | `baseline/weights/qwen_reason/` | 隨附競賽微調版和 tokenizer，只用於生成原因 |

程式保留原有模型目錄結構，便於對照歷史來源。[original_sources.json](reference/original_sources.json) 保存原始雜湊，[originals.zip](reference/originals.zip) 包含當時的前處理批次程式及為了移植而調整過的檔案原版。此次新增 `predict.py` 串接原有模型與幾何函式，將 ResNet-18 路徑改為套件內相對路徑，並為分類及提交入口加入輸入、輸出和裝置選項。載入完整熱點模型時略過重複的 ImageNet 初始權重下載。

隨附的 SAM 推論原始碼對應 [SAM2 版本 2b90b9f](https://github.com/facebookresearch/sam2/tree/2b90b9f5ceec907a1c18123530e92e794ad901a4) 和 [SAM3 版本 31cb7e6](https://github.com/facebookresearch/sam3/tree/31cb7e624e4fe95301b1be1d4e809111593d2e45)。各來源授權文件保留於 [SAM2](third_party/sam2/LICENSE)、[SAM3](third_party/sam3/LICENSE)、[PRB](baseline/prb/LICENSE.md) 與 [Qwen](baseline/weights/qwen_reason/LICENSE)。本套件以推論與歷史重現為範圍，原始研究中的其他實驗、訓練資料和全套訓練環境未收錄。
