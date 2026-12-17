# 外框流程（SAM 2 + SAM 3）在本 repo 中的放置方式

本資料夾是隊員撰寫的模組外框（outline）推論程式，內容與他原本的套件相同，操作方式請看同資料夾的
[README.md](README.md)、[ARCHITECTURE.md](ARCHITECTURE.md) 與 [VERIFICATION.md](VERIFICATION.md)。

為了讓 repo 保持精簡，下列檔案**沒有**放進 repo，改放在外框資產包 `TEAM_12550_outline_assets.zip`
（下載連結見上層 [WEIGHTS.md](../WEIGHTS.md)）。在本資料夾解壓縮後，路徑就與原套件一致：

| 路徑 | 內容 |
|---|---|
| `outputs/localization_round2_20261201/edges/**/foldall.pt` | 3 個邊線 CNN 的權重（本隊自行訓練） |
| `outputs/localization_ensemble_20261202/selector.joblib` | 輪廓選擇器（HistGradientBoosting，本隊自行訓練） |
| `reference/physical.json`、`reference/geometry.json`、`reference/ensemble.json`、`reference/sam3_shared.zip` | 各階段保存的中間結果 |
| `reference/20261203_v42_sam2-sam3_latest-localization.json`、`reference/boxes_v42.csv` | 外框流程的最終輸出（主流程的輸入） |
| `training/weights/`、`training/train_inputs.zip` | 訓練補充包的四個權重（與上列權重相同）與訓練輸入 |

SAM 2、SAM 3 的程式與權重由 Meta 公開，本隊不轉發。請取得相同版本的程式（與本隊使用的檔案內容相同）：

```bash
cd outline_sam
git clone https://github.com/facebookresearch/sam2 third_party/sam2 && git -C third_party/sam2 checkout 2b90b9f
git clone https://github.com/facebookresearch/sam3 third_party/sam3 && git -C third_party/sam3 checkout 31cb7e6
```

權重的申請與下載見 [README.md](README.md) 第 3 節。

原套件另外附了與官方 baseline 相同的檔案（`baseline/`、`data/evaluation_kit/`、Qwen 與 PRB-FPN 權重）。
這些檔案在本 repo 只保留一份，請在本資料夾建立連結：

```bash
cd outline_sam
ln -s ../baseline baseline
mkdir -p data && ln -s ../../data/evaluation_kit data/evaluation_kit && ln -s ../../data/test data/test
```

`outputs/crack_cls/resnet18_foldall.pt` 與 `outputs/hs_cls/hs_all.pt` 與主流程權重包中的同名檔案相同（SHA-256 一致），
需要時由主流程的 `outputs/` 複製或連結過來。

四個外框模型的訓練程式與訓練紀錄在 [training/](training/)（說明見 [training/README.md](training/README.md)、[training/REPORT.md](training/REPORT.md)）。

公開模型（SAM 2.1 Hiera Large、SAM 3、ImageNet ResNet-18）的下載方式見 [README.md](README.md) 第 3 節。

## 與主流程的銜接

外框流程的最終輸出 `reference/20261203_v42_sam2-sam3_latest-localization.json`
（SHA-256 `b02eb8bc1ca18613ee5c5ff78c42156b790e391f6dcc048ccc35f1fabf4cfb7d`）放到主流程的
`data/external/teammate/20261203_v42_sam2-sam3_latest-localization.json`，主流程只取用其中的外框座標。
