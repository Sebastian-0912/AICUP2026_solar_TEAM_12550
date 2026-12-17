# v42 驗證紀錄

[回到操作說明](README.md) · [方法與架構](ARCHITECTURE.md)

2026 年 12 月 16 日在獨立目錄測試，原始推論資料和權重以唯讀方式使用。下表分開記錄每次測試的起點。**已重現全量最後一輪和原始提交檔。從原圖到所有 SAM 階段的全新 GPU 推論仍未完成驗證**，當時 GPU 顯存由其他工作占用。

| 實測項目 | 輸入與結果 |
|---|---|
| 資產和環境 | 核對隨附權重、規則、模型來源與三個外部權重的 SHA-256。`doctor --weights` 通過，使用原機 Linux 的 `lps` 環境。未在全新環境逐項重新安裝 |
| 原圖到初始輪廓 | PRB 在 CPU 跑 EO/test_395 和 IR/test_635，清理後各 10、32 個初始物件。初始頂點與原 GPU 結果有差異。以當時的偵測 TXT 重跑相同兩張前處理，低信心框及清理後的物件全部相同 |
| 邊線與融合 | 三個邊線 CNN 分別載入並完成 CPU 前向測試。使用原本的上游輪廓與遮罩重新執行選擇器，EO/test_248、IR/test_635、IR/test_652 的 5、32、26 個輪廓逐點符合歷史 ensemble 檔 |
| 最後一輪幾何 | 從 `reference/physical.json`、原始 1,392 張測試圖及已存的 SAM3 遮罩重跑 `batch --input-stage physical`。實際輸出與 `reference/geometry.json` 逐位元組相同，包含 64,737 個物件 |
| 保存紀錄重建 | 以上述重算結果接回分類與原因紀錄。重建檔等於 v42 原檔，通過隨附官方格式檢查 |
| 重新分類和文字生成 | 另以相同最終幾何檔在 CPU 跑任務分類器及 Qwen。1,033 個待分類物件都判為正常板，155 筆異常原因經候選句比對後，完整提交檔等於原 v42。CPU 與歷史 GPU 分類機率最大絕對差約 0.00973，最終標籤一致 |
| 外接框 | 對 v42 的 64,737 筆及原 v57 的 64,790 筆逐一比對 JSON 與 CSV。影像、索引、類別、四個外接邊界無差異，JSON 保留原有頂點和原因句 |
| 程式測試 | 18 項定位單元測試通過，涵蓋邊界裁切、完整性、快取與續跑保護等 |

## 三個核對點

| 檔案 | SHA-256 |
|---|---|
| `reference/physical.json` | `6ed64d645f24dbeb5b44c46101056b33249ee11470890afead488e460c85d937` |
| `reference/geometry.json` | `3281285fd9a8f822099c47e4ec2222b96edf5f9a52f7c51508d51f62ca6a6c18` |
| `reference/20261203_v42_sam2-sam3_latest-localization.json` | `b02eb8bc1ca18613ee5c5ff78c42156b790e391f6dcc048ccc35f1fabf4cfb7d` |

可在套件根目錄執行以下檢查。單元測試需先準備好 README 中的模型環境。

```bash
python3 prepare.py
python3 data/evaluation_kit/make_submission.py --check reference/20261203_v42_sam2-sam3_latest-localization.json
PYTHONPATH=analysis python -m unittest localization.tests -v
```

上述結果證明檔案與已保存的 v42 結果一致。測試集沒有公開真值，格式檢查與雜湊比對不能判定偵測準確率，也無法證明 v57 的歷史生成方式。
