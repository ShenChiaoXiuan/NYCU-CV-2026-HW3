# HW3 — 使用 Mask R-CNN 的實例分割

使用 Mask R-CNN（ResNet-50 + FPN）對彩色醫學細胞影像進行實例分割。
模型偵測並分割四種細胞類型（class1–class4），以 AP50 作為評估指標，並在 CodaBench 上進行競賽評分。

---

## 介紹

本專案針對顯微鏡細胞影像進行實例分割任務。每張影像包含密集分布、大小不一的細胞，需要同時偵測每個細胞的位置、類別，以及精確的輪廓遮罩。

主要設計重點：
- 縮小 anchor 尺寸（16–256）以適應小型細胞
- 提高每張圖最大偵測數至 300，應對高密度影像
- 資料增強（水平／垂直翻轉）有效擴充訓練資料
- Score threshold 調低至 0.3 以提升 recall，改善 AP50

---

## 環境設定

**需求**

- Python 3.9 以上
- 建議使用具備 CUDA 的 GPU

**安裝依賴套件**

```bash
pip install torch torchvision tifffile pycocotools imagecodecs matplotlib
```

---

## 使用方式

**1. 準備資料集**

```bash
cd /path/to/HW3
tar -xf hw3-data-release.tar
```

解壓後的目錄結構如下：

```
HW3/
├── train/
│   └── <image_name>/
│       ├── image.tif
│       ├── class1.tif
│       ├── class2.tif
│       ├── class3.tif
│       └── class4.tif
├── test_release/
│   └── <image_name>.tif
└── test_image_name_to_ids.json
```

**2. 訓練**

```bash
# 開啟 tmux，讓訓練在斷線後繼續執行
tmux new -s hw3

python main.py --mode train --data_dir /path/to/HW3

# 離開 tmux：Ctrl+B 再按 D
# 重新連回：tmux attach -t hw3
```

主要訓練參數：

| 參數 | 預設值 | 說明 |
|---|---|---|
| `--data_dir` | 必填 | 資料集根目錄路徑 |
| `--epochs` | 50 | 最大訓練 epoch 數 |
| `--batch_size` | 2 | 批次大小 |
| `--lr` | 1e-4 | 學習率 |
| `--patience` | 10 | Early stopping 容忍次數 |
| `--num_workers` | 4 | DataLoader 工作執行緒數 |
| `--checkpoint` | best_model.pth | 最佳模型儲存路徑 |

**3. Inference**

```bash
python main.py --mode inference \
    --data_dir /path/to/HW3 \
    --checkpoint best_model.pth \
    --output test-results.json \
    --score_threshold 0.3
```

**4. 壓縮並上傳至 CodaBench**

```bash
zip submission.zip test-results.json
```

將 `submission.zip` 上傳至 CodaBench 競賽頁面。

**5. 視覺化訓練結果**

```bash
# 只畫訓練曲線
python plot_training.py --log logs/train_<timestamp>.log

# 訓練曲線 + 混淆矩陣
python plot_training.py \
    --log logs/train_<timestamp>.log \
    --confusion \
    --data_dir /path/to/HW3 \
    --checkpoint best_model.pth
```

---

## 效能快照

![CodaBench 競賽成績](snapshot.png)
