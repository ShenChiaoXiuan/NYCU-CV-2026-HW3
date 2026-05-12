"""
訓練曲線 + 混淆矩陣視覺化
============================
用法：
  # 只畫訓練曲線（從 log 檔）
  python plot_training.py --log logs/train_20260509_191716.log

  # 訓練曲線 + 混淆矩陣（需要 best_model.pth 和資料集）
  python plot_training.py \
      --log logs/train_20260509_191716.log \
      --confusion \
      --data_dir /home/a32507826/DL_114-2/HW3 \
      --checkpoint best_model.pth

輸出：
  training_curves.png   → train/val loss 曲線
  confusion_matrix.png  → 類別混淆矩陣（需要 --confusion）
"""

import re
import json
import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path


# ──────────────────────────────────────────────
# 1. 解析 log 檔
# ──────────────────────────────────────────────

def parse_log(log_path: str) -> dict:
    """
    從 log 檔解析出：
    - 每個 epoch 的 train_loss, val_loss
    - 每個 batch 的各項 loss（cls, box, mask, rpn）
    """
    epochs = []
    batch_losses = []

    epoch_re   = re.compile(r"--- Epoch (\d+)/(\d+)")
    summary_re = re.compile(r"Summary \| train_loss=([\d.]+)\s+val_loss=([\d.]+)\s+time=([\d.]+)")
    batch_re   = re.compile(
        r"\[Epoch (\d+)\]\[(\d+)/(\d+)\].*loss=([\d.]+).*"
        r"cls=([\d.]+).*box=([\d.]+).*mask=([\d.]+).*rpn=([\d.]+)"
    )
    improve_re = re.compile(r"Val loss improved → ([\d.]+)")
    stop_re    = re.compile(r"Early stopping triggered after (\d+) epochs")

    current_epoch = None

    with open(log_path, "r") as f:
        for line in f:
            # epoch 開始
            m = epoch_re.search(line)
            if m:
                current_epoch = int(m.group(1))
                continue

            # batch 內部 loss
            m = batch_re.search(line)
            if m:
                batch_losses.append({
                    "epoch": int(m.group(1)),
                    "batch": int(m.group(2)),
                    "total_batches": int(m.group(3)),
                    "loss": float(m.group(4)),
                    "cls":  float(m.group(5)),
                    "box":  float(m.group(6)),
                    "mask": float(m.group(7)),
                    "rpn":  float(m.group(8)),
                })
                continue

            # epoch 結束 summary
            m = summary_re.search(line)
            if m:
                improved = False
                best_val = None
                m2 = improve_re.search(line)
                if m2:
                    improved = True
                    best_val = float(m2.group(1))
                epochs.append({
                    "epoch":      current_epoch,
                    "train_loss": float(m.group(1)),
                    "val_loss":   float(m.group(2)),
                    "time":       float(m.group(3)),
                    "improved":   improved,
                })
                continue

            # val loss improved（在下一行）
            m = improve_re.search(line)
            if m and epochs:
                epochs[-1]["improved"] = True

    return {"epochs": epochs, "batch_losses": batch_losses}


# ──────────────────────────────────────────────
# 2. 畫訓練曲線
# ──────────────────────────────────────────────

def plot_training_curves(data: dict, save_path: str = "training_curves.png"):
    epochs     = data["epochs"]
    batch_data = data["batch_losses"]

    if not epochs:
        print("❌ 找不到 epoch summary，請確認 log 格式")
        return

    ep_nums     = [e["epoch"]      for e in epochs]
    train_losses = [e["train_loss"] for e in epochs]
    val_losses   = [e["val_loss"]   for e in epochs]
    improved_eps = [e["epoch"] for e in epochs if e.get("improved")]
    best_epoch   = min(epochs, key=lambda x: x["val_loss"])

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("HW3 Training Summary", fontsize=16, fontweight="bold", y=0.98)

    # ── 圖1：train/val loss 曲線 ──
    ax = axes[0, 0]
    ax.plot(ep_nums, train_losses, "o-", color="#534AB7", linewidth=2,
            markersize=5, label="Train loss")
    ax.plot(ep_nums, val_losses,   "s-", color="#D85A30", linewidth=2,
            markersize=5, label="Val loss")
    # 標記 checkpoint saved 的點
    for ep in improved_eps:
        idx = ep_nums.index(ep)
        ax.axvline(ep, color="#1D9E75", alpha=0.2, linewidth=1)
        ax.plot(ep, val_losses[idx], "^", color="#1D9E75", markersize=8, zorder=5)
    # 最佳點
    ax.plot(best_epoch["epoch"], best_epoch["val_loss"], "*",
            color="gold", markersize=14, zorder=6, label=f"Best (ep{best_epoch['epoch']}, val={best_epoch['val_loss']:.4f})")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Train / Val Loss")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_xticks(ep_nums)

    # ── 圖2：各項 loss 分項曲線（從 batch 資料算 epoch 平均）──
    ax = axes[0, 1]
    if batch_data:
        from collections import defaultdict
        ep_cls = defaultdict(list)
        ep_box = defaultdict(list)
        ep_mask = defaultdict(list)
        ep_rpn  = defaultdict(list)
        for b in batch_data:
            ep_cls[b["epoch"]].append(b["cls"])
            ep_box[b["epoch"]].append(b["box"])
            ep_mask[b["epoch"]].append(b["mask"])
            ep_rpn[b["epoch"]].append(b["rpn"])
        ep_list = sorted(ep_cls.keys())
        ax.plot(ep_list, [np.mean(ep_cls[e])  for e in ep_list],  "o-", label="cls",  color="#534AB7", linewidth=1.5)
        ax.plot(ep_list, [np.mean(ep_box[e])  for e in ep_list],  "s-", label="box",  color="#D85A30", linewidth=1.5)
        ax.plot(ep_list, [np.mean(ep_mask[e]) for e in ep_list],  "^-", label="mask", color="#1D9E75", linewidth=1.5)
        ax.plot(ep_list, [np.mean(ep_rpn[e])  for e in ep_list],  "D-", label="rpn",  color="#EF9F27", linewidth=1.5)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.set_title("各項 Loss 分項（Train epoch 平均）")
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
    else:
        ax.text(0.5, 0.5, "無 batch loss 資料", ha="center", va="center",
                transform=ax.transAxes, color="gray")
        ax.set_title("各項 Loss 分項")

    # ── 圖3：val loss 改善記錄 ──
    ax = axes[1, 0]
    colors = ["#1D9E75" if e.get("improved") else "#888" for e in epochs]
    bars = ax.bar(ep_nums, val_losses, color=colors, alpha=0.7, edgecolor="white", linewidth=0.5)
    ax.axhline(best_epoch["val_loss"], color="gold", linestyle="--", linewidth=1.5,
               label=f"Best val loss = {best_epoch['val_loss']:.4f}")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Val Loss")
    ax.set_title("Val Loss by Epoch（綠色 = checkpoint saved）")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis="y")
    ax.set_xticks(ep_nums)

    # ── 圖4：訓練時間 ──
    ax = axes[1, 1]
    times = [e["time"] / 60 for e in epochs]  # 轉成分鐘
    ax.bar(ep_nums, times, color="#7F77DD", alpha=0.7, edgecolor="white")
    ax.axhline(np.mean(times), color="#D85A30", linestyle="--", linewidth=1.5,
               label=f"平均 {np.mean(times):.1f} 分鐘/epoch")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("時間（分鐘）")
    ax.set_title("每個 Epoch 訓練時間")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis="y")
    ax.set_xticks(ep_nums)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"✓ 訓練曲線已存到 {save_path}")

    # 印出統計
    print(f"\n訓練統計：")
    print(f"  總 epoch 數：{len(epochs)}")
    print(f"  最佳 epoch：{best_epoch['epoch']}，val_loss={best_epoch['val_loss']:.4f}")
    print(f"  最終 train_loss：{train_losses[-1]:.4f}")
    print(f"  最終 val_loss：{val_losses[-1]:.4f}")
    print(f"  平均每 epoch：{np.mean([e['time'] for e in epochs])/60:.1f} 分鐘")


# ──────────────────────────────────────────────
# 3. 混淆矩陣（需要模型和資料）
# ──────────────────────────────────────────────

def plot_confusion_matrix(data_dir: str, checkpoint: str,
                           save_path: str = "confusion_matrix.png"):
    """
    在 val set 上跑 inference，比對預測 label 和 ground truth label，畫混淆矩陣。
    注意：這是 instance-level 的混淆矩陣，每個 instance 算一筆。
    """
    import torch
    import tifffile
    from pathlib import Path

    try:
        from torchvision.models.detection import maskrcnn_resnet50_fpn
        from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
        from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
        from torchvision.models.detection.anchor_utils import AnchorGenerator
    except ImportError:
        print("❌ 請先安裝 torchvision：pip install torchvision")
        return

    CLASS_NAMES = ["background", "class1", "class2", "class3", "class4"]
    NUM_CLASSES = 5
    SCORE_THRESH = 0.3
    IOU_THRESH   = 0.5

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  使用裝置：{device}")

    # 載入模型
    anchor_generator = AnchorGenerator(
        sizes=((16,), (32,), (64,), (128,), (256,)),
        aspect_ratios=((0.5, 1.0, 2.0),) * 5
    )
    model = maskrcnn_resnet50_fpn(weights=None, rpn_anchor_generator=anchor_generator)
    model.roi_heads.detections_per_img = 300
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, NUM_CLASSES)
    in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
    model.roi_heads.mask_predictor = MaskRCNNPredictor(in_features_mask, 256, NUM_CLASSES)

    state = torch.load(checkpoint, map_location=device)
    model.load_state_dict(state)
    model.to(device).eval()
    print(f"  載入 checkpoint：{checkpoint}")

    # 讀 val set（最後 10% 的資料）
    root = Path(data_dir)
    train_dir = root / "train"
    all_samples = sorted([d for d in train_dir.iterdir() if d.is_dir()])
    n_train = int(len(all_samples) * 0.9)
    val_samples = all_samples[n_train:]
    print(f"  Val samples：{len(val_samples)} 張")

    # confusion matrix (4×4，不含 background)
    # 行 = ground truth，列 = prediction
    conf_matrix = np.zeros((4, 4), dtype=int)

    def read_img(path):
        img = tifffile.imread(str(path))
        if img.ndim == 2:
            img = np.stack([img] * 3, axis=-1)
        elif img.shape[2] == 4:
            img = img[:, :, :3]
        img = img.astype(np.float32) / 255.0
        return torch.from_numpy(img.transpose(2, 0, 1))

    def compute_mask_iou(pred_mask, gt_mask):
        intersection = (pred_mask & gt_mask).sum()
        union = (pred_mask | gt_mask).sum()
        return intersection / (union + 1e-6)

    with torch.no_grad():
        for i, sample_dir in enumerate(val_samples):
            img_tensor = read_img(sample_dir / "image.tif").unsqueeze(0).to(device)
            outputs = model(img_tensor)[0]

            pred_boxes  = outputs["boxes"].cpu().numpy()
            pred_scores = outputs["scores"].cpu().numpy()
            pred_labels = outputs["labels"].cpu().numpy()
            pred_masks  = outputs["masks"].cpu().numpy()

            keep = pred_scores >= SCORE_THRESH
            pred_boxes  = pred_boxes[keep]
            pred_labels = pred_labels[keep]
            pred_masks  = (pred_masks[keep, 0] > 0.5).astype(bool)

            # 讀 ground truth
            gt_labels_list = []
            gt_masks_list  = []
            for cls_idx, cls_name in enumerate(CLASS_NAMES[1:], start=1):
                mask_path = sample_dir / f"{cls_name}.tif"
                if not mask_path.exists():
                    continue
                cls_mask = tifffile.imread(str(mask_path))
                for inst_id in np.unique(cls_mask):
                    if inst_id == 0:
                        continue
                    gt_labels_list.append(cls_idx)
                    gt_masks_list.append((cls_mask == inst_id).astype(bool))

            # 為每個 GT instance 找最佳匹配的 prediction
            matched_pred = set()
            for gt_idx, (gt_label, gt_mask) in enumerate(zip(gt_labels_list, gt_masks_list)):
                best_iou   = 0
                best_pred  = -1
                best_label = -1
                for p_idx, (p_label, p_mask) in enumerate(zip(pred_labels, pred_masks)):
                    if p_idx in matched_pred:
                        continue
                    iou = compute_mask_iou(p_mask, gt_mask)
                    if iou > best_iou:
                        best_iou   = iou
                        best_pred  = p_idx
                        best_label = p_label
                if best_iou >= IOU_THRESH and best_pred >= 0:
                    matched_pred.add(best_pred)
                    conf_matrix[gt_label - 1][best_label - 1] += 1

            if (i + 1) % 5 == 0:
                print(f"  [{i+1}/{len(val_samples)}] 處理中...")

    # 畫混淆矩陣
    class_names = CLASS_NAMES[1:]  # class1~class4
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Confusion Matrix（Val Set，IoU≥0.5）", fontsize=14, fontweight="bold")

    # 原始數量
    ax = axes[0]
    im = ax.imshow(conf_matrix, cmap="Blues")
    ax.set_xticks(range(4))
    ax.set_yticks(range(4))
    ax.set_xticklabels(class_names, fontsize=11)
    ax.set_yticklabels(class_names, fontsize=11)
    ax.set_xlabel("預測 (Predicted)", fontsize=12)
    ax.set_ylabel("真實 (Ground Truth)", fontsize=12)
    ax.set_title("數量")
    plt.colorbar(im, ax=ax)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, str(conf_matrix[i, j]),
                    ha="center", va="center",
                    color="white" if conf_matrix[i, j] > conf_matrix.max() * 0.5 else "black",
                    fontsize=13, fontweight="bold")

    # 正規化（每列除以該 GT class 的總數）
    ax = axes[1]
    row_sum = conf_matrix.sum(axis=1, keepdims=True).astype(float)
    conf_norm = np.divide(conf_matrix, row_sum, where=row_sum != 0) * 100
    im2 = ax.imshow(conf_norm, cmap="Blues", vmin=0, vmax=100)
    ax.set_xticks(range(4))
    ax.set_yticks(range(4))
    ax.set_xticklabels(class_names, fontsize=11)
    ax.set_yticklabels(class_names, fontsize=11)
    ax.set_xlabel("預測 (Predicted)", fontsize=12)
    ax.set_ylabel("真實 (Ground Truth)", fontsize=12)
    ax.set_title("比例（%）")
    plt.colorbar(im2, ax=ax)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{conf_norm[i, j]:.1f}%",
                    ha="center", va="center",
                    color="white" if conf_norm[i, j] > 50 else "black",
                    fontsize=11, fontweight="bold")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"✓ 混淆矩陣已存到 {save_path}")

    # 印出 per-class accuracy
    print("\nPer-class accuracy（對角線 / 該 class 總數）：")
    for i, cls_name in enumerate(class_names):
        total = conf_matrix[i].sum()
        if total > 0:
            acc = conf_matrix[i, i] / total * 100
            print(f"  {cls_name}: {conf_matrix[i,i]}/{total} = {acc:.1f}%")
        else:
            print(f"  {cls_name}: 無樣本")


# ──────────────────────────────────────────────
# 4. Entry Point
# ──────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="HW3 訓練視覺化")
    parser.add_argument("--log",        type=str, required=True,
                        help="log 檔路徑，例如 logs/train_20260509_191716.log")
    parser.add_argument("--confusion",  action="store_true",
                        help="加上此參數才畫混淆矩陣（需要 --data_dir 和 --checkpoint）")
    parser.add_argument("--data_dir",   type=str, default=None,
                        help="資料集根目錄")
    parser.add_argument("--checkpoint", type=str, default="best_model.pth",
                        help="模型 checkpoint 路徑")
    parser.add_argument("--out_dir",    type=str, default=".",
                        help="輸出圖片的目錄")
    return parser.parse_args()


def main():
    args = parse_args()
    out = Path(args.out_dir)
    out.mkdir(exist_ok=True)

    print(f"讀取 log：{args.log}")
    data = parse_log(args.log)
    print(f"  找到 {len(data['epochs'])} 個 epoch，{len(data['batch_losses'])} 筆 batch log")

    # 訓練曲線
    plot_training_curves(data, save_path=str(out / "training_curves.png"))

    # 混淆矩陣
    if args.confusion:
        if not args.data_dir:
            print("❌ 需要 --data_dir 才能畫混淆矩陣")
        else:
            print("\n計算混淆矩陣（在 val set 上跑 inference）...")
            plot_confusion_matrix(
                data_dir=args.data_dir,
                checkpoint=args.checkpoint,
                save_path=str(out / "confusion_matrix.png")
            )


if __name__ == "__main__":
    main()