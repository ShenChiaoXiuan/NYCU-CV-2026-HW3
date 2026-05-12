import os
import gc
import json
import time
import random
import logging
import argparse
import datetime
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple

import torch
import torch.utils.data as data
import torchvision.transforms.functional as TF
from torchvision.models.detection import (
    maskrcnn_resnet50_fpn,
    MaskRCNN_ResNet50_FPN_Weights,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
from torchvision.models.detection.anchor_utils import AnchorGenerator

import tifffile
from pycocotools import mask as mask_utils


CLASS_NAMES = ["background", "class1", "class2", "class3", "class4"]
NUM_CLASSES = len(CLASS_NAMES)


def setup_logger(log_path: str, name: str = "hw3") -> logging.Logger:
    """Create a logger that writes to both console and a log file."""
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter(
        "[%(asctime)s][%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    fh = logging.FileHandler(log_path)
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    return logger


def augment(
    img_tensor: torch.Tensor, masks: list
) -> Tuple[torch.Tensor, list]:
    """Randomly flip image and masks horizontally and vertically."""
    if random.random() > 0.5:
        img_tensor = TF.hflip(img_tensor)
        masks = [np.fliplr(m).copy() for m in masks]

    if random.random() > 0.5:
        img_tensor = TF.vflip(img_tensor)
        masks = [np.flipud(m).copy() for m in masks]

    return img_tensor, masks


class CellDataset(data.Dataset):
    """Dataset for colored medical cell images.

    Directory structure::

        train/
          <image_name>/
            image.tif
            class1.tif
            class2.tif / class3.tif / class4.tif
        test_release/
          <image_name>.tif
        test_image_name_to_ids.json
    """

    def __init__(self, root: str, split: str = "train") -> None:
        self.root = Path(root)
        self.split = split

        if split in ("train", "val"):
            train_dir = self.root / "train"
            all_samples = sorted(
                [d for d in train_dir.iterdir() if d.is_dir()]
            )
            n_train = int(len(all_samples) * 0.9)
            if split == "train":
                self.samples = all_samples[:n_train]
            else:
                self.samples = all_samples[n_train:]
        else:
            test_dir = self.root / "test_release"
            self.samples = sorted(test_dir.glob("*.tif"))
            with open(self.root / "test_image_name_to_ids.json") as f:
                id_list = json.load(f)
            self.name_to_id: Dict[str, int] = {
                item["file_name"]: item["id"] for item in id_list
            }

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        if self.split in ("train", "val"):
            return self._load_train_sample(idx)
        return self._load_test_sample(idx)

    def _read_image(self, path: str) -> torch.Tensor:
        img = tifffile.imread(path)
        if img.ndim == 2:
            img = np.stack([img] * 3, axis=-1)
        elif img.ndim == 3 and img.shape[2] == 4:
            img = img[:, :, :3]
        elif img.ndim == 3 and img.shape[2] == 1:
            img = np.repeat(img, 3, axis=2)
        img = img.astype(np.float32) / 255.0
        return torch.from_numpy(img.transpose(2, 0, 1))

    def _load_train_sample(self, idx: int) -> Tuple[torch.Tensor, dict]:
        sample_dir = self.samples[idx]
        img_tensor = self._read_image(str(sample_dir / "image.tif"))

        labels, raw_masks = [], []

        for cls_idx, cls_name in enumerate(CLASS_NAMES[1:], start=1):
            mask_path = sample_dir / f"{cls_name}.tif"
            if not mask_path.exists():
                continue
            cls_mask = tifffile.imread(str(mask_path))
            instance_ids = np.unique(cls_mask)
            instance_ids = instance_ids[instance_ids != 0]

            for inst_id in instance_ids:
                binary_mask = (cls_mask == inst_id).astype(np.uint8)
                ys, xs = np.where(binary_mask)
                if len(xs) == 0:
                    continue
                x1, y1, x2, y2 = (
                    xs.min(), ys.min(), xs.max(), ys.max()
                )
                if x2 <= x1 or y2 <= y1:
                    continue
                labels.append(cls_idx)
                raw_masks.append(binary_mask)

        if self.split == "train" and len(raw_masks) > 0:
            img_tensor, raw_masks = augment(img_tensor, raw_masks)

        boxes = []
        for m in raw_masks:
            ys, xs = np.where(m)
            x1, y1, x2, y2 = xs.min(), ys.min(), xs.max(), ys.max()
            boxes.append([float(x1), float(y1), float(x2), float(y2)])

        if len(boxes) == 0:
            target = {
                "boxes": torch.zeros((0, 4), dtype=torch.float32),
                "labels": torch.zeros((0,), dtype=torch.int64),
                "masks": torch.zeros(
                    (0, img_tensor.shape[1], img_tensor.shape[2]),
                    dtype=torch.uint8,
                ),
            }
        else:
            target = {
                "boxes": torch.tensor(boxes, dtype=torch.float32),
                "labels": torch.tensor(labels, dtype=torch.int64),
                "masks": torch.tensor(
                    np.stack(raw_masks), dtype=torch.uint8
                ),
            }

        return img_tensor, target

    def _load_test_sample(
        self, idx: int
    ) -> Tuple[torch.Tensor, dict]:
        img_path = self.samples[idx]
        img_tensor = self._read_image(str(img_path))
        fname = img_path.name
        stem = img_path.stem
        image_id = self.name_to_id.get(
            fname, self.name_to_id.get(stem, -1)
        )
        h, w = img_tensor.shape[1], img_tensor.shape[2]
        return img_tensor, {"image_id": image_id, "height": h, "width": w}


def collate_fn(batch):
    """Collate variable-size images into a batch."""
    return tuple(zip(*batch))


def build_model(
    num_classes: int, pretrained: bool = True
) -> torch.nn.Module:
    """Build Mask R-CNN with ResNet-50 + FPN backbone.

    Changes from default:
    - Smaller anchor sizes (16-256) for dense small cells.
    - detections_per_img raised to 300.
    """
    weights = MaskRCNN_ResNet50_FPN_Weights.DEFAULT if pretrained else None

    anchor_generator = AnchorGenerator(
        sizes=((16,), (32,), (64,), (128,), (256,)),
        aspect_ratios=((0.5, 1.0, 2.0),) * 5,
    )

    model = maskrcnn_resnet50_fpn(
        weights=weights,
        rpn_anchor_generator=anchor_generator,
    )

    model.roi_heads.detections_per_img = 300

    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(
        in_features, num_classes
    )

    in_features_mask = (
        model.roi_heads.mask_predictor.conv5_mask.in_channels
    )
    model.roi_heads.mask_predictor = MaskRCNNPredictor(
        in_features_mask, 256, num_classes
    )

    return model


class EarlyStopping:
    """Stop training when val loss stops improving."""

    def __init__(
        self,
        patience: int = 10,
        min_delta: float = 1e-4,
        checkpoint_path: str = "best_model.pth",
        logger: logging.Logger = None,
    ) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.checkpoint_path = checkpoint_path
        self.logger = logger or logging.getLogger("hw3")
        self.best_loss = float("inf")
        self.counter = 0
        self.best_epoch = 0

    def step(
        self, val_loss: float, epoch: int, model: torch.nn.Module
    ) -> bool:
        """Return True if training should stop."""
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            self.best_epoch = epoch
            torch.save(model.state_dict(), self.checkpoint_path)
            self.logger.info(
                f"  ✓ Val loss improved → {val_loss:.4f}"
                "  (checkpoint saved)"
            )
        else:
            self.counter += 1
            self.logger.info(
                f"  ✗ No improvement. "
                f"Patience: {self.counter}/{self.patience}"
                f"  (best={self.best_loss:.4f}"
                f" @ epoch {self.best_epoch})"
            )
            if self.counter >= self.patience:
                self.logger.info(
                    f"Early stopping triggered after {epoch} epochs."
                    f" Best epoch: {self.best_epoch}"
                )
                return True
        return False


def train_one_epoch(
    model, optimizer, loader, device, epoch, logger
) -> float:
    """Run one training epoch and return average loss."""
    model.train()
    total_loss = 0.0
    n_batches = len(loader)

    for i, (images, targets) in enumerate(loader):
        images = [img.to(device) for img in images]
        targets = [
            {k: v.to(device) for k, v in t.items()} for t in targets
        ]

        loss_dict = model(images, targets)
        losses = sum(loss_dict.values())

        optimizer.zero_grad()
        losses.backward()
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), max_norm=1.0
        )
        optimizer.step()

        total_loss += losses.item()

        if (i + 1) % max(1, n_batches // 5) == 0:
            logger.info(
                f"  [Epoch {epoch}][{i + 1}/{n_batches}]"
                f" loss={losses.item():.4f}"
                f" (cls={loss_dict.get('loss_classifier', torch.tensor(0)).item():.3f},"
                f" box={loss_dict.get('loss_box_reg', torch.tensor(0)).item():.3f},"
                f" mask={loss_dict.get('loss_mask', torch.tensor(0)).item():.3f},"
                f" rpn={loss_dict.get('loss_rpn_box_reg', torch.tensor(0)).item():.3f})"
            )

    gc.collect()
    torch.cuda.empty_cache()
    return total_loss / n_batches


@torch.no_grad()
def evaluate(model, loader, device, logger) -> float:
    """Evaluate on validation set and return average loss."""
    model.train()
    total_loss = 0.0
    for images, targets in loader:
        images = [img.to(device) for img in images]
        targets = [
            {k: v.to(device) for k, v in t.items()} for t in targets
        ]
        loss_dict = model(images, targets)
        total_loss += sum(loss_dict.values()).item()
    model.eval()
    gc.collect()
    torch.cuda.empty_cache()
    return total_loss / max(len(loader), 1)


def train(args, logger) -> None:
    """Main training loop."""
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    logger.info(f"Device: {device}")

    train_set = CellDataset(args.data_dir, split="train")
    val_set = CellDataset(args.data_dir, split="val")
    train_loader = data.DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    val_loader = data.DataLoader(
        val_set,
        batch_size=1,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=args.num_workers,
    )

    logger.info(
        f"Train samples: {len(train_set)},"
        f" Val samples: {len(val_set)}"
    )

    model = build_model(NUM_CLASSES, pretrained=True).to(device)
    total_params = sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )
    logger.info(
        f"Trainable params: {total_params / 1e6:.2f}M  (limit: 200M)"
    )

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=5, gamma=0.5
    )
    early_stopper = EarlyStopping(
        patience=args.patience,
        checkpoint_path=args.checkpoint,
        logger=logger,
    )

    logger.info("=" * 60)
    logger.info("Starting training")
    logger.info("=" * 60)

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        logger.info(
            f"\n--- Epoch {epoch}/{args.epochs}"
            f"  (lr={scheduler.get_last_lr()[0]:.6f}) ---"
        )

        train_loss = train_one_epoch(
            model, optimizer, train_loader, device, epoch, logger
        )
        val_loss = evaluate(model, val_loader, device, logger)
        scheduler.step()

        elapsed = time.time() - t0
        logger.info(
            f"  Summary | train_loss={train_loss:.4f}"
            f"  val_loss={val_loss:.4f}  time={elapsed:.1f}s"
        )

        if early_stopper.step(val_loss, epoch, model):
            break

    logger.info(f"\nTraining finished. Best checkpoint: {args.checkpoint}")


def encode_mask_to_rle(binary_mask: np.ndarray) -> dict:
    """Encode a binary mask to COCO RLE format."""
    binary_mask = np.asfortranarray(binary_mask.astype(np.uint8))
    rle = mask_utils.encode(binary_mask)
    rle["counts"] = rle["counts"].decode("utf-8")
    return rle


@torch.no_grad()
def run_inference(args, logger) -> None:
    """Run inference on test set and save results to JSON."""
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    logger.info(f"Device: {device}")

    model = build_model(NUM_CLASSES, pretrained=False).to(device)
    state = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(state)
    model.eval()
    logger.info(f"Loaded checkpoint: {args.checkpoint}")
    logger.info(f"Score threshold: {args.score_threshold}")

    test_set = CellDataset(args.data_dir, split="test")
    test_loader = data.DataLoader(
        test_set,
        batch_size=1,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=args.num_workers,
    )

    logger.info(
        f"Running inference on {len(test_set)} test images..."
    )
    results: List[dict] = []

    for i, (images, metas) in enumerate(test_loader):
        images = [img.to(device) for img in images]
        outputs = model(images)

        for output, meta in zip(outputs, metas):
            image_id = meta["image_id"]
            boxes = output["boxes"].cpu().numpy()
            scores = output["scores"].cpu().numpy()
            labels = output["labels"].cpu().numpy()
            masks = output["masks"].cpu().numpy()

            keep = scores >= args.score_threshold
            boxes = boxes[keep]
            scores = scores[keep]
            labels = labels[keep]
            masks = masks[keep]

            for box, score, label, mask in zip(
                boxes, scores, labels, masks
            ):
                binary_mask = (mask[0] > 0.5).astype(np.uint8)
                x1, y1, x2, y2 = box
                results.append(
                    {
                        "image_id": int(image_id),
                        "bbox": [
                            float(x1),
                            float(y1),
                            float(x2 - x1),
                            float(y2 - y1),
                        ],
                        "score": float(score),
                        "category_id": int(label),
                        "segmentation": encode_mask_to_rle(
                            binary_mask
                        ),
                    }
                )

        if (i + 1) % 10 == 0 or (i + 1) == len(test_loader):
            logger.info(
                f"  Processed {i + 1}/{len(test_loader)} images,"
                f" predictions so far: {len(results)}"
            )

    with open(args.output, "w") as f:
        json.dump(results, f)

    logger.info(f"Saved {len(results)} predictions → {args.output}")


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="HW3 Instance Segmentation"
    )
    parser.add_argument(
        "--mode", choices=["train", "inference"], required=True
    )
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument(
        "--checkpoint", type=str, default="best_model.pth"
    )
    parser.add_argument(
        "--output", type=str, default="test-results.json"
    )
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument(
        "--score_threshold", type=float, default=0.3
    )
    return parser.parse_args()


def main() -> None:
    """Entry point."""
    args = parse_args()
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join("logs", f"{args.mode}_{timestamp}.log")
    logger = setup_logger(log_path)

    logger.info(f"Mode: {args.mode}")
    logger.info(f"Args: {vars(args)}")
    logger.info(f"Log file: {log_path}")

    if args.mode == "train":
        train(args, logger)
    else:
        run_inference(args, logger)


if __name__ == "__main__":
    main()
