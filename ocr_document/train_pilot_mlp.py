import argparse
import json
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset, TensorDataset
from torchvision import models, transforms
from transformers import AutoModel, AutoTokenizer


# ---------------------------------------------------------------------------
# Reproducibility & pure-NumPy metrics (no external sklearn dependency needed)
# ---------------------------------------------------------------------------
def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> Dict:
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1

    acc = float(np.trace(cm) / max(1, cm.sum()))
    per_class_f1: List[float] = []
    for c in range(num_classes):
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class_f1.append(float(f1))

    return {
        "accuracy": acc,
        "macro_f1": float(np.mean(per_class_f1)),
        "per_class_f1": per_class_f1,
        "confusion_matrix": cm,
    }


def print_confusion_matrix(cm: np.ndarray, class_names: List[str]) -> None:
    short = [name[:10] for name in class_names]
    header = "True \\ Pred".ljust(14) + "".join(s.rjust(12) for s in short)
    print(header)
    print("-" * len(header))
    for i, row in enumerate(cm):
        row_str = short[i].ljust(14) + "".join(f"{int(val):12d}" for val in row)
        print(row_str)


# ---------------------------------------------------------------------------
# Stage 1: Frozen ResNet-18 + BERTurk feature extraction & disk caching
# ---------------------------------------------------------------------------
class RawMultimodalDataset(Dataset):
    def __init__(self, jsonl_path: Path, image_transform):
        self.records: List[Dict] = []
        with jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.records.append(json.loads(line))
        self.image_transform = image_transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, str, int]:
        rec = self.records[idx]
        with Image.open(rec["image_path"]) as img:
            img_tensor = self.image_transform(img.convert("RGB"))
        text = rec.get("text", "") or ""
        label = int(rec["label"])
        return img_tensor, text, label


@torch.inference_mode()
def extract_and_cache_features(
    data_dir: Path,
    bert_model_name: str,
    cache_path: Path,
    device: str,
    batch_size: int = 32,
) -> Dict[str, Dict[str, torch.Tensor]]:
    print(f"[INFO] Loading frozen backbones on {device} for one-time feature caching...")
    t0 = time.perf_counter()

    resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    resnet.fc = nn.Identity()
    resnet = resnet.to(device).eval()

    tokenizer = AutoTokenizer.from_pretrained(bert_model_name)
    bert = AutoModel.from_pretrained(bert_model_name).to(device).eval()

    img_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    use_amp = device == "cuda"
    cached: Dict[str, Dict[str, torch.Tensor]] = {}

    for split in ("train", "val", "test"):
        jsonl_path = data_dir / f"metadata_{split}.jsonl"
        ds = RawMultimodalDataset(jsonl_path, img_transform)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)

        v_list, t_list, y_list = [], [], []
        for imgs, texts, labels in loader:
            imgs = imgs.to(device)
            encoded = tokenizer(
                list(texts),
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            )
            input_ids = encoded["input_ids"].to(device)
            attention_mask = encoded["attention_mask"].to(device)

            with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                v_feat = resnet(imgs)

                text_out = bert(input_ids=input_ids, attention_mask=attention_mask)
                token_emb = text_out.last_hidden_state
                mask_exp = attention_mask.unsqueeze(-1).expand(token_emb.size()).float()
                t_feat = torch.sum(token_emb * mask_exp, dim=1) / torch.clamp(mask_exp.sum(dim=1), min=1e-9)

            v_list.append(v_feat.float().cpu())
            t_list.append(t_feat.float().cpu())
            y_list.append(labels.long().cpu())

        cached[split] = {
            "visual": torch.cat(v_list, dim=0),
            "text": torch.cat(t_list, dim=0),
            "labels": torch.cat(y_list, dim=0),
        }
        print(
            f"[CACHE] {split:5s}: visual={tuple(cached[split]['visual'].shape)}, "
            f"text={tuple(cached[split]['text'].shape)}"
        )

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cached, cache_path)
    print(f"[INFO] Feature extraction finished in {(time.perf_counter() - t0):.2f} s -> {cache_path}\n")
    return cached


# ---------------------------------------------------------------------------
# Stage 2: Ablation heads (architecture matches modules/multimodal_clf.py)
# ---------------------------------------------------------------------------
class SingleModalityHead(nn.Module):
    def __init__(self, in_dim: int, num_classes: int, dropout: float = 0.3):
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.norm(x))


class FusionHead(nn.Module):
    """Exact parameter naming match with MultimodalFusionClassifier in modules/multimodal_clf.py."""

    def __init__(self, visual_dim: int, text_dim: int, num_classes: int, dropout: float = 0.3):
        super().__init__()
        self.visual_norm = nn.LayerNorm(visual_dim)
        self.text_norm = nn.LayerNorm(text_dim)
        self.fusion_mlp = nn.Sequential(
            nn.Linear(visual_dim + text_dim, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, v_feat: torch.Tensor, t_feat: torch.Tensor, modality_dropout: float = 0.0) -> torch.Tensor:
        v_feat = self.visual_norm(v_feat)
        t_feat = self.text_norm(t_feat)

        if self.training and modality_dropout > 0.0:
            # Randomly zero one modality per sample so the fusion head learns to use both signals
            rand_u = torch.rand(v_feat.size(0), device=v_feat.device)
            drop_v = (rand_u < modality_dropout).unsqueeze(1)
            drop_t = ((rand_u >= modality_dropout) & (rand_u < 2.0 * modality_dropout)).unsqueeze(1)
            v_feat = v_feat.masked_fill(drop_v, 0.0)
            t_feat = t_feat.masked_fill(drop_t, 0.0)

        fused = torch.cat([v_feat, t_feat], dim=1)
        return self.fusion_mlp(fused)


def evaluate_head(
    model: nn.Module,
    mode: str,
    split_data: Dict[str, torch.Tensor],
    num_classes: int,
    device: str,
) -> Dict:
    model.eval()
    with torch.inference_mode():
        v = split_data["visual"].to(device)
        t = split_data["text"].to(device)
        y = split_data["labels"].numpy()

        if mode == "visual":
            logits = model(v)
        elif mode == "text":
            logits = model(t)
        else:
            logits = model(v, t, modality_dropout=0.0)

        preds = torch.argmax(logits, dim=1).cpu().numpy()

    return compute_metrics(y, preds, num_classes)


def train_experiment(
    mode: str,
    cached: Dict[str, Dict[str, torch.Tensor]],
    class_names: List[str],
    device: str,
    epochs: int = 20,
    batch_size: int = 32,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    modality_dropout: float = 0.15,
) -> Tuple[nn.Module, Dict, Dict]:
    num_classes = len(class_names)
    v_dim = cached["train"]["visual"].shape[1]
    t_dim = cached["train"]["text"].shape[1]

    if mode == "visual":
        model: nn.Module = SingleModalityHead(v_dim, num_classes).to(device)
    elif mode == "text":
        model = SingleModalityHead(t_dim, num_classes).to(device)
    else:
        model = FusionHead(v_dim, t_dim, num_classes).to(device)

    train_ds = TensorDataset(
        cached["train"]["visual"],
        cached["train"]["text"],
        cached["train"]["labels"],
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_f1 = -1.0
    best_state = None
    best_epoch = 0

    print("=" * 72)
    print(f"EXPERIMENT: {mode.upper()} | epochs={epochs}, lr={lr}, batch_size={batch_size}")
    print("=" * 72)

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        total_samples = 0

        for v_b, t_b, y_b in train_loader:
            v_b, t_b, y_b = v_b.to(device), t_b.to(device), y_b.to(device)
            optimizer.zero_grad()

            if mode == "visual":
                logits = model(v_b)
            elif mode == "text":
                logits = model(t_b)
            else:
                logits = model(v_b, t_b, modality_dropout=modality_dropout)

            loss = criterion(logits, y_b)
            loss.backward()
            optimizer.step()

            running_loss += float(loss.item()) * y_b.size(0)
            total_samples += y_b.size(0)

        scheduler.step()
        avg_loss = running_loss / max(1, total_samples)
        val_metrics = evaluate_head(model, mode, cached["val"], num_classes, device)

        if val_metrics["macro_f1"] > best_val_f1:
            best_val_f1 = val_metrics["macro_f1"]
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(
                f"Epoch {epoch:02d}/{epochs} | train_loss={avg_loss:.4f} | "
                f"val_acc={val_metrics['accuracy']:.4f} | val_macro_f1={val_metrics['macro_f1']:.4f}"
            )

    assert best_state is not None
    model.load_state_dict(best_state)
    val_final = evaluate_head(model, mode, cached["val"], num_classes, device)
    test_final = evaluate_head(model, mode, cached["test"], num_classes, device)

    print(
        f"\n[BEST @ Epoch {best_epoch}] "
        f"VAL acc={val_final['accuracy']:.4f} f1={val_final['macro_f1']:.4f} | "
        f"TEST acc={test_final['accuracy']:.4f} f1={test_final['macro_f1']:.4f}"
    )
    print("\nTest Confusion Matrix (unseen template_id=4):")
    print_confusion_matrix(test_final["confusion_matrix"], class_names)
    print()

    return model, val_final, test_final


def main() -> None:
    parser = argparse.ArgumentParser(description="Pilot 3-way ablation MLP training on cached ResNet-18 + BERTurk features.")
    parser.add_argument("--data-dir", default="data/synthetic_pilot", help="Directory containing metadata_*.jsonl and class_map.json.")
    parser.add_argument("--bert-model", default="dbmdz/bert-base-turkish-cased", help="Hugging Face BERT model name.")
    parser.add_argument("--epochs", type=int, default=20, help="Number of MLP training epochs.")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size for extraction and training.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate for AdamW.")
    parser.add_argument("--modality-dropout", type=float, default=0.15, help="Per-modality dropout probability for fusion training.")
    parser.add_argument("--rebuild-cache", action="store_true", help="Ignore existing feature cache and re-extract.")
    parser.add_argument("--save-path", default="checkpoints/fusion_mlp_pilot.pt", help="Where to save the trained fusion head.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data_dir = Path(args.data_dir)

    class_map = json.loads((data_dir / "class_map.json").read_text(encoding="utf-8"))
    class_names = [class_map[str(i)] for i in range(len(class_map))]

    cache_path = data_dir / "cached_features.pt"
    if cache_path.exists() and not args.rebuild_cache:
        print(f"[INFO] Loading cached features from {cache_path}\n")
        cached = torch.load(cache_path, map_location="cpu", weights_only=True)
    else:
        cached = extract_and_cache_features(
            data_dir=data_dir,
            bert_model_name=args.bert_model,
            cache_path=cache_path,
            device=device,
            batch_size=args.batch_size,
        )

    summary = {}
    fusion_model = None

    for mode in ("visual", "text", "fusion"):
        set_seed(args.seed)
        model, val_m, test_m = train_experiment(
            mode=mode,
            cached=cached,
            class_names=class_names,
            device=device,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            modality_dropout=args.modality_dropout,
        )
        summary[mode] = (val_m, test_m)
        if mode == "fusion":
            fusion_model = model

    # Save fusion checkpoint compatible with MultimodalClassifierWrapper
    assert fusion_model is not None
    save_path = Path(args.save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "visual_norm": fusion_model.visual_norm.state_dict(),
            "text_norm": fusion_model.text_norm.state_dict(),
            "fusion_mlp": fusion_model.fusion_mlp.state_dict(),
            "class_names": class_names,
            "bert_model_name": args.bert_model,
        },
        save_path,
    )

    print("=" * 72)
    print("ABLATION SUMMARY (Val = unseen template 3, Test = unseen template 4)")
    print("=" * 72)
    print(f"{'Model':<16} {'Val Acc':>10} {'Val F1':>10} {'Test Acc':>10} {'Test F1':>10}")
    print("-" * 60)
    for mode in ("visual", "text", "fusion"):
        val_m, test_m = summary[mode]
        print(
            f"{mode.upper():<16} {val_m['accuracy']:>10.4f} {val_m['macro_f1']:>10.4f} "
            f"{test_m['accuracy']:>10.4f} {test_m['macro_f1']:>10.4f}"
        )
    print(f"\n[DONE] Saved trained fusion head to: {save_path.resolve()}")


if __name__ == "__main__":
    main()