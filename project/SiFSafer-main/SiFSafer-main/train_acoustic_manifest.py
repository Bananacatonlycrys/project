import argparse
import csv
import json
import os
from importlib import import_module
from pathlib import Path
from shutil import copy
from typing import Dict, List, Tuple

import librosa
import numpy as np
import torch
import torch.nn as nn
from torch import Tensor
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter

from data_utils import pad, pad_random
from utils import seed_worker, set_seed


LABEL_TO_ID = {
    "spoof": 0,
    "fake": 0,
    "synthetic": 0,
    "teleantifraud": 0,
    "scam": 0,
    "bonafide": 1,
    "real": 1,
    "human": 1,
    "opendialog": 1,
    "pass": 1,
    "normal": 1,
}


class ManifestAudioDataset(Dataset):
    def __init__(self, manifest_csv: Path, train: bool, cut: int = 64600):
        self.rows = read_manifest(manifest_csv)
        self.train = train
        self.cut = cut

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        wav, _ = librosa.load(row["wav_path"], sr=16000)
        if self.train:
            wav = pad_random(wav, self.cut)
            return Tensor(wav), int(row["label_id"])
        wav = pad(wav, self.cut)
        return Tensor(wav), row["utt_id"], int(row["label_id"])


def read_manifest(path: Path) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        required = {"utt_id", "wav_path", "label"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path} missing columns: {sorted(missing)}")
        for row in reader:
            wav_path = row["wav_path"].strip()
            label = row["label"].strip().lower()
            if label not in LABEL_TO_ID:
                raise ValueError(f"Unsupported label '{label}' in {path}")
            rows.append(
                {
                    "utt_id": row["utt_id"].strip(),
                    "wav_path": wav_path,
                    "label": label,
                    "label_id": str(LABEL_TO_ID[label]),
                    "source": (row.get("source") or "").strip(),
                }
            )
    return rows


def get_model(model_config: Dict, sr_model: str, device: str):
    module = import_module("models.{}".format(model_config["architecture"]))
    model_cls = getattr(module, "Model")
    model = model_cls(model_config, sr_model, device).to(device)
    nb_params = sum(param.numel() for param in model.parameters())
    nb_trainable = sum(param.numel() for param in model.parameters() if param.requires_grad)
    print(f"[INFO] model params: total={nb_params}, trainable={nb_trainable}")
    return model


def make_loader(path: Path, batch_size: int, train: bool, seed: int):
    dataset = ManifestAudioDataset(path, train=train)
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=train,
        drop_last=train,
        pin_memory=True,
        worker_init_fn=seed_worker if train else None,
        generator=generator if train else None,
    )


def train_epoch(loader, model, optimizer, device: str, class_weights: Tuple[float, float]):
    model.train()
    criterion = nn.CrossEntropyLoss(weight=torch.FloatTensor(class_weights).to(device))
    total_loss = 0.0
    total = 0
    for batch_x, batch_y in loader:
        batch_size = batch_x.size(0)
        batch_x = batch_x.to(device)
        batch_y = batch_y.view(-1).long().to(device)
        batch_out = model(batch_x, torch.LongTensor([16000 * 4] * batch_size).to(device))
        loss = criterion(batch_out, batch_y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += float(loss.item()) * batch_size
        total += batch_size
    return total_loss / max(total, 1)


def evaluate(loader, model, device: str, output_scores: Path):
    model.eval()
    y_true: List[int] = []
    spoof_scores: List[float] = []
    rows: List[Tuple[str, int, float, float]] = []
    with torch.no_grad():
        for batch_x, utt_ids, labels in loader:
            batch_size = batch_x.size(0)
            batch_x = batch_x.to(device)
            out = model(batch_x, torch.LongTensor([16000 * 4] * batch_size).to(device))
            bona = out[:, 1].detach().cpu().numpy().astype(float)
            spoof = 1.0 - bona
            labels_np = labels.numpy().astype(int)
            for utt_id, label, bona_score, spoof_score in zip(utt_ids, labels_np, bona, spoof):
                y_true.append(int(label))
                spoof_scores.append(float(spoof_score))
                rows.append((str(utt_id), int(label), float(bona_score), float(spoof_score)))

    output_scores.parent.mkdir(parents=True, exist_ok=True)
    with output_scores.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["utt_id", "label_id", "bonafide_score", "spoof_score"])
        writer.writerows(rows)

    metrics = binary_metrics(np.array(y_true), np.array(spoof_scores))
    return metrics


def binary_metrics(y_true: np.ndarray, spoof_scores: np.ndarray) -> Dict[str, float]:
                                                          
    y_spoof = 1 - y_true
    pred_spoof = (spoof_scores >= 0.5).astype(int)
    acc = float((pred_spoof == y_spoof).mean()) if len(y_true) else 0.0
    eer = compute_eer(y_spoof, spoof_scores)
    spoof_recall = float(((pred_spoof == 1) & (y_spoof == 1)).sum() / max((y_spoof == 1).sum(), 1))
    real_fpr = float(((pred_spoof == 1) & (y_spoof == 0)).sum() / max((y_spoof == 0).sum(), 1))
    return {"accuracy": acc, "eer": eer, "spoof_recall": spoof_recall, "real_fpr": real_fpr}


def compute_eer(y_spoof: np.ndarray, scores: np.ndarray) -> float:
    if len(np.unique(y_spoof)) < 2:
        return 0.0
    thresholds = np.unique(scores)
    best = 1.0
    for th in thresholds:
        pred = (scores >= th).astype(int)
        fpr = ((pred == 1) & (y_spoof == 0)).sum() / max((y_spoof == 0).sum(), 1)
        fnr = ((pred == 0) & (y_spoof == 1)).sum() / max((y_spoof == 1).sum(), 1)
        if abs(fpr - fnr) < best:
            best = abs(fpr - fnr)
            eer = (fpr + fnr) / 2.0
    return float(eer)


def main() -> None:
    parser = argparse.ArgumentParser("Train SiFSafer acoustic branch from generic manifest CSVs.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--sr_model", required=True)
    parser.add_argument("--train_manifest", required=True)
    parser.add_argument("--dev_manifest", required=True)
    parser.add_argument("--eval_manifest", default=None)
    parser.add_argument("--output_dir", default="./exp_result")
    parser.add_argument("--comment", default="tele_opendialog_acoustic")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--class_weight_spoof", type=float, default=0.5)
    parser.add_argument("--class_weight_bonafide", type=float, default=0.5)
    parser.add_argument("--save_every_epoch", action="store_true")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = json.load(f)
    optim_config = config["optim_config"]
    set_seed(args.seed, config)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        raise RuntimeError("GPU is required for SiFSafer acoustic training.")

    tag = (
        f"manifest_{Path(args.config).stem}_ep{config['num_epochs']}_bs{config['batch_size']}"
        f"_{args.sr_model}_{args.comment}"
    )
    exp_dir = Path(args.output_dir) / tag
    weight_dir = exp_dir / "weights"
    metric_dir = exp_dir / "metrics"
    weight_dir.mkdir(parents=True, exist_ok=True)
    metric_dir.mkdir(parents=True, exist_ok=True)
    copy(args.config, exp_dir / "config.conf")

    writer = SummaryWriter(exp_dir)
    model = get_model(config["model_config"], args.sr_model, device)
    train_loader = make_loader(Path(args.train_manifest), config["batch_size"], True, args.seed)
    dev_loader = make_loader(Path(args.dev_manifest), config["batch_size"], False, args.seed)
    eval_loader = make_loader(Path(args.eval_manifest), config["batch_size"], False, args.seed) if args.eval_manifest else None

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=optim_config["lr"],
        weight_decay=optim_config["weight_decay"],
    )

    best_dev_eer = 1.0
    best_dev_acc = 0.0
    log_path = exp_dir / "metric_log.jsonl"
    for epoch in range(int(config["num_epochs"])):
        print(f"[INFO] start epoch {epoch:03d}")
        if epoch == int(config.get("lora_end_epoch", -1)) and hasattr(model, "upstream_model_tuning"):
            for param in model.upstream_model_tuning.parameters():
                param.requires_grad = False
            print("[INFO] LoRA tuning frozen.")

        loss = train_epoch(
            train_loader,
            model,
            optimizer,
            device,
            (args.class_weight_spoof, args.class_weight_bonafide),
        )
        dev_metrics = evaluate(dev_loader, model, device, metric_dir / f"dev_scores_epoch{epoch:03d}.csv")
        writer.add_scalar("loss", loss, epoch)
        writer.add_scalar("dev_accuracy", dev_metrics["accuracy"], epoch)
        writer.add_scalar("dev_eer", dev_metrics["eer"], epoch)

        record = {"epoch": epoch, "loss": loss, "dev": dev_metrics}
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"[METRIC] epoch={epoch:03d} loss={loss:.6f} dev={dev_metrics}")

        if args.save_every_epoch:
            torch.save(model.state_dict(), weight_dir / f"epoch_{epoch:03d}.pth")
        if dev_metrics["eer"] <= best_dev_eer or dev_metrics["accuracy"] >= best_dev_acc:
            best_dev_eer = min(best_dev_eer, dev_metrics["eer"])
            best_dev_acc = max(best_dev_acc, dev_metrics["accuracy"])
            torch.save(model.state_dict(), weight_dir / "best.pth")
            print(f"[INFO] saved best checkpoint: {weight_dir / 'best.pth'}")

    if eval_loader is not None:
        eval_metrics = evaluate(eval_loader, model, device, metric_dir / "eval_scores_final.csv")
        with (exp_dir / "eval_metrics.json").open("w", encoding="utf-8") as f:
            json.dump(eval_metrics, f, ensure_ascii=False, indent=2)
        print(f"[METRIC] final eval={eval_metrics}")

    torch.save(model.state_dict(), weight_dir / "last.pth")
    writer.close()
    print(f"[DONE] experiment dir: {exp_dir}")


if __name__ == "__main__":
    main()
