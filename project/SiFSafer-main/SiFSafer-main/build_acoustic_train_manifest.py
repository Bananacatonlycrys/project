import argparse
import csv
import random
from pathlib import Path
from typing import Dict, Iterable, List


AUDIO_EXTS = {".wav", ".flac", ".mp3", ".m4a", ".ogg"}


def iter_audio_files(root: Path) -> Iterable[Path]:
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in AUDIO_EXTS:
            yield path


def read_joint_manifest(path: Path, label: str, source: str) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        path_col = "acoustic_wav_path" if "acoustic_wav_path" in (reader.fieldnames or []) else "wav_path"
        for idx, row in enumerate(reader):
            wav_path = (row.get(path_col) or "").strip()
            if not wav_path:
                continue
            utt_id = (row.get("utt_id") or f"{source}_{idx:08d}").strip()
            rows.append({"utt_id": utt_id, "wav_path": wav_path, "label": label, "source": source})
    return rows


def read_audio_root(root: Path, label: str, source: str) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    for idx, path in enumerate(iter_audio_files(root)):
        try:
            rel_stem = path.relative_to(root).with_suffix("").as_posix().replace("/", "_")
        except ValueError:
            rel_stem = path.stem
        rows.append(
            {
                "utt_id": f"{source}_{idx:08d}_{rel_stem}",
                "wav_path": str(path),
                "label": label,
                "source": source,
            }
        )
    return rows


def write_csv(path: Path, rows: List[Dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["utt_id", "wav_path", "label", "source"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"[DONE] {len(rows)} rows -> {path}")


def split_rows(rows: List[Dict[str, str]], dev_ratio: float, eval_ratio: float, seed: int):
    rng = random.Random(seed)
    by_label: Dict[str, List[Dict[str, str]]] = {}
    for row in rows:
        by_label.setdefault(row["label"], []).append(row)

    train_rows: List[Dict[str, str]] = []
    dev_rows: List[Dict[str, str]] = []
    eval_rows: List[Dict[str, str]] = []
    for label, label_rows in by_label.items():
        rng.shuffle(label_rows)
        n = len(label_rows)
        n_eval = int(round(n * eval_ratio))
        n_dev = int(round(n * dev_ratio))
        eval_rows.extend(label_rows[:n_eval])
        dev_rows.extend(label_rows[n_eval:n_eval + n_dev])
        train_rows.extend(label_rows[n_eval + n_dev:])

    rng.shuffle(train_rows)
    rng.shuffle(dev_rows)
    rng.shuffle(eval_rows)
    return train_rows, dev_rows, eval_rows


def main() -> None:
    parser = argparse.ArgumentParser(
        "Build acoustic branch manifests from TeleAntiFraud-28k synthetic audio and OpenDialog real audio."
    )
    parser.add_argument("--tele_manifest", type=str, default=None, help="Existing TeleAntiFraud joint manifest CSV.")
    parser.add_argument("--tele_root", type=str, default=None, help="TeleAntiFraud audio root to scan when no manifest is given.")
    parser.add_argument("--opendialog_manifest", type=str, default=None, help="Existing OpenDialog/zh_27 manifest CSV.")
    parser.add_argument("--opendialog_root", type=str, default=None, help="OpenDialog audio root to scan when no manifest is given.")
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--dev_ratio", type=float, default=0.1)
    parser.add_argument("--eval_ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--max_per_class", type=int, default=0, help="Optional cap for quick experiments; 0 means all.")
    args = parser.parse_args()

    rows: List[Dict[str, str]] = []
    if args.tele_manifest:
        rows.extend(read_joint_manifest(Path(args.tele_manifest), label="spoof", source="TeleAntiFraud"))
    elif args.tele_root:
        rows.extend(read_audio_root(Path(args.tele_root), label="spoof", source="TeleAntiFraud"))
    else:
        raise ValueError("Provide --tele_manifest or --tele_root.")

    if args.opendialog_manifest:
        rows.extend(read_joint_manifest(Path(args.opendialog_manifest), label="bonafide", source="OpenDialog"))
    elif args.opendialog_root:
        rows.extend(read_audio_root(Path(args.opendialog_root), label="bonafide", source="OpenDialog"))
    else:
        raise ValueError("Provide --opendialog_manifest or --opendialog_root.")

    if args.max_per_class > 0:
        rng = random.Random(args.seed)
        capped: List[Dict[str, str]] = []
        for label in ["bonafide", "spoof"]:
            label_rows = [r for r in rows if r["label"] == label]
            rng.shuffle(label_rows)
            capped.extend(label_rows[: args.max_per_class])
        rows = capped

    train_rows, dev_rows, eval_rows = split_rows(rows, args.dev_ratio, args.eval_ratio, args.seed)
    out_dir = Path(args.out_dir)
    write_csv(out_dir / "acoustic_train.csv", train_rows)
    write_csv(out_dir / "acoustic_dev.csv", dev_rows)
    write_csv(out_dir / "acoustic_eval.csv", eval_rows)

    counts: Dict[str, int] = {}
    for row in rows:
        counts[row["label"]] = counts.get(row["label"], 0) + 1
    print(f"[INFO] label counts: {counts}")


if __name__ == "__main__":
    main()
