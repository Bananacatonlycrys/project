import argparse
import csv
from pathlib import Path


def find_audio_files(root: Path):
    exts = {".wav", ".flac", ".mp3", ".m4a"}
    files = [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in exts]
    return sorted(files)


def infer_label_from_path(p: Path):
    s = str(p).lower()
    if any(x in s for x in ["normal", "bonafide", "human", "ham"]):
        return "normal"
    if any(x in s for x in ["promo", "promotion", "ad", "market"]):
        return "promotion"
    if any(x in s for x in ["fraud", "scam", "spam", "spoof"]):
        return "scam"
    return ""


def main():
    parser = argparse.ArgumentParser("Build generic manifest CSV for joint detector")
    parser.add_argument("--dataset_root", type=str, required=True)
    parser.add_argument("--output_csv", type=str, required=True)
    parser.add_argument("--nlp_root", type=str, default=None, help="if omitted, same as dataset_root")
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root).resolve()
    nlp_root = Path(args.nlp_root).resolve() if args.nlp_root else dataset_root

    acoustic_files = find_audio_files(dataset_root)
    rows = []
    for p in acoustic_files:
        rel = p.relative_to(dataset_root)
        nlp_p = (nlp_root / rel)
        utt_id = p.stem
        gt_label = infer_label_from_path(p)
        rows.append({
            "utt_id": utt_id,
            "acoustic_wav_path": str(p),
            "nlp_wav_path": str(nlp_p if nlp_p.exists() else p),
            "gt_label": gt_label,
        })

    out = Path(args.output_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["utt_id", "acoustic_wav_path", "nlp_wav_path", "gt_label"]
        )
        writer.writeheader()
        writer.writerows(rows)
    print(f"[DONE] {len(rows)} rows -> {out}")


if __name__ == "__main__":
    main()

