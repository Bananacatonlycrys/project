import argparse
import csv
import json
from pathlib import Path


def extract_audio_url(item):
    for msg in item.get("prompt", []):
        content = msg.get("content")
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "audio":
                    return part.get("audio_url")
    return None


def main():
    parser = argparse.ArgumentParser("Build TeleAntiFraud binary-classification manifest")
    parser.add_argument("--dataset_root", required=True, help="Root containing audio/ and binary_classification/")
    parser.add_argument("--label_root", default=None, help="Optional root containing binary_classification/")
    parser.add_argument("--output_csv", required=True)
    parser.add_argument("--server_dataset_root", default=None, help="Optional path prefix used in output wav paths")
    args = parser.parse_args()

    local_root = Path(args.dataset_root)
    label_root = Path(args.label_root) if args.label_root else local_root
    output_root = Path(args.server_dataset_root) if args.server_dataset_root else local_root
    rows = []
    for split in ["train", "test"]:
        json_path = label_root / "binary_classification" / f"{split}.json"
        data = json.loads(json_path.read_text(encoding="utf-8"))
        for idx, item in enumerate(data):
            audio_url = extract_audio_url(item)
            if not audio_url:
                continue
            label = item.get("answer", "").strip().lower()
            if label == "fraud":
                gt_label = "scam"
            elif label == "normal":
                gt_label = "normal"
            else:
                continue
            wav_path = output_root / audio_url
            local_wav_path = local_root / audio_url
            if not local_wav_path.exists():
                continue
            utt_id = f"{split}_{idx:05d}_{Path(audio_url).stem}"
            rows.append(
                {
                    "utt_id": utt_id,
                    "acoustic_wav_path": str(wav_path),
                    "nlp_wav_path": str(wav_path),
                    "gt_label": gt_label,
                    "split": split,
                    "source_audio_url": audio_url,
                }
            )

    out = Path(args.output_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "utt_id",
                "acoustic_wav_path",
                "nlp_wav_path",
                "gt_label",
                "split",
                "source_audio_url",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)
    print(f"[DONE] wrote {len(rows)} rows to {out}")


if __name__ == "__main__":
    main()
