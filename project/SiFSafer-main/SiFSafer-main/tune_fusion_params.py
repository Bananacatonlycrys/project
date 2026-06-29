import argparse
import csv
import json
from pathlib import Path


def map_gt_to_warning_pass(gt: str):
    x = (gt or "").strip().lower()
    if x in {"normal", "promotion", "bonafide", "pass"}:
        return "pass"
    if x in {"scam", "spoof", "warning"}:
        return "warning"
    return None


def map_nlp_label_to_prior(label: str):
    return {"normal": 0.0, "promotion": 0.5, "scam": 1.0}.get((label or "").strip().lower(), 0.0)


def load_rows(csv_path: Path):
    rows = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            gt = map_gt_to_warning_pass(r.get("gt_label", ""))
            if gt is None:
                continue
            acoustic_spoof = float(r["acoustic_spoof"])
            nlp_prior = map_nlp_label_to_prior(r.get("nlp_label", ""))
            nlp_risk = float(r.get("nlp_risk_score", 0.0))
            inducement_action_request = int(float(r.get("inducement_action_request", 0)))
            money_mentioned = int(float(r.get("money_mentioned", 0)))
            pii_request = int(float(r.get("pii_request", 0)))
            struct_score = 0.45 * inducement_action_request + 0.25 * money_mentioned + 0.30 * pii_request
            nlp_spoof = 0.75 * (0.5 * nlp_prior + 0.5 * nlp_risk) + 0.25 * struct_score
            rows.append(
                {
                    "gt": gt,
                    "acoustic_spoof": acoustic_spoof,
                    "nlp_spoof": nlp_spoof,
                    "nlp_strong_evidence": int(float(r.get("nlp_strong_evidence", 0))),
                }
            )
    if not rows:
        raise ValueError("No valid rows with gt_label found.")
    return rows


def evaluate(rows, alpha: float, beta: float, threshold: float, threshold_strong: float = None, threshold_weak: float = None):
    correct = 0
    normal_total = 0
    normal_fp = 0
    scam_total = 0
    scam_tp = 0
    for r in rows:
        fused = alpha * r["acoustic_spoof"] + beta * r["nlp_spoof"]
        th = threshold
        if threshold_strong is not None and threshold_weak is not None:
            th = threshold_strong if r["nlp_strong_evidence"] == 1 else threshold_weak
        pred = "warning" if fused >= th else "pass"
        if pred == r["gt"]:
            correct += 1
        if r["gt"] == "pass":
            normal_total += 1
            if pred == "warning":
                normal_fp += 1
        elif r["gt"] == "warning":
            scam_total += 1
            if pred == "warning":
                scam_tp += 1
    acc = correct / len(rows)
    normal_fpr = (normal_fp / normal_total) if normal_total else 0.0
    scam_recall = (scam_tp / scam_total) if scam_total else 0.0
    return acc, correct, len(rows), normal_fpr, scam_recall


def main():
    parser = argparse.ArgumentParser("Grid-search fusion params on dev CSV")
    parser.add_argument("--dev_csv", type=str, required=True, help="CSV output from joint_detect_nlp.py on dev set")
    parser.add_argument("--output_json", type=str, required=True, help="best params json")
    parser.add_argument("--alpha_step", type=float, default=0.05)
    parser.add_argument("--th_min", type=float, default=0.2)
    parser.add_argument("--th_max", type=float, default=0.8)
    parser.add_argument("--th_step", type=float, default=0.01)
    parser.add_argument("--enable_dual_threshold", action="store_true")
    parser.add_argument("--th_strong_min", type=float, default=0.45)
    parser.add_argument("--th_strong_max", type=float, default=0.60)
    parser.add_argument("--th_weak_min", type=float, default=0.50)
    parser.add_argument("--th_weak_max", type=float, default=0.70)
    parser.add_argument("--max_normal_fpr", type=float, default=0.45)
    parser.add_argument("--min_scam_recall", type=float, default=0.90)
    args = parser.parse_args()

    rows = load_rows(Path(args.dev_csv))

    best = None
    best_any = None
    alpha = 0.0
    while alpha <= 1.0000001:
        beta = 1.0 - alpha
        if args.enable_dual_threshold:
            ths = args.th_strong_min
            while ths <= args.th_strong_max + 1e-9:
                thw = args.th_weak_min
                while thw <= args.th_weak_max + 1e-9:
                    if thw < ths:
                        thw += args.th_step
                        continue
                    acc, c, n, fpr, rec = evaluate(rows, alpha, beta, threshold=0.5, threshold_strong=ths, threshold_weak=thw)
                    key_any = (acc, rec, -fpr, c, alpha, beta, ths, thw)
                    if best_any is None or key_any > best_any:
                        best_any = key_any
                    if fpr <= args.max_normal_fpr and rec >= args.min_scam_recall:
                        key = (acc, rec, -fpr, c, alpha, beta, ths, thw)
                        if best is None or key > best:
                            best = key
                    thw += args.th_step
                ths += args.th_step
        else:
            th = args.th_min
            while th <= args.th_max + 1e-9:
                acc, c, n, fpr, rec = evaluate(rows, alpha, beta, th)
                key_any = (acc, rec, -fpr, c, alpha, beta, th)
                if best_any is None or key_any > best_any:
                    best_any = key_any
                if fpr <= args.max_normal_fpr and rec >= args.min_scam_recall:
                    key = (acc, rec, -fpr, c, alpha, beta, th)
                    if best is None or key > best:
                        best = key
                th += args.th_step
        alpha += args.alpha_step

    chosen = best if best is not None else best_any
    if args.enable_dual_threshold:
        acc, rec, neg_fpr, c, alpha, beta, ths, thw = chosen
        _, _, n, fpr, rec2 = evaluate(rows, alpha, beta, threshold=0.5, threshold_strong=ths, threshold_weak=thw)
        out = {
            "alpha": round(alpha, 6),
            "beta": round(beta, 6),
            "threshold_strong": round(ths, 6),
            "threshold_weak": round(thw, 6),
            "dev_accuracy": round(acc, 6),
            "dev_normal_fpr": round(fpr, 6),
            "dev_scam_recall": round(rec2, 6),
            "dev_correct": int(c),
            "dev_total": int(n),
            "constraint_satisfied": bool(best is not None),
        }
    else:
        acc, rec, neg_fpr, c, alpha, beta, th = chosen
        _, _, n, fpr, rec2 = evaluate(rows, alpha, beta, threshold=th)
        out = {
            "alpha": round(alpha, 6),
            "beta": round(beta, 6),
            "threshold": round(th, 6),
            "dev_accuracy": round(acc, 6),
            "dev_normal_fpr": round(fpr, 6),
            "dev_scam_recall": round(rec2, 6),
            "dev_correct": int(c),
            "dev_total": int(n),
            "constraint_satisfied": bool(best is not None),
        }
    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print(f"[DONE] best params saved to {out_path}")
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
