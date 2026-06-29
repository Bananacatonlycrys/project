import argparse
import json
from collections import Counter

import pandas as pd

from joint_detect_nlp import load_llm_8bit, llm_text_classify


def semantic_pass(gt, pred):
    gt = str(gt).lower()
    pred = str(pred).lower()
    if gt == "scam":
        return pred == "scam"
    if gt == "normal":
        return pred in {"normal", "promotion"}
    return gt == pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_csv", required=True)
    ap.add_argument("--output_csv", required=True)
    ap.add_argument("--llm_model", required=True)
    ap.add_argument("--llm_load_mode", default="8bit", choices=["auto", "8bit", "4bit", "fp16"])
    ap.add_argument("--text_col", default="transcript")
    ap.add_argument("--gt_col", default="gt_label")
    ap.add_argument("--max_samples", type=int, default=0)
    ap.add_argument("--enable_schema_retry", action="store_true")
    args = ap.parse_args()

    df = pd.read_csv(args.input_csv)
    if args.max_samples and args.max_samples > 0:
        df = df.head(args.max_samples).copy()

    tokenizer, model = load_llm_8bit(args.llm_model, args.llm_load_mode)
    rows = []
    for idx, row in df.iterrows():
        text = str(row.get(args.text_col, ""))
        ret = llm_text_classify(
            tokenizer,
            model,
            text,
            enable_schema_retry=args.enable_schema_retry,
        )
        if len(ret) == 8:
            label, risk, reason, strong, action, money, pii, schema_ok = ret
        else:
            label, risk, reason, action, money, pii, schema_ok = ret
            strong = 1 if label == "scam" else 0
        out = row.to_dict()
        out.update({
            "nlp_label_new": label,
            "nlp_risk_score_new": risk,
            "nlp_reason_new": reason,
            "nlp_strong_evidence_new": strong,
            "inducement_action_request_new": action,
            "money_mentioned_new": money,
            "pii_request_new": pii,
            "llm_schema_ok_new": schema_ok,
        })
        rows.append(out)
        if (len(rows) % 20) == 0:
            print(f"[INFO] processed {len(rows)}/{len(df)}", flush=True)

    res = pd.DataFrame(rows)
    gt = res[args.gt_col].astype(str).str.lower()
    pred = res["nlp_label_new"].astype(str).str.lower()
    mapped_correct = [semantic_pass(g, p) for g, p in zip(gt, pred)]
    res["semantic_mapped_correct"] = mapped_correct
    res.to_csv(args.output_csv, index=False)

    scam = gt.eq("scam")
    normal = gt.eq("normal")
    pred_scam = pred.eq("scam")
    metrics = {
        "rows": int(len(res)),
        "gt": dict(Counter(gt)),
        "pred": dict(Counter(pred)),
        "schema_ok": dict(Counter(res["llm_schema_ok_new"].astype(str))),
        "mapped_acc": float(pd.Series(mapped_correct).mean()),
        "scam_recall": float(pred[scam].eq("scam").mean()) if scam.any() else None,
        "scam_precision": float(gt[pred_scam].eq("scam").mean()) if pred_scam.any() else None,
        "normal_to_scam_fpr": float(pred[normal].eq("scam").mean()) if normal.any() else None,
        "normal_accepted_rate": float(pred[normal].isin(["normal", "promotion"]).mean()) if normal.any() else None,
    }
    print("[DONE] saved:", args.output_csv)
    print("[METRIC]", json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
