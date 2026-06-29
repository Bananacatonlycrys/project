import argparse
import json
from pathlib import Path
from typing import Dict, Tuple

import joblib
import numpy as np
import pandas as pd

from apply_fix20_guard import apply_guard
from fix20_meta_classifier import NUM_COLS, prepare


def target_decision(gt_label: str) -> str:
    gt = str(gt_label)
    if gt in {"scam", "spoof", "warning", "0"}:
        return "warning"
    return "pass"


def metric_block(df: pd.DataFrame, pred_col: str) -> Dict[str, float]:
    target = df["gt_label"].map(target_decision)
    pred = df[pred_col].astype(str)
    normal = target == "pass"
    scam = target == "warning"
    return {
        "accuracy": round(float((pred == target).mean()), 6),
        "normal_fpr": round(float(((pred == "warning") & normal).sum() / max(int(normal.sum()), 1)), 6),
        "scam_recall": round(float(((pred == "warning") & scam).sum() / max(int(scam.sum()), 1)), 6),
        "pass_count": int((pred == "pass").sum()),
        "warning_count": int((pred == "warning").sum()),
        "total": int(len(df)),
    }


def tune_threshold(scores: np.ndarray, y: np.ndarray) -> float:
    best_key: Tuple[float, float, float] | None = None
    best_th = 0.5
    for th in np.unique(np.quantile(scores, np.linspace(0.001, 0.999, 500))):
        pred = (scores >= th).astype(int)
        acc = float((pred == y).mean())
        normal = y == 0
        scam = y == 1
        fpr = float(((pred == 1) & normal).sum() / max(int(normal.sum()), 1))
        rec = float(((pred == 1) & scam).sum() / max(int(scam.sum()), 1))
        key = (acc, rec, -fpr)
        if best_key is None or key > best_key:
            best_key = key
            best_th = float(th)
    return best_th


def add_score_baselines(tele: pd.DataFrame, zh: pd.DataFrame) -> Dict[str, float]:
    tuned = {}
    train = tele[tele["utt_id"].astype(str).str.startswith("train_")].copy()
    train_y = (train["gt_label"] == "scam").astype(int).to_numpy()

    acoustic_th = tune_threshold(pd.to_numeric(train["acoustic_spoof"], errors="coerce").fillna(0).to_numpy(), train_y)
    tuned["acoustic_threshold"] = acoustic_th

    for df in [tele, zh]:
        df["exp_acoustic_only"] = np.where(
            pd.to_numeric(df["acoustic_spoof"], errors="coerce").fillna(0) >= acoustic_th,
            "warning",
            "pass",
        )

    prior_map = {"normal": 0.0, "promotion": 0.5, "scam": 1.0}
    for df in [tele, zh, train]:
        df["exp_nlp_prior"] = df["nlp_label"].map(prior_map).fillna(0.0)
        df["exp_nlp_spoof"] = 0.5 * df["exp_nlp_prior"] + 0.5 * pd.to_numeric(
            df["nlp_risk_score"], errors="coerce"
        ).fillna(0.0)

    nlp_th = tune_threshold(train["exp_nlp_spoof"].to_numpy(), train_y)
    tuned["nlp_threshold"] = nlp_th
    for df in [tele, zh]:
        df["exp_nlp_only"] = np.where(df["exp_nlp_spoof"] >= nlp_th, "warning", "pass")

    return tuned


def apply_fix20_variants(
    df: pd.DataFrame,
    bundle: dict,
    trusted_patterns: str,
) -> pd.DataFrame:
    out = apply_guard(
        df,
        bundle,
        source_col="fix18_decision",
        enable_sanity_gate=True,
        sanity_base_col="fix20_meta_decision",
        acoustic_low=0.477,
        acoustic_high=0.503,
        meta_score_max=0.045,
        trusted_real_source_patterns=trusted_patterns,
    )
    out["exp_fix20_meta"] = out["fix20_meta_decision"]
    out["exp_fix21_sanity"] = out["fix21_sanity_decision"]
    out["exp_fix22_final"] = out["fix22_final_decision"]
    return out


def apply_no_struct_fix20(df: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    ablated = df.copy()
    for col in [
        "nlp_strong_evidence",
        "inducement_action_request",
        "money_mentioned",
        "pii_request",
        "fix18_kw_benign",
        "fix18_struct_action",
        "fix18_struct_risk",
    ]:
        if col in ablated.columns:
            ablated[col] = 0
    prepared = prepare(ablated)
    scores = bundle["model"].decision_function(prepared)
    threshold = float(bundle.get("threshold", 0.0))
    return pd.Series(np.where(scores >= threshold, "warning", "pass"), index=df.index)


def summarize_pair(tele: pd.DataFrame, zh: pd.DataFrame, variants: Dict[str, str]) -> pd.DataFrame:
    rows = []
    for name, col in variants.items():
        tm = metric_block(tele, col)
        zm = metric_block(zh, col)
        rows.append(
            {
                "method": name,
                "tele_accuracy": tm["accuracy"],
                "tele_normal_fpr": tm["normal_fpr"],
                "tele_scam_recall": tm["scam_recall"],
                "tele_warning": tm["warning_count"],
                "zh_accuracy_pass_rate": zm["accuracy"],
                "zh_warning": zm["warning_count"],
                "zh_total": zm["total"],
            }
        )
    return pd.DataFrame(rows)


def markdown_table(df: pd.DataFrame) -> str:
    headers = [str(c) for c in df.columns]
    rows = []
    rows.append("| " + " | ".join(headers) + " |")
    rows.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for _, row in df.iterrows():
        rows.append("| " + " | ".join(str(row[c]) for c in df.columns) + " |")
    return "\n".join(rows)


def write_markdown(summary: pd.DataFrame, ablation: pd.DataFrame, out_md: Path, tuned: Dict[str, float]) -> None:
    lines = [
        "# TeleAntiFraud + zh_27 Experiments",
        "",
        "Datasets: TeleAntiFraud full 4400 and zh_27 processed full CSV.",
        "",
        "Tuned thresholds:",
        f"- acoustic_threshold: `{tuned['acoustic_threshold']:.6f}`",
        f"- nlp_threshold: `{tuned['nlp_threshold']:.6f}`",
        "",
        "## Main Comparison",
        "",
        markdown_table(summary),
        "",
        "## Ablation",
        "",
        markdown_table(ablation),
        "",
    ]
    out_md.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser("Run comparison and ablation experiments on TeleAntiFraud and zh_27")
    parser.add_argument("--tele_csv", default="E:/lw/joint_detection_tele_binary_4400_fix19_base.csv")
    parser.add_argument("--zh_csv", default="E:/lw/joint_detection_zh27_full_current.csv")
    parser.add_argument("--fix20_model", default="E:/lw/fix20_meta_model.joblib")
    parser.add_argument("--trusted_real_source_patterns", default="zh27_full,ximalaya,youtube")
    parser.add_argument("--out_dir", default="E:/lw/experiments_tele_zh")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tele = pd.read_csv(args.tele_csv)
    zh = pd.read_csv(args.zh_csv)
    tuned = add_score_baselines(tele, zh)

    bundle = joblib.load(args.fix20_model)
    tele = apply_fix20_variants(tele, bundle, args.trusted_real_source_patterns)
    zh = apply_fix20_variants(zh, bundle, args.trusted_real_source_patterns)

    tele["exp_naive_fusion"] = tele["decision"]
    zh["exp_naive_fusion"] = zh["decision"]
    tele["exp_fix18"] = tele["fix18_decision"]
    zh["exp_fix18"] = zh["fix18_decision"]
    tele["exp_fix20_no_struct"] = apply_no_struct_fix20(tele, bundle)
    zh["exp_fix20_no_struct"] = apply_no_struct_fix20(zh, bundle)

    main_variants = {
        "Acoustic-only": "exp_acoustic_only",
        "NLP-only": "exp_nlp_only",
        "Naive fusion": "exp_naive_fusion",
        "fix18 boundary": "exp_fix18",
        "fix20 meta": "exp_fix20_meta",
        "fix21 sanity": "exp_fix21_sanity",
        "fix22 final": "exp_fix22_final",
    }
    ablation_variants = {
        "Full fix22": "exp_fix22_final",
        "w/o trusted source gate": "exp_fix21_sanity",
        "w/o sanity gate": "exp_fix20_meta",
        "w/o fix20 meta": "exp_fix18",
        "w/o structured fix20 features": "exp_fix20_no_struct",
        "w/o NLP branch": "exp_acoustic_only",
    }

    summary = summarize_pair(tele, zh, main_variants)
    ablation = summarize_pair(tele, zh, ablation_variants)

    tele.to_csv(out_dir / "tele_experiment_predictions.csv", index=False)
    zh.to_csv(out_dir / "zh27_experiment_predictions.csv", index=False)
    summary.to_csv(out_dir / "main_comparison.csv", index=False)
    ablation.to_csv(out_dir / "ablation.csv", index=False)
    (out_dir / "metrics.json").write_text(
        json.dumps(
            {
                "inputs": {
                    "tele_csv": args.tele_csv,
                    "zh_csv": args.zh_csv,
                    "fix20_model": args.fix20_model,
                    "trusted_real_source_patterns": args.trusted_real_source_patterns,
                },
                "tuned": tuned,
                "main_comparison": summary.to_dict(orient="records"),
                "ablation": ablation.to_dict(orient="records"),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    write_markdown(summary, ablation, out_dir / "experiment_report.md", tuned)
    print(summary.to_string(index=False))
    print()
    print(ablation.to_string(index=False))
    print(f"[DONE] saved outputs to {out_dir}")


if __name__ == "__main__":
    main()
