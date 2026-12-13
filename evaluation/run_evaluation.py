"""Train/compare models and write results/results.md.   Usage: python evaluation/run_evaluation.py"""
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from modules import pipeline as P, explain as X, insights as I

def main():
    path = P.find_dataset()
    if path is None:
        sys.exit("No CSV found in data/raw/. See data/raw/README.txt")
    df = pd.read_csv(path)
    L = ["# StaySignal evaluation results", "",
         f"Dataset: {path.name}, {len(df)} rows. Stratified 80/20 split, 5-fold CV on the training part only.",
         "Model selection uses CV PR-AUC (never the test set). Test metrics are computed once.",
         "Indicative only: one public dataset, one split, untuned models.", ""]
    for excl in (True, False):
        r = P.run_pipeline(df, exclude_protected=excl)
        title = "Protected attributes EXCLUDED from features (default)" if excl else "Protected attributes INCLUDED (comparison only)"
        L += [f"## {title}", "", f"Attrition base rate: {r['base_rate']:.1%} (a no-skill model has PR-AUC about this value). "
              f"Test set: {len(r['yte'])} employees, {r['n_test_pos']} leavers.", "",
              r["table"].round(3).to_markdown(index=False), "",
              f"Selected model (by CV PR-AUC): **{r['selected']}**. Decision threshold {r['threshold']:.2f} "
              "(max F1 on out-of-fold training predictions).",
              f"Bootstrap 95% CI on test ROC-AUC: {r['roc_ci'][0]:.2f} to {r['roc_ci'][1]:.2f}; "
              f"test PR-AUC: {r['pr_ci'][0]:.2f} to {r['pr_ci'][1]:.2f}. Wide intervals = small test set.", ""]
        tn, fp, fn, tp = r["confusion"].ravel()
        L += [f"Confusion matrix at that threshold: TP={tp}, FP={fp}, FN={fn}, TN={tn}.", ""]
        if excl:
            L += ["### Risk band validation (illustrative cut points 0.20 / 0.40)", "",
                  I.band_validation(r["yte"], r["p_te"]).round(3).to_markdown(index=False), "",
                  "If higher bands do not show higher observed attrition, the bands are not meaningful.", ""]
            sv = X.shap_by_column(r)
            imp = X.global_importance(sv).head(10)
            L += ["### Top 10 factors by mean |SHAP| (associations learned by the model, not causes)", "",
                  imp.round(4).rename("mean |SHAP|").to_frame().to_markdown(), ""]
            L += ["### Performance by group (selected model, test set)", ""]
            Xte_all = I.add_bands(r["Xte"])
            for col in [c for c in ("Gender", "AgeBand", "MaritalStatus") if c in Xte_all.columns]:
                L += [f"**{col}**", "", I.fairness_table(Xte_all, r["yte"], r["p_te"], r["threshold"], col).round(3).to_markdown(index=False), ""]
            L += ["Small groups give noisy numbers. This is a descriptive check, not a validated fairness audit.", ""]
    L += ["## Failure analysis (fill in after reading the tables)", "",
          "- Does the best model clearly beat the no-skill PR-AUC baseline, and is the CI wide?",
          "- Do the risk bands separate observed attrition rates?",
          "- Does including protected attributes change performance? Does the excluded model still differ across groups (proxies)?",
          "- Which top SHAP factors look plausible, and which could be artefacts (e.g. tenure measured at exit for leavers)?", ""]
    out = "\n".join(L)
    (Path(__file__).resolve().parent.parent / "results" / "results.md").write_text(out)
    print(out)

if __name__ == "__main__":
    main()
