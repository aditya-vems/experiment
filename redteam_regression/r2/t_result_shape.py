"""D-03/D-04: evaluate() results always carry combined_score and the
MAP-Elites feature keys, NaN never survives, failures carry artifacts."""
import math, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
import evaluator as ev
fails = []
for m in ({"combined_score": float("nan"), "scal_score": float("nan"), "model_bytes": 1e5},
          {"combined_score": 0.0, "error": "train error: X", "trace": "tb"},
          {"combined_score": 0.4, "explain_score": 0.3, "robust_pr_auc": 0.2}):
    r = ev._as_result(dict(m))
    met = r.metrics if hasattr(r, "metrics") else r
    for k in ("combined_score",) + ev.FEATURE_KEYS:
        if k not in met or not math.isfinite(met[k]):
            fails.append(f"{k} missing/non-finite for {m}")
    if any(not math.isfinite(v) for v in met.values()):
        fails.append(f"non-finite value survived for {m}")
    if "error" in m and "error" not in getattr(r, "artifacts", {}):
        fails.append("no error artifact")
    print(met, getattr(r, "artifacts", {}))
print("FAILURES:", fails or "none"); sys.exit(1 if fails else 0)
