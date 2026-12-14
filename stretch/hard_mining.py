"""ST2: compare random and uncertainty-based 50% hard-example curation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.io import load_pack
from lib.model import train_detector_head
from starter import curation, label_trust, mixing
from starter.audit import slice_metrics


def hard_mining_mask(probs: np.ndarray, fraction: float = 0.50) -> np.ndarray:
    """Giữ fraction mẫu gần biên p=0.5 nhất, hòa thì ưu tiên index nhỏ."""
    p = np.asarray(probs, dtype=float).ravel()
    n_keep = int(np.floor(len(p) * fraction))
    order = np.lexsort((np.arange(len(p)), np.abs(p - 0.5)))
    mask = np.zeros(len(p), dtype=bool)
    mask[order[:n_keep]] = True
    return mask


def _curve(X_tr, y_tr, X_va, y_va, sl_va, synth_X, synth_y) -> list[dict]:
    rows = []
    for alpha in (0.0, 0.10, 0.20, 0.30, 0.45, 0.65, 0.85):
        Xm, ym, wm = mixing.make_same_budget_mix(X_tr, y_tr, synth_X, synth_y, alpha)
        head = train_detector_head(Xm, ym, wm)
        sm = slice_metrics(y_va, head.predict_proba(X_va), sl_va)
        rows.append({"alpha": alpha,
                     "night_rain_recall": sm["per_slice"]["night_rain"]["recall"],
                     "day_clear_f1": sm["per_slice"]["day_clear"]["f1"],
                     "day_clear_recall": sm["per_slice"]["day_clear"]["recall"]})
    return rows


def run(data_dir: Path, seed: int = 20261214) -> dict:
    pack = load_pack(data_dir)
    R, G = pack.real, pack.gen
    hv = R["honest_val_mask"].astype(bool)
    X_tr, y_tr = R["emb"][~hv], R["label"][~hv]
    X_va, y_va, sl_va = R["emb"][hv], R["label"][hv], R["slice_id"][hv]

    trusted, _ = label_trust.filter_label_trust(G)
    curated, stats = curation.dedup_and_decontaminate(G["emb"], trusted, X_va)
    X_clean, y_clean = G["emb"][curated], G["label"][curated]
    v1 = train_detector_head(X_tr, y_tr)
    probs = v1.predict_proba(X_clean)
    hard = hard_mining_mask(probs, fraction=0.50)
    rng = np.random.default_rng(seed)
    random = np.zeros(len(X_clean), dtype=bool)
    random[rng.choice(len(X_clean), size=int(np.floor(len(X_clean) * 0.50)), replace=False)] = True

    return {
        "source": {"curated_samples": int(len(X_clean)), "dedup_stats": stats,
                   "selected_fraction": 0.50},
        "hard_mining": {"selected": int(np.sum(hard)),
                        "mean_abs_margin": float(np.mean(np.abs(probs[hard] - 0.5)))},
        "random": {"selected": int(np.sum(random)),
                   "mean_abs_margin": float(np.mean(np.abs(probs[random] - 0.5)))},
        "hard_curve": _curve(X_tr, y_tr, X_va, y_va, sl_va, X_clean[hard], y_clean[hard]),
        "random_curve": _curve(X_tr, y_tr, X_va, y_va, sl_va, X_clean[random], y_clean[random]),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/my_data", type=Path)
    ap.add_argument("--out", default="results/stretch_st2.json", type=Path)
    args = ap.parse_args()
    result = run(args.data)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    best_h = max(result["hard_curve"], key=lambda r: r["night_rain_recall"])
    best_r = max(result["random_curve"], key=lambda r: r["night_rain_recall"])
    print(json.dumps({"best_hard": best_h, "best_random": best_r}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
