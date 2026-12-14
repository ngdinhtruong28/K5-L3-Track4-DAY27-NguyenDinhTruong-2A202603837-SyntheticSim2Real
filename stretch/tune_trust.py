"""ST1: tune Label Trust thresholds from the 60-sample human audit subset."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.io import load_pack
from lib.model import train_detector_head
from starter import curation, label_trust, sim_adapt
from starter.audit import slice_metrics
from starter.mixing import make_same_budget_mix


def tune_thresholds(gen_pack: dict, iou_grid=None, score_grid=None) -> dict:
    iou_grid = np.asarray(iou_grid if iou_grid is not None else np.arange(0.30, 0.951, 0.05))
    score_grid = np.asarray(score_grid if score_grid is not None else np.arange(0.30, 0.951, 0.05))
    best = None
    trials = []
    for min_iou in iou_grid:
        for min_score in score_grid:
            keep, report = label_trust.filter_label_trust(
                gen_pack, min_iou=float(min_iou), min_score=float(min_score), max_ghosts=0
            )
            quality = label_trust.audit_filter_quality(
                keep, gen_pack["audit_mask"], gen_pack["audit_is_clean"]
            )
            row = {"min_iou": float(min_iou), "min_score": float(min_score),
                   "audit_precision": quality["clean_precision_kept"],
                   "audit_kept": quality["kept_in_audit"], "total_kept": report["kept"]}
            trials.append(row)
            if quality["clean_precision_kept"] >= 0.98:
                key = (report["kept"], quality["kept_in_audit"], -float(min_iou), -float(min_score))
                if best is None or key > best[0]:
                    best = (key, row)
    if best is None:
        raise RuntimeError("Không có cặp ngưỡng nào đạt clean_precision_kept >= 0.98")
    return {"selected": best[1], "trials": trials,
            "constraint": {"clean_precision_kept": ">= 0.98", "max_ghosts": 0}}


def _night_recall(pack, min_iou: float, min_score: float) -> float:
    R, G, S = pack.real, pack.gen, pack.sim
    hv = R["honest_val_mask"].astype(bool)
    X_tr, y_tr = R["emb"][~hv], R["label"][~hv]
    X_va, y_va, sl_va = R["emb"][hv], R["label"][hv], R["slice_id"][hv]
    keep, _ = label_trust.filter_label_trust(G, min_iou=min_iou, min_score=min_score)
    keep, _ = curation.dedup_and_decontaminate(G["emb"], keep, X_va)
    sim_X, sim_y, _ = sim_adapt.sanitize_sim_pool(S["emb"], S["label"])
    gap = sim_adapt.estimate_real_gap(sim_X, R["unlabeled_night_rain_emb"])
    sim_X = sim_adapt.apply_targeted_dr(sim_X, gap, seed=12)
    synth_X = np.vstack([G["emb"][keep], sim_X])
    synth_y = np.concatenate([G["label"][keep], sim_y])
    Xm, ym, wm = make_same_budget_mix(X_tr, y_tr, synth_X, synth_y, 0.20)
    head = train_detector_head(Xm, ym, wm)
    metrics = slice_metrics(y_va, head.predict_proba(X_va), sl_va)
    return float(metrics["per_slice"]["night_rain"]["recall"])


def run(data_dir: Path) -> dict:
    pack = load_pack(data_dir)
    tuned = tune_thresholds(pack.gen)
    default_recall = _night_recall(pack, 0.60, 0.55)
    tuned_recall = _night_recall(pack, tuned["selected"]["min_iou"], tuned["selected"]["min_score"])
    tuned["cp5_measurement"] = {
        "alpha": 0.20, "default_recall_night_rain": default_recall,
        "tuned_recall_night_rain": tuned_recall,
        "change": tuned_recall - default_recall,
    }
    return tuned


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/my_data", type=Path)
    ap.add_argument("--out", default="results/stretch_st1.json", type=Path)
    args = ap.parse_args()
    result = run(args.data)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"selected": result["selected"], "cp5_measurement": result["cp5_measurement"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
