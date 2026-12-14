"""CP5 · Trộn dữ liệu cùng ngân sách, ràng buộc bảo vệ F1, hiệu chuẩn ngưỡng và kiểm tra ECE."""
from __future__ import annotations

import numpy as np


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Tính sai số hiệu chuẩn kỳ vọng ECE (Expected Calibration Error — nối Buổi 05 & 09).

    Chia đoạn [0, 1] thành `n_bins` khoảng đều nhau. Với mỗi khoảng b có `n_b > 0` mẫu:
        `ECE = sum_b (n_b / N) * |acc(b) - conf(b)|`
    trong đó `acc(b)` là tỷ lệ nhãn thật y=1 trong khoảng b, `conf(b)` là xác suất dự đoán trung bình trong khoảng b.
    Lưu ý: phải nhân trọng số `n_b / N` cho từng khoảng, KHÔNG lấy trung bình cộng đều qua các khoảng!
    """
    y = np.asarray(y_true, dtype=float).ravel()
    p = np.clip(np.asarray(y_prob, dtype=float).ravel(), 0.0, 1.0)
    n = len(y)
    if n == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    errs = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        if int(np.sum(m)) > 0:
            errs.append(abs(float(np.mean(y[m])) - float(np.mean(p[m]))))
    weighted = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        count = int(np.sum(m))
        if count:
            weighted.append((count / n) * abs(float(np.mean(y[m])) - float(np.mean(p[m]))))
    return float(np.sum(weighted)) if weighted else 0.0


def make_same_budget_mix(
    real_X: np.ndarray,
    real_y: np.ndarray,
    synth_X: np.ndarray,
    synth_y: np.ndarray,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tạo tập huấn luyện hỗn hợp có TỔNG TRỌNG SỐ cố định bằng đúng `B = len(real_y)`.

    Quy tắc (Slide 76 & 80 — so sánh cùng ngân sách cập nhật):
        - `alpha` phải nằm trong [0.0, 0.95] (ném `ValueError` nếu nằm ngoài đoạn).
        - Nếu `alpha <= 0.0` hoặc `len(synth_y) == 0`:
          trả về `(real_X.copy(), real_y.copy(), np.ones(len(real_y), dtype=float))`.
        - Nếu `alpha > 0.0` và `len(synth_y) > 0`:
          ghép nối `[real_X, synth_X]` và `[real_y, synth_y]` với trọng số sao cho tổng trọng số thật bằng
          `(1 - alpha) * B` và tổng trọng số tổng hợp bằng `alpha * B` (phân đều trong mỗi nguồn).
    """
    if not 0.0 <= alpha <= 0.95:
        raise ValueError("alpha phải nằm trong [0.0, 0.95]")
    rX, ry = np.asarray(real_X), np.asarray(real_y)
    sX, sy = np.asarray(synth_X), np.asarray(synth_y)
    if alpha <= 0.0 or len(sy) == 0:
        return rX.copy(), ry.copy(), np.ones(len(ry), dtype=float)
    B = float(len(ry))
    rw = np.full(len(ry), (1.0 - alpha) * B / len(ry), dtype=float)
    sw = np.full(len(sy), alpha * B / len(sy), dtype=float)
    return np.concatenate([rX, sX]), np.concatenate([ry, sy]), np.concatenate([rw, sw])


def select_mix_ratio(sweep_rows: list[dict], max_day_drop: float = 0.02) -> dict:
    """Chọn tỷ lệ trộn `alpha` tối ưu trên tập kiểm định thật với ràng buộc bảo vệ cả F1 lẫn Recall ban ngày.

    Mỗi phần tử trong `sweep_rows` là một dict có:
        `{"alpha": float, "day_clear_f1": float, "day_clear_recall": float, "night_rain_recall": float}`.
    (Nếu bản ghi không có `day_clear_f1`, dùng `day_clear_recall` làm chỉ số bảo vệ thay thế.)

    Quy tắc:
        1. Dòng gốc (baseline) là dòng có `alpha` nhỏ nhất (thường là `0.0`).
        2. Ngưỡng bảo vệ ban ngày: chỉ số bảo vệ `guard = day_clear_f1` không được tụt quá `max_day_drop`
           so với dòng gốc (`guard + 1e-12 >= base_guard - max_day_drop`), VÀ `day_clear_recall` cũng không tụt quá `max_day_drop`.
        3. Trong các dòng hợp lệ (`eligible`), chọn dòng có `night_rain_recall` lớn nhất; nếu hoà (chênh <= 1e-9),
           ưu tiên `alpha` nhỏ hơn.

    Trả về dict gồm:
        `selected_alpha`, `baseline_day_clear_f1`, `min_allowed_day_clear_f1`,
        `selected_night_rain_recall`, `selected_day_clear_f1`, `selected_day_clear_recall`,
        `eligible_alphas`, `rejected_alphas`.
    """
    if not sweep_rows:
        raise ValueError("sweep_rows không được rỗng")
    rows = sorted(sweep_rows, key=lambda r: float(r["alpha"]))
    base = rows[0]
    base_f1 = float(base.get("day_clear_f1", base["day_clear_recall"]))
    base_rec = float(base["day_clear_recall"])
    min_f1 = base_f1 - max_day_drop
    min_rec = base_rec - max_day_drop
    eligible, rejected = [], []
    for row in rows:
        guard = float(row.get("day_clear_f1", row["day_clear_recall"]))
        rec = float(row["day_clear_recall"])
        if guard + 1e-12 >= min_f1 and rec + 1e-12 >= min_rec:
            eligible.append(row)
        else:
            rejected.append(float(row["alpha"]))
    if not eligible:
        eligible = [base]
    selected = min(eligible, key=lambda r: (-float(r["night_rain_recall"]), float(r["alpha"])))
    return {"selected_alpha": float(selected["alpha"]),
            "baseline_day_clear_f1": base_f1,
            "min_allowed_day_clear_f1": float(min_f1),
            "selected_night_rain_recall": float(selected["night_rain_recall"]),
            "selected_day_clear_f1": float(selected.get("day_clear_f1", selected["day_clear_recall"])),
            "selected_day_clear_recall": float(selected["day_clear_recall"]),
            "eligible_alphas": [float(r["alpha"]) for r in eligible],
            "rejected_alphas": rejected}


def calibrate_decision_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    slice_ids: np.ndarray,
    max_day_fpr: float = 0.05,
) -> dict:
    """Tìm ngưỡng quyết định `threshold*` trong lưới [0.15, 0.85] (bước 0.05, tức 15 mốc) trên tập kiểm định thật.

    Mục tiêu: tối đa hoá F1 trên lát cắt `night_rain` (mã 3) với ràng buộc tỷ lệ báo động giả ban ngày
    (`FPR = FP / (FP + TN)` trên `day_clear`, mã 0) phải `<= max_day_fpr`.
    Nếu không ngưỡng nào thoả `max_day_fpr`, chọn ngưỡng có `day_clear_fpr` nhỏ nhất.
    Khi hoà F1 đêm mưa (chênh <= 1e-9), ưu tiên ngưỡng gần `0.50` hơn.

    Trả về dict: `{"threshold": float, "night_rain_f1": float, "night_rain_recall": float, "day_clear_fpr": float}`.
    """
    y = np.asarray(y_true).ravel().astype(int)
    p = np.asarray(y_prob, dtype=float).ravel()
    sl = np.asarray(slice_ids).ravel()
    if not (len(y) == len(p) == len(sl)):
        raise ValueError("Các mảng đầu vào phải cùng độ dài")
    thresholds = np.arange(0.15, 0.850001, 0.05)
    candidates = []
    for t in thresholds:
        pred = p >= t
        nr = sl == 3
        tp = int(np.sum(nr & (y == 1) & pred))
        fp = int(np.sum(nr & (y == 0) & pred))
        fn = int(np.sum(nr & (y == 1) & ~pred))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        day = sl == 0
        day_fp = int(np.sum(day & (y == 0) & pred))
        day_tn = int(np.sum(day & (y == 0) & ~pred))
        fpr = day_fp / (day_fp + day_tn) if day_fp + day_tn else 0.0
        candidates.append({"threshold": float(round(t, 2)), "night_rain_f1": float(f1),
                           "night_rain_recall": float(rec), "day_clear_fpr": float(fpr)})
    eligible = [r for r in candidates if r["day_clear_fpr"] <= max_day_fpr]
    pool = eligible if eligible else candidates
    if eligible:
        best = min(pool, key=lambda r: (-r["night_rain_f1"], abs(r["threshold"] - 0.5)))
    else:
        best = min(pool, key=lambda r: (r["day_clear_fpr"], -r["night_rain_f1"], abs(r["threshold"] - 0.5)))
    return best


def build_v2_recipe(
    real_train_X: np.ndarray,
    real_train_y: np.ndarray,
    real_train_slices: np.ndarray,
    real_val_X: np.ndarray,
    real_val_y: np.ndarray,
    real_val_slices: np.ndarray,
    real_unlabeled_nr: np.ndarray,
    gen_pack: dict,
    sim_embs: np.ndarray,
    sim_labels: np.ndarray,
) -> dict:
    """[THỬ THÁCH MỞ · CHẤM BẰNG GÓI RELEASE CUỐI BUỔI] Tự thiết kế trọn gói công thức huấn luyện `det-v2`.

    Bối cảnh thực chiến (không cho sẵn công thức hay tham số cứng):
        Cuối buổi, giảng viên sẽ phát hành gói dữ liệu ẩn (`t4d27-final-eval-pack.zip`) trên GitHub Releases
        chứa các tình huống vận hành khắc nghiệt hơn nhiều so với dữ liệu mẫu (có thể gặp tỷ lệ nhiễu nhãn
        ảo giác cao hơn, dữ liệu sim hỏng nặng hơn, lệch lớp cực đoan, độ rớt cảm biến cao hoặc nhóm ban ngày
        rất nhạy với báo động giả).

    Nhiệm vụ:
        Từ dữ liệu đầu vào (được phép dùng mọi hàm đã viết ở `starter/` và `lib.model.train_detector_head`),
        hãy tự thiết kế chiến lược làm sạch, cân bằng, thích nghi miền, trộn dữ liệu và hiệu chuẩn ngưỡng
        để trả về một bộ tham số mô hình tổng quát tốt trên tập kiểm tra ẩn chưa biết trước:
            `{"w": np.ndarray (D,), "b": float, "threshold": float}`

    Tiêu chí chấm phân bậc liên tục trên gói Release cuối buổi:
        - Tối đa hoá `night_rain` F1 trên tập kiểm tra ẩn,
        - Bảo vệ `day_clear` F1 không tụt quá ngưỡng,
        - Giữ sai số hiệu chuẩn `ECE` thấp (không đoán quá tự tin sai lệch).
    """
    # Giữ recipe tự chứa và không phụ thuộc vào các kết quả đã sinh trong results/.
    from lib.model import train_detector_head
    from starter import curation, label_trust, sim_adapt
    from starter.audit import slice_metrics

    hv = np.asarray(real_val_slices).ravel()
    train_X = np.asarray(real_train_X, dtype=float)
    train_y = np.asarray(real_train_y).ravel()
    val_X = np.asarray(real_val_X, dtype=float)
    val_y = np.asarray(real_val_y).ravel()

    trusted, _ = label_trust.filter_label_trust(gen_pack)
    curated, _ = curation.dedup_and_decontaminate(
        np.asarray(gen_pack["emb"], dtype=float), trusted, val_X
    )
    gen_X = np.asarray(gen_pack["emb"], dtype=float)[curated]
    gen_y = np.asarray(gen_pack["label"]).ravel()[curated]

    clean_sim_X, clean_sim_y, _ = sim_adapt.sanitize_sim_pool(sim_embs, sim_labels)
    gap = sim_adapt.estimate_real_gap(clean_sim_X, real_unlabeled_nr)
    adapted_sim_X = sim_adapt.apply_targeted_dr(clean_sim_X, gap, seed=12)

    if len(gen_X) or len(adapted_sim_X):
        synth_X = np.vstack([x for x in (gen_X, adapted_sim_X) if len(x)])
        synth_y = np.concatenate([y for y in (gen_y, clean_sim_y) if len(y)])
    else:
        synth_X = np.empty((0, train_X.shape[1]), dtype=float)
        synth_y = np.empty(0, dtype=train_y.dtype)

    # Chọn alpha bằng validation thật và giữ biên an toàn cho nhóm ban ngày.
    rows = []
    heads = {}
    for alpha in (0.0, 0.15, 0.30, 0.45, 0.65, 0.85):
        X_mix, y_mix, weights = make_same_budget_mix(train_X, train_y, synth_X, synth_y, alpha)
        head = train_detector_head(X_mix, y_mix, weights)
        metrics = slice_metrics(val_y, head.predict_proba(val_X), hv)
        day = metrics["per_slice"].get("day_clear", {})
        night = metrics["per_slice"].get("night_rain", {})
        row = {"alpha": alpha, "day_clear_f1": day.get("f1", 0.0),
               "day_clear_recall": day.get("recall", 0.0),
               "night_rain_recall": night.get("recall", 0.0)}
        rows.append(row)
        heads[alpha] = head
    selected = select_mix_ratio(rows, max_day_drop=0.04)
    alpha = selected["selected_alpha"]
    head = heads[alpha]
    threshold = calibrate_decision_threshold(
        val_y, head.predict_proba(val_X), hv, max_day_fpr=0.05
    )["threshold"]
    return {"w": np.asarray(head.w, dtype=float), "b": float(head.b),
            "threshold": float(threshold)}
