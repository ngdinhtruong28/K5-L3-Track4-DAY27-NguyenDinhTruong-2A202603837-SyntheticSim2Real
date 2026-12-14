# Báo cáo Lab Day 27 · Dữ liệu tổng hợp và Sim-to-Real cho ca hiếm

- **MSHV:** 2A202603837
- **Họ và tên:** Nguyen Dinh Truong
- **Lớp:** L3

## 1. Dự đoán trước thí nghiệm

1. Chia theo frame sẽ làm Recall `night_rain` bị thổi phồng vì các frame cùng `scene_id` xuất hiện ở cả train và validation.
2. Trộn trực tiếp `gen_pool` chưa lọc có thể làm Recall trên dữ liệu sinh tăng nhưng làm giảm hiệu năng thật do hallucination, box sai và ghost; phân bố ban ngày cũng có thể bị lệch.
3. Oversample 24 frame thật lên 15 lần không tương đương 360 mẫu độc lập; Kish ESS sẽ thấp hơn nhiều.
4. Nhiễu mô phỏng khớp thống kê log đêm mưa thật sẽ tốt hơn nhiễu quá rộng vì Targeted DR bám vào dropout và phân bố thực tế.
5. Khi `alpha` quá cao, `day_clear_f1` và `day_clear_recall` sẽ cảnh báo catastrophic forgetting.

## 2. CP1 — Kiểm toán slice và leakage

- Honest split: `day_clear` Recall = 0.988889, `night_rain` Recall = 0.466667, macro Recall = 0.863889.
- Leaky split: `night_rain` Recall = 1.000000, optimism gap = 0.533333.
- Honest split không có scene dùng chung; leaky split có 216 scene dùng chung và toàn bộ 432 frame validation bị rò rỉ.
- Kết luận: điểm overall của leaky split (Recall 0.967593) che khuất ca đêm mưa vì các frame gần giống nhau lọt vào cả hai tập. `group_scene_split` tạo validation không có overlap.

## 3. CP2–CP3 — Lọc dữ liệu sinh và ESS

| Giai đoạn | Kết quả |
|---|---:|
| `gen_pool` ban đầu | 640 mẫu |
| Sau Label Trust | 447 mẫu giữ lại; loại 64 missing, 64 low-IoU, 65 ghost |
| Sau decontamination/dedup | 338 mẫu; loại thêm 19 leakage và 90 duplicate |
| Sau informative budget | 140 mẫu |
| Human audit | Precision mẫu sạch được giữ = 1.0; dirty rejection recall = 1.0 |
| Oversample 15x | 852 lượt danh nghĩa nhưng ESS = 215.274; mẫu mới cùng số lượt có ESS = 852 |

Oversampling chỉ tăng trọng số lặp lại, không tạo thêm thông tin độc lập; vì vậy ESS là thước đo phù hợp hơn số lượt danh nghĩa.

## 4. CP4 — Thu hẹp Sim-to-Real gap

- Simulator: 420 mẫu ban đầu; loại 9 mẫu nonfinite và 4 outlier, giữ 407 mẫu.
- Log đêm mưa thật chưa gán nhãn: `dropout_p` = 0.162054, `mean_l2_gap` = 9.234525.

| Cấu hình | Night-rain Recall | Day-clear Recall | Day-clear F1 |
|---|---:|---:|---:|
| `real_only` | 0.466667 | 0.988889 | 0.959569 |
| `raw_sim` | 0.600000 | 0.500000 | 0.578778 |
| `wide_dr` | 0.716667 | 0.966667 | 0.956044 |
| `targeted_dr` | **0.983333** | 0.950000 | 0.916890 |

`raw_sim` thất bại do đặc trưng mô phỏng lệch miền. `wide_dr` cải thiện nhưng nhiễu quá rộng vẫn không bám đúng dữ liệu thật. `targeted_dr` đạt Recall đêm mưa cao nhất nhờ căn chỉnh mean/std theo kênh và mô phỏng dropout thực tế.

## 5. CP5 — Trộn dữ liệu và hiệu chuẩn

- Tỷ lệ được chọn: `alpha* = 0.20`.
- Baseline `day_clear_f1` = 0.959569; ngưỡng tối thiểu bảo vệ = 0.919569.
- Các alpha hợp lệ: 0.00, 0.10, 0.20, 0.30. Bị loại: 0.45, 0.65, 0.85.
- Ở `alpha*`: `night_rain` Recall = 0.983333, `day_clear` F1 = 0.935135, `day_clear` Recall = 0.961111.
- Ngưỡng sau hiệu chuẩn = 0.70; `night_rain` F1 = 0.931034, Recall = 0.900000, day FPR = 0.05; ECE = 0.036653.

So sánh cùng ngân sách:

- `v1`, alpha = 0: night-rain Recall = 0.466667, day-clear F1 = 0.959569.
- Trộn bừa dữ liệu chưa lọc, alpha = 0.30: night-rain Recall = 0.500000, day-clear F1 = 0.724036.
- Dữ liệu đã lọc + Targeted DR, alpha* = 0.20: night-rain Recall = 0.983333, day-clear F1 = 0.935135.

Đường `corrupted_synth_test_recall` không phù hợp làm thước đo phát hành vì tập test chứa ảnh sinh bị lỗi, nên có thể thưởng cho mô hình học các artifact của dữ liệu sinh thay vì khả năng tổng quát trên dữ liệu thật.

Các lỗi B1–B4 đã sửa:

- B1: đảo dấu `optimism_gap`, tránh kết luận sai về độ thổi phồng.
- B2: chặn diện tích box âm và tính IoU an toàn.
- B3: tính mean/std riêng từng kênh thay vì gom toàn bộ đặc trưng.
- B4: tính ECE có trọng số theo số mẫu trong từng bin.

## 6. Bàn giao Day 28

Ứng viên `det-v2` được ghi tại `results/candidate_v2.json`, với alpha = 0.20 và threshold = 0.70. Bước kiểm định tiếp theo nên là chạy kiểm thử vòng kín trên log mới, theo dõi riêng Recall/F1 `night_rain`, F1 `day_clear`, FPR ban ngày và ECE trước khi phát hành.

Đối chiếu dự đoán: cả 5 dự đoán ban đầu đều phù hợp với kết quả thí nghiệm; mức độ tác động cụ thể được xác nhận bằng các số liệu trong `results/cp1_audit.json` đến `results/cp5_mixing.json`.
