# Stretch · ST1 và ST2

## ST1 — Tự động hiệu chỉnh Label Trust

Chạy:

```powershell
.\.venv\Scripts\python.exe stretch\tune_trust.py
```

Script quét lưới `min_iou` và `min_score`, giữ các cấu hình có `clean_precision_kept >= 0.98`, sau đó chọn cấu hình giữ lại nhiều mẫu nhất. Kết quả trên dữ liệu MSHV `2A202603837`:

- `min_iou = 0.30`
- `min_score = 0.30`
- Audit precision = 1.000000
- Audit samples kept = 38
- Tổng mẫu giữ lại = 447/640
- Khi dùng trong phép đo CP5 với alpha = 0.20, Recall `night_rain` = 0.983333, thay đổi so với ngưỡng mặc định = 0.000000.

Kết quả chi tiết được ghi tại `results/stretch_st1.json`.

## ST2 — Hard-example mining 50%

Chạy:

```powershell
.\.venv\Scripts\python.exe stretch\hard_mining.py
```

Script huấn luyện `det-v1` trên dữ liệu thật, tính `|p - 0.5|` trên kho dữ liệu sinh đã qua Label Trust và decontamination, rồi giữ đúng 50% mẫu gần biên nhất. Đường cong alpha được đo bằng `make_same_budget_mix`, nên tổng trọng số huấn luyện là như nhau giữa các alpha và hai chiến lược.

Kết quả:

- Kho sạch sau lọc: 338 mẫu; hard-mining giữ 169 mẫu, random giữ 169 mẫu.
- Hard-mining tại alpha = 0.45 đạt `night_rain` Recall = 0.983333 và `day_clear` F1 = 0.927224.
- Random tại alpha = 0.85 đạt Recall = 1.000000 nhưng `day_clear` F1 chỉ còn 0.804290, cho thấy Recall cao không đủ để bảo đảm an toàn nhóm ban ngày.
- Hard-mining có độ lệch tới biên nhỏ hơn random, đúng mục tiêu ưu tiên các mẫu khó.

Kết quả chi tiết được ghi tại `results/stretch_st2.json`.
