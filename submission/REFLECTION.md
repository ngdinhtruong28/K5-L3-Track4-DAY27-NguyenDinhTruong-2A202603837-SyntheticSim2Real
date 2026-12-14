# Phản tư và khai báo sử dụng AI · Lab Day 27

## 1. Khai báo sử dụng công cụ AI

Đã sử dụng trợ lý AI để đọc hướng dẫn trong repository, giải thích yêu cầu NumPy/thống kê, gợi ý cấu trúc triển khai và hỗ trợ rà lỗi. Không sử dụng AI để tạo dữ liệu giả hoặc sửa các file bị đóng băng.

## 2. Kiểm chứng độc lập

Tôi đã tự kiểm chứng bằng bộ test công khai và evaluator của lab. Kết quả là 25/25 test đạt, evaluator công khai đạt 70/70 điểm máy chấm thử. Tôi cũng kiểm tra riêng các ca biên: box có diện tích âm, vector zero trong cosine similarity, bin ECE thưa, scene split không overlap, dữ liệu simulator chứa NaN/Inf và outlier. Các kết quả pipeline được sinh lại bằng `python run.py all` từ `MSHV.txt` của tôi, sau đó đối chiếu trong các file JSON ở `results/`.

Một kiểm chứng quan trọng là so sánh `raw_sim` với `targeted_dr`: Recall `night_rain` tăng từ 0.600000 lên 0.983333, trong khi việc tính mean/std theo từng kênh và loại dropout khỏi thống kê giúp tránh co hẹp phương sai hai lần.
