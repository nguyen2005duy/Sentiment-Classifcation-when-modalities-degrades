# Phân tích cảm xúc đa phương thức

## Cách mở để quay video

Mở `index.html` trực tiếp bằng Edge hoặc Chrome. Tệp này tự chứa dữ liệu tổng hợp, mã giao diện và biểu đồ, không cần Internet hay cài Python. Dùng F11 để quay toàn màn hình. Kịch bản chi tiết ở [docs/demo_dashboard.md](../docs/demo_dashboard.md).

Trên Windows, nếu muốn đọc lại CSV khi khởi động, mở `run_streamlit.cmd`. Cửa sổ lệnh chạy ở nền khi bạn quay cửa sổ trình duyệt. Nếu trình duyệt chưa mở, vào [127.0.0.1:8501](http://127.0.0.1:8501). Giữ cửa sổ lệnh trong lúc dùng và nhấn Ctrl+C trong cửa sổ đó khi muốn dừng. Lần đầu thiết lập cần Python và kết nối mạng nếu chưa có Streamlit. Khi không khởi động được, trình mở sẽ thử bản HTML.

## Vận hành thủ công

Các lệnh sau chạy từ thư mục gốc dự án trong PowerShell. Dùng môi trường riêng của dashboard, không thay đổi môi trường huấn luyện.

```powershell
py -3 -m venv dashboard/.venv
.\dashboard\.venv\Scripts\python.exe -m pip install -r dashboard/requirements.txt
.\dashboard\.venv\Scripts\python.exe -m streamlit run dashboard/app.py --server.address 127.0.0.1 --server.port 8501 --browser.gatherUsageStats false
```

## Phạm vi số liệu

Cả hai chế độ dùng chung `template.html` và `ui.js`. Streamlit tạo lại dữ liệu trong `app.py` bằng Python khi mở phiên mới. Tệp độc lập là ảnh chụp số liệu tại lần chạy `build.py` gần nhất. Sau khi CSV hoặc mã giao diện thay đổi, chạy lại lệnh tạo HTML rồi làm mới trang. Dữ liệu chỉ gồm chỉ số tổng hợp, không có video, bản chép lời, nhãn cá nhân hoặc trọng số. Không đưa video mới vào suy luận.

- `research/results/factorial_metrics.csv` cung cấp 8 điều kiện ở hai tập dữ liệu. Chọn một hoặc cả ba mô hình Softmax, TMC và EF-TMC. Trung bình theo các hạt giống 42–44 trước khi làm tròn. Chọn hàng để đổi trạng thái hoặc điều chỉnh từng công tắc. Thay UAR bằng ECE để xem sai số hiệu chỉnh, chỉ số này càng nhỏ càng tốt. Δ tính theo điểm phần trăm so với C. Tỷ lệ đổi nhãn so với C là trung bình theo từng lượt dự đoán.
- `research/results/crossed_patterns.csv` cung cấp 16 mẫu quyết định theo thứ tự WW, WS, SW, SS, với âm thanh trực tiếp trước. Chỉ dùng `matched` (giải mã tham lam), `beam` là nhóm kiểm thử, `holdout` là nhóm xác thực. Phép tính lấy trung bình với hai lớp có trọng số bằng nhau, theo 6 hạt giống và kiến trúc đã chọn. Cả ba giá trị được kiểm tra với `crossed_effects.csv`. Khoảng tin cậy điều chỉnh chỉ xuất hiện ở cấu hình chính. Tỷ lệ đổi không cho biết nhãn mới đúng hay sai.
- Nút tải CSV xuất 8 điều kiện của bộ dữ liệu và mô hình đang chọn, hoặc cả hai bộ dữ liệu theo cấu hình tiếng nói hiện tại. Các cột có đuôi `_pct` là phần trăm, `_pp` là điểm phần trăm. Tải từ bản độc lập nếu trình duyệt hạn chế tải trong khung nhúng Streamlit.

## Tái tạo và kiểm thử

```powershell
py -3 dashboard/build.py
node dashboard/test_dashboard.cjs
node scripts/demo_results.cjs
```

Trình tạo chỉ dùng thư viện chuẩn Python. Kiểm thử Node chạy trên chính JavaScript nhúng trong tệp độc lập bằng mô phỏng các phần tử giao diện. Không cần cài npm.
