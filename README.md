# Web tìm kiếm ảnh cây — phiên bản khớp báo cáo phần 2–4

Ứng dụng Flask tìm kiếm ảnh cây bằng **vector gốc từ Colab** và công thức tương đồng đã dùng trong báo cáo. Ảnh mới tải lên được tách nền bằng BiRefNet trước khi trích đặc trưng; ảnh và vector trong kho được giữ nguyên.

## Chạy trên Windows (PowerShell)

Yêu cầu Python 3.12/3.13, kết nối internet để cài thư viện lần đầu.

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -X utf8 -m flask --app core.app run --host 127.0.0.1 --port 5000
```

Mở http://127.0.0.1:5000

**Không chạy** `flask import-images` trên CSDL này: nó sẽ trích lại vector và làm mất tính tái lập. File `instance/trees.db` đã có sẵn 610 bộ vector Colab chuẩn. Muốn dựng lại CSDL từ nguồn tham chiếu, chạy `python import_colab.py` (kiểm tra SHA-256 từng file ảnh). Trường hợp chạy lệnh từ thư mục khác, hãy `cd` vào thư mục `BTL_CSDLDPT` trước.

## Các trang

- **Tìm kiếm /**: Upload JPG/PNG → tách nền bằng BiRefNet → chuẩn hóa 512×512 → trích HSV/HOG/GLCM → tìm trên **488 ảnh Database** hoặc **610 ảnh (demo)**. Hiển thị ảnh trước/sau tách nền, Top-5 và điểm từng đặc trưng. Kho vẫn dùng vector gốc; kết quả truy vấn mới không phải phép đo Precision@5 trong báo cáo.
- **Kho ảnh /kho-anh**: 610 ảnh thật của 10 loài, duyệt và lọc theo loài.
- **Đánh giá /danh-gia**: 122 ảnh Query vs 488 ảnh Database, cố định danh sách và thứ tự từ Colab, Precision@5 = **25,57377049% (156/610)**. Các kết quả riêng: HSV 20,00%; HOG 24,7541%; GLCM 23,7705%.

## Điểm kỹ thuật

- Đặc trưng: **HSV 288**, **HOG 34.596**, **GLCM 48**. Trọng số kết hợp 0,3 / 0,4 / 0,3.
- Tất cả BLOB gốc đã lưu trong SQLite và không bị tính lại khi khởi động web.
- Ảnh mới được kiểm tra định dạng/kích thước, sửa hướng EXIF rồi tách nền ở kích thước gốc. Kết quả RGBA được ghép lên nền đen, resize giữ tỷ lệ và căn giữa khung 512×512 trước khi trích đặc trưng bằng OpenCV + scikit-image. Model được nạp khi có truy vấn hợp lệ đầu tiên và dùng lại cho các truy vấn sau.
- Metadata có `split_type` và `row_index` để lưu rõ phân tập và thứ tự từ notebook; SHA-256 đã kiểm chứng với bộ ảnh đính kèm.
- Hai chế độ trên dùng chung ảnh và vector; chỉ thay tập ứng viên được tìm.

## Tách nền ảnh cây

`core/tree_segmentation.py` dùng BiRefNet-General để tách đối tượng nổi bật khỏi nền. Flask đã gọi module này cho ảnh upload; cài `requirements.txt` sẽ có đủ thư viện. Lần đầu cần tải khoảng 928 MB trọng số; những lần sau dùng cache trong `.qa/birefnet-cache/`. Trên CPU máy đã thử, tách một ảnh mất khoảng 30 giây, chưa tính khởi tạo thư viện/model. Lỗi tách nền được báo trên trang tìm kiếm; hệ thống không tự chuyển sang tìm bằng ảnh chưa tách.

Nếu muốn chạy riêng bằng môi trường thử:

```powershell
.\.venv\Scripts\python.exe -m venv .qa/birefnet-venv
.\.qa\birefnet-venv\Scripts\python.exe -m pip install "rembg[cpu]==2.0.67"
```

Chạy với ảnh mẫu hoặc ảnh của bạn:

```powershell
.\.qa\birefnet-venv\Scripts\python.exe -X utf8 -m core.tree_segmentation
.\.qa\birefnet-venv\Scripts\python.exe -X utf8 -m core.tree_segmentation "D:\anh\cay.jpg"
```

Khi chạy dòng lệnh, kết quả gồm `*_mask.png` (mặt nạ mềm), `*_cutout.png` (ảnh nền trong suốt) và `*_comparison.png` (ảnh so sánh), mặc định trong `.qa/birefnet/<tên-ảnh>/`. Dùng `--output` để chọn thư mục khác, `--threads` để chọn số CPU thread. Trong luồng web, ảnh upload và ảnh tách nền chỉ được xử lý trong bộ nhớ, không thêm vào kho.

Để xử lý nhiều ảnh trong cùng chương trình, tạo một `TreeSegmenter` rồi dùng lại phiên model:

```python
from core.tree_segmentation import TreeSegmenter, load_image

segmenter = TreeSegmenter(threads=4)
result = segmenter.segment(load_image("anh.jpg"))
result.cutout.save("cay.png")
```

Module giữ kích thước, sửa hướng EXIF và giữ các vùng vốn trong suốt của ảnh. BiRefNet tách đối tượng nổi bật nói chung nên kết quả có thể còn dính cây phía sau hoặc thiếu cành/gốc. Theo cấu hình hiện tại, **chỉ ảnh truy vấn được tách nền**; kho 610 ảnh và các vector Colab không được trích lại. Trang đánh giá và CLI `evaluate` vẫn đo trên vector gốc, không phản ánh chất lượng của luồng truy vấn đã thêm tách nền.

## Kiểm thử

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -X utf8 -m flask --app core.app evaluate
```

**Chú ý:** Mốc 25,57% là kết quả trung bình của 122 ảnh truy vấn trong phép chia cố định. Truy vấn một ảnh mới không có Precision@5 cố định. Kết quả thời gian xử lý cũng có thể khác theo máy.

## Các file quan trọng

Bốn module xử lý chính nằm trong thư mục `core/`:

- `core/app.py`: routes Flask và chọn phạm vi tìm kiếm.
- `core/catalog.py`: truy vấn SQLite, tính điểm cosine và đánh giá split chuẩn.
- `core/vision.py`: trích HSV, HOG, GLCM cho ảnh tải lên.
- `core/tree_segmentation.py`: tách nền bằng BiRefNet, có API dùng lại model và lệnh xuất ảnh so sánh.

Các tài nguyên và công cụ hỗ trợ nằm ở thư mục gốc:

- `instance/trees.db`: CSDL đã chuyển từ bộ vector gốc.
- `reference/colab_trees.db`: CSDL tham chiếu để dựng lại/đối chiếu.
- `import_colab.py`: chuyển từ CSDL gốc sang lược đồ Flask, xác thực file ảnh.
- `templates/`, `static/`: giao diện được giữ lại.
