# Web tìm kiếm ảnh cây — phiên bản khớp báo cáo phần 2–4

Giữ nguyên giao diện Flask từ `BTL_CSDLDPT.zip`, nhưng đã thay phần trích đặc trưng và đánh giá bằng **vector gốc từ Colab** và công thức tương đồng đã dùng trong báo cáo.

## Chạy trên Windows (PowerShell)

Yêu cầu Python 3.12/3.13, kết nối internet để cài thư viện lần đầu.

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -X utf8 -m flask --app app run --host 127.0.0.1 --port 5000
```

Mở http://127.0.0.1:5000

**Không chạy** `flask import-images` trên CSDL này: nó sẽ trích lại vector và làm mất tính tái lập. File `instance/trees.db` đã có sẵn 610 bộ vector Colab chuẩn. Muốn dựng lại CSDL từ nguồn tham chiếu, chạy `python import_colab.py` (kiểm tra SHA-256 từng file ảnh). Trường hợp chạy lệnh từ thư mục khác, hãy `cd` vào thư mục `BTL_CSDLDPT` trước.

## Các trang

- **Tìm kiếm /**: Upload JPG/PNG; hai chế độ: **488 ảnh Database (chuẩn đánh giá Colab)** hoặc **610 ảnh (demo)**; hiển thị Top-5 và điểm từng đặc trưng. Chế độ 610 ảnh có thể đưa ra chính ảnh vừa upload nên **không so sánh Precision@5 của chế độ này với báo cáo**.
- **Kho ảnh /kho-anh**: 610 ảnh thật của 10 loài, duyệt và lọc theo loài.
- **Đánh giá /danh-gia**: 122 ảnh Query vs 488 ảnh Database, cố định danh sách và thứ tự từ Colab, Precision@5 = **25,57377049% (156/610)**. Các kết quả riêng: HSV 20,00%; HOG 24,7541%; GLCM 23,7705%.

## Điểm kỹ thuật

- Đặc trưng: **HSV 288**, **HOG 34.596**, **GLCM 48**. Trọng số kết hợp 0,3 / 0,4 / 0,3.
- Tất cả BLOB gốc đã lưu trong SQLite và không bị tính lại khi khởi động web.
- Upload ảnh mới sử dụng OpenCV + scikit-image theo hàm trong notebook Colab. Ảnh được xử lý về 512×512; với ảnh khác tỷ lệ, ứng dụng căn giữa và đệm nền đen. Ảnh của tập chuẩn vốn đã là 512×512.
- Metadata có `split_type` và `row_index` để lưu rõ phân tập và thứ tự từ notebook; SHA-256 đã kiểm chứng với bộ ảnh đính kèm.
- Hai chế độ trên dùng chung ảnh và vector; chỉ thay tập ứng viên được tìm.

## Tách nền ảnh cây (tùy chọn)

`tree_segmentation.py` dùng BiRefNet-General để tách đối tượng nổi bật khỏi nền. Module chạy độc lập với luồng tìm kiếm hiện tại. Cài thư viện vào môi trường riêng:

```powershell
.\.venv\Scripts\python.exe -m venv .qa/birefnet-venv
.\.qa\birefnet-venv\Scripts\python.exe -m pip install "rembg[cpu]==2.0.94"
```

Chạy với ảnh mẫu hoặc ảnh của bạn:

```powershell
.\.qa\birefnet-venv\Scripts\python.exe -X utf8 tree_segmentation.py
.\.qa\birefnet-venv\Scripts\python.exe -X utf8 tree_segmentation.py "D:\anh\cay.jpg"
```

Kết quả gồm `*_mask.png` (mặt nạ mềm), `*_cutout.png` (ảnh nền trong suốt) và `*_comparison.png` (ảnh so sánh), mặc định trong `.qa/birefnet/<tên-ảnh>/`. Dùng `--output` để chọn thư mục khác, `--threads` để chọn số CPU thread. Lần đầu cần tải khoảng 928 MB trọng số; các lần sau sử dụng cache đã lưu trong `.qa/birefnet-cache/`.

Để xử lý nhiều ảnh trong cùng chương trình, tạo một `TreeSegmenter` rồi dùng lại phiên model:

```python
from tree_segmentation import TreeSegmenter, load_image

segmenter = TreeSegmenter(threads=4)
result = segmenter.segment(load_image("anh.jpg"))
result.cutout.save("cay.png")
```

Module giữ kích thước, sửa hướng EXIF và giữ các vùng vốn trong suốt của ảnh. BiRefNet tách đối tượng nổi bật nói chung nên kết quả có thể còn dính cây phía sau hoặc thiếu cành/gốc; cần kiểm tra ảnh so sánh. Nếu đưa bước này vào tìm kiếm, cần xử lý cả kho ảnh và ảnh truy vấn, trích lại vector và đánh giá lại.

## Kiểm thử

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -X utf8 -m flask --app app evaluate
```

**Chú ý:** Mốc 25,57% là kết quả trung bình của 122 ảnh truy vấn trong phép chia cố định. Truy vấn một ảnh mới không có Precision@5 cố định. Kết quả thời gian xử lý cũng có thể khác theo máy.

## Các file quan trọng

- `app.py`: routes Flask và chọn phạm vi tìm kiếm.
- `catalog.py`: truy vấn SQLite, tính điểm cosine và đánh giá split chuẩn.
- `vision.py`: trích HSV, HOG, GLCM cho ảnh tải lên.
- `tree_segmentation.py`: tách nền bằng BiRefNet, có API dùng lại model và lệnh xuất ảnh so sánh.
- `instance/trees.db`: CSDL đã chuyển từ bộ vector gốc.
- `reference/colab_trees.db`: CSDL tham chiếu để dựng lại/đối chiếu.
- `import_colab.py`: chuyển từ CSDL gốc sang lược đồ Flask, xác thực file ảnh.
- `templates/`, `static/`: giao diện được giữ lại.
