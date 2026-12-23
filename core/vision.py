"""Validate/prepare query images and extract the descriptors used by the Colab exporter."""
from io import BytesIO
import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from skimage.feature import hog, graycomatrix, graycoprops

SIZE = 512
DIMENSIONS = (288, 34596, 48)
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 25_000_000


def decode(data: bytes) -> Image.Image:
    """Validate an upload and keep its original size/alpha for segmentation."""
    try:
        with Image.open(BytesIO(data)) as source:
            if source.format not in ('JPEG', 'PNG'):
                raise ValueError('Chỉ hỗ trợ ảnh JPEG hoặc PNG.')
            if source.width * source.height > MAX_PIXELS:
                raise ValueError('Ảnh vượt giới hạn 25 triệu pixel.')
            return ImageOps.exif_transpose(source).convert('RGBA')
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, SyntaxError) as exc:
        raise ValueError('Không đọc được ảnh JPEG/PNG hợp lệ.') from exc


def prepare(data: bytes | Image.Image) -> Image.Image:
    """Composite onto black and fit to 512x512, including segmented RGBA images."""
    source = decode(data) if isinstance(data, bytes) else data.convert('RGBA')
    image = Image.new('RGB', source.size)
    image.paste(source, mask=source.getchannel('A'))
    return _fit(image, Image.Resampling.LANCZOS)


def _fit(image: Image.Image, resampling) -> Image.Image:
    if image.size == (SIZE, SIZE):
        return image
    # Query preprocessing only: the reference dataset files are already 512x512.
    ratio = SIZE / max(image.size)
    width, height = [max(1, round(length * ratio)) for length in image.size]
    resized = image.resize((width, height), resampling)
    canvas = Image.new(image.mode, (SIZE, SIZE))
    canvas.paste(resized, ((SIZE - width)//2, (SIZE - height)//2))
    return canvas


def prepare_mask(mask: Image.Image) -> Image.Image:
    """Đưa vùng cây (alpha > 127) về cùng khung và vị trí với prepare()."""
    binary = mask.convert('L').point(lambda value: 255 if value > 127 else 0)
    return _fit(binary, Image.Resampling.NEAREST)


def _tree_box(binary: Image.Image) -> tuple[int, int, int, int]:
    """Khung vừa khít cây, thêm đệm 5% cạnh dài ở mỗi phía."""
    bounds = binary.getbbox()
    if bounds is None:
        raise ValueError('Mặt nạ không có vùng cây để chuẩn hóa.')
    left, top, right, bottom = bounds
    padding = max(1, round(max(right - left, bottom - top) * 0.05))
    # Cho phép khung vượt biên ảnh: Pillow tự thêm nền để cây sát mép vẫn có đệm.
    return left - padding, top - padding, right + padding, bottom + padding


def center_tree(cutout: Image.Image) -> Image.Image:
    """RGBA 512×512 nền trong suốt: cây ở giữa, cạnh dài chiếm khoảng 90% khung."""
    binary = cutout.getchannel('A').point(lambda value: 255 if value > 127 else 0)
    return _fit(cutout.crop(_tree_box(binary)), Image.Resampling.LANCZOS)


def prepare_tree(cutout: Image.Image, mask: Image.Image) -> tuple[Image.Image, Image.Image]:
    """Cắt theo vùng cây, thêm đệm 5% mỗi phía rồi đưa ảnh và mask về 512×512."""
    if cutout.size != mask.size:
        raise ValueError('Ảnh cây và mặt nạ phải có cùng kích thước.')
    binary = mask.convert('L').point(lambda value: 255 if value > 127 else 0)
    box = _tree_box(binary)
    cropped_mask = binary.crop(box)
    cropped = cutout.convert('RGBA').crop(box)
    # Dùng mask mềm gốc để giữ viền lá; mask nhị phân chỉ chọn vùng tính HSV.
    cropped.putalpha(mask.convert('L').crop(box))
    image = prepare(cropped)
    fitted_mask = _fit(cropped_mask, Image.Resampling.NEAREST)
    if fitted_mask.getbbox() is None:
        raise ValueError('Vùng cây quá nhỏ sau khi chuẩn hóa.')
    return image, fitted_mask


def _feature_mask(image: Image.Image, mask: Image.Image | None):
    if mask is not None:
        if mask.size != image.size:
            raise ValueError('Mặt nạ phải có cùng kích thước với ảnh.')
        values = np.where(np.asarray(mask.convert('L')) > 0, 255, 0).astype(np.uint8)
        if not values.any():
            raise ValueError('Mặt nạ không có vùng cây để trích đặc trưng.')
        return values
    return None


def extract_hsv(image: Image.Image, mask: Image.Image | None = None) -> np.ndarray:
    """Trích histogram HSV trong mặt nạ nếu có, hoặc toàn ảnh."""
    hsv_mask = _feature_mask(image, mask)
    hsv = cv2.cvtColor(np.asarray(image.convert('RGB')), cv2.COLOR_RGB2HSV)
    hist = cv2.calcHist([hsv], [0, 1], hsv_mask, [18, 16], [0, 180, 0, 256])
    return cv2.normalize(hist, hist).flatten().astype(np.float32)


def _masked_glcm(gray_q: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Chỉ đếm cặp có cả hai đầu trong mask, giữ các độ lệch của graycomatrix."""
    height, width = gray_q.shape
    matrix = np.zeros((32, 32, 2, 4), dtype=np.float64)
    for d, distance in enumerate((1, 2)):
        for a, angle in enumerate((0, np.pi/4, np.pi/2, 3*np.pi/4)):
            dy = round(distance * np.sin(angle))
            dx = round(distance * np.cos(angle))
            y0, y1 = max(0, -dy), min(height, height - dy)
            x0, x1 = max(0, -dx), min(width, width - dx)
            if y0 >= y1 or x0 >= x1:
                continue
            source = np.s_[y0:y1, x0:x1]
            target = np.s_[y0+dy:y1+dy, x0+dx:x1+dx]
            pairs = valid[source] & valid[target]
            first = gray_q[source][pairs].astype(np.intp)
            second = gray_q[target][pairs].astype(np.intp)
            counts = np.bincount(first * 32 + second, minlength=32*32).reshape(32, 32)
            counts = counts + counts.T
            total = counts.sum()
            if total:
                matrix[:, :, d, a] = counts / total
    return matrix


def extract_glcm(image: Image.Image, mask: Image.Image | None = None) -> np.ndarray:
    """GLCM 48 chiều, giữ thang đo gốc; nếu có mask thì chỉ xét cặp trong cây."""
    valid = _feature_mask(image, mask)
    gray = cv2.cvtColor(np.asarray(image.convert('RGB')), cv2.COLOR_RGB2GRAY)
    gray_q = (gray / 8).astype(np.uint8)
    if valid is None:
        matrix = graycomatrix(gray_q, distances=[1,2], angles=[0,np.pi/4,np.pi/2,3*np.pi/4],
                              levels=32, symmetric=True, normed=True)
    else:
        matrix = _masked_glcm(gray_q, valid > 0)
    props = ['contrast', 'dissimilarity', 'homogeneity', 'energy', 'correlation', 'ASM']
    values = np.stack([graycoprops(matrix, prop) for prop in props])
    # Hướng không có cặp hợp lệ không mang thông tin, kể cả correlation.
    values[:, matrix.sum(axis=(0, 1)) == 0] = 0
    return values.ravel().astype(np.float32)


def extract(image: Image.Image, mask: Image.Image | None = None):
    """Trích HSV/HOG/GLCM; mask giới hạn HSV và các cặp GLCM trong vùng cây."""
    hsv_vec = extract_hsv(image, mask)
    gray = cv2.cvtColor(np.asarray(image.convert('RGB')), cv2.COLOR_RGB2GRAY)
    hog_vec = hog(gray, orientations=9, pixels_per_cell=(16,16), cells_per_block=(2,2),
                  block_norm='L2-Hys', feature_vector=True).astype(np.float32)
    return hsv_vec, hog_vec, extract_glcm(image, mask)
