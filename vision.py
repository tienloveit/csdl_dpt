"""Feature extraction identical to the supplied Colab exporter (not the old custom implementation)."""
from io import BytesIO
import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from skimage.feature import hog, graycomatrix, graycoprops

SIZE = 512
DIMENSIONS = (288, 34596, 48)
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 25_000_000


def prepare(data: bytes) -> Image.Image:
    try:
        with Image.open(BytesIO(data)) as source:
            if source.format not in ('JPEG', 'PNG'):
                raise ValueError('Chỉ hỗ trợ ảnh JPEG hoặc PNG.')
            if source.width * source.height > MAX_PIXELS:
                raise ValueError('Ảnh vượt giới hạn 25 triệu pixel.')
            oriented = ImageOps.exif_transpose(source)
            if 'A' in oriented.getbands() or 'transparency' in oriented.info:
                rgba = oriented.convert('RGBA')
                image = Image.new('RGB', rgba.size)
                image.paste(rgba, mask=rgba.getchannel('A'))
            else:
                image = oriented.convert('RGB')
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, SyntaxError) as exc:
        raise ValueError('Không đọc được ảnh JPEG/PNG hợp lệ.') from exc
    if image.size == (SIZE, SIZE):
        return image
    # Query preprocessing only: the reference dataset files are already 512x512.
    ratio = SIZE / max(image.size)
    width, height = [max(1, round(length * ratio)) for length in image.size]
    resized = image.resize((width, height), Image.Resampling.LANCZOS)
    canvas = Image.new('RGB', (SIZE, SIZE))
    canvas.paste(resized, ((SIZE - width)//2, (SIZE - height)//2))
    return canvas


def extract(image: Image.Image):
    """HSV/HOG/GLCM in exact exporter order, with sklearn normalization at retrieval."""
    img = cv2.cvtColor(np.asarray(image.convert('RGB')), cv2.COLOR_RGB2BGR)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [18, 16], [0, 180, 0, 256])
    hsv_vec = cv2.normalize(hist, hist).flatten().astype(np.float32)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hog_vec = hog(gray, orientations=9, pixels_per_cell=(16,16), cells_per_block=(2,2),
                  block_norm='L2-Hys', feature_vector=True).astype(np.float32)
    gray_q = (gray / 8).astype(np.uint8)
    matrix = graycomatrix(gray_q, distances=[1,2], angles=[0,np.pi/4,np.pi/2,3*np.pi/4],
                          levels=32, symmetric=True, normed=True)
    props = ['contrast', 'dissimilarity', 'homogeneity', 'energy', 'correlation', 'ASM']
    glcm_vec = np.concatenate([graycoprops(matrix, prop).ravel() for prop in props]).astype(np.float32)
    return hsv_vec, hog_vec, glcm_vec
