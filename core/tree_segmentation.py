r"""Tách nền ảnh cây bằng BiRefNet-General, dùng như module hoặc dòng lệnh.

Cài môi trường riêng (PowerShell, tại thư mục dự án):
    .\.venv\Scripts\python.exe -m venv .qa/birefnet-venv
    .\.qa\birefnet-venv\Scripts\python.exe -m pip install "rembg[cpu]==2.0.67"

Chạy ảnh mẫu mặc định, hoặc truyền đường dẫn ảnh của bạn:
    .\.qa\birefnet-venv\Scripts\python.exe -X utf8 -m core.tree_segmentation
    .\.qa\birefnet-venv\Scripts\python.exe -X utf8 -m core.tree_segmentation "D:\anh\cay.jpg"

Lần đầu cần Internet để tải model; các lần sau dùng model đã lưu trong .qa.
Model tách đối tượng nổi bật, không nhận diện loài cây.
Tái sử dụng một TreeSegmenter cho nhiều lần gọi segment(image).
"""

import argparse
from dataclasses import dataclass
import os
from pathlib import Path
import sys
from time import perf_counter

from PIL import Image, ImageChops, ImageOps


PROJECT = Path(__file__).resolve().parents[1]
MODEL = "birefnet-general"
MODEL_CACHE = PROJECT / ".qa" / "birefnet-cache"
MAX_PIXELS = 25_000_000
DEFAULT_THREADS = min(4, os.cpu_count() or 1)
SAMPLE = (PROJECT / "Dataset_CSDLDPT_512-20261120T163644Z-1-001"
          / "Dataset_CSDLDPT_512" / "acacia" / "acacia-001.jpg")


@dataclass(frozen=True)
class SegmentationResult:
    original: Image.Image
    mask: Image.Image
    cutout: Image.Image
    inference_seconds: float


def load_image(path: str | Path) -> Image.Image:
    """Đọc JPEG/PNG; giữ kích thước và alpha gốc để xử lý sau khi đóng file."""
    with Image.open(path) as source:
        if source.format not in {"JPEG", "PNG"}:
            raise ValueError("Chỉ hỗ trợ ảnh JPEG hoặc PNG.")
        if source.width * source.height > MAX_PIXELS:
            raise ValueError("Ảnh vượt giới hạn 25 triệu pixel.")
        return ImageOps.exif_transpose(source).convert("RGBA")


class TreeSegmenter:
    """Giữ một phiên BiRefNet trên CPU trong bộ nhớ để dùng lại cho nhiều ảnh."""

    def __init__(self, threads: int = DEFAULT_THREADS):
        if threads < 1:
            raise ValueError("Số CPU thread phải lớn hơn hoặc bằng 1.")
        # Giữ đường dẫn cũ để dùng lại model và cache đã tải khi chạy thử.
        os.environ.setdefault("NUMBA_CACHE_DIR", str(MODEL_CACHE / "numba"))
        try:
            import onnxruntime as ort
            from rembg import remove
            from rembg.sessions.birefnet_general import BiRefNetSessionGeneral
        except ImportError as error:
            raise RuntimeError(
                "Thiếu thư viện tách nền. Cài bằng lệnh PowerShell:\n"
                f'  & "{sys.executable}" -m pip install "rembg[cpu]==2.0.67"'
            ) from error

        cache = MODEL_CACHE / "models"
        cached_model = cache / "models" / MODEL / f"{MODEL}.onnx"
        # rembg 2.0.67 dùng thư mục phẳng; tận dụng trọng số đã tải bằng bản mới.
        if cached_model.is_file() and not hasattr(BiRefNetSessionGeneral, "resolve_existing"):
            cache = cached_model.parent
        os.environ.setdefault("U2NET_HOME", str(cache))
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = threads
        started = perf_counter()
        self._session = BiRefNetSessionGeneral(
            MODEL, options, providers=["CPUExecutionProvider"],
        )
        self.load_seconds = perf_counter() - started
        self._remove = remove

    def segment(self, image: Image.Image) -> SegmentationResult:
        """Giữ nguyên kích thước; trả mask mềm và ảnh RGBA, chưa lưu ra đĩa."""
        if image.width * image.height > MAX_PIXELS:
            raise ValueError("Ảnh vượt giới hạn 25 triệu pixel.")
        oriented = ImageOps.exif_transpose(image).convert("RGBA")
        background = Image.new("RGBA", oriented.size, "white")
        original = Image.alpha_composite(background, oriented).convert("RGB")

        started = perf_counter()
        mask = self._remove(original, session=self._session, only_mask=True).convert("L")
        inference_seconds = perf_counter() - started
        # Không khôi phục các pixel vốn trong suốt của ảnh đầu vào.
        mask = ImageChops.multiply(mask, oriented.getchannel("A"))
        cutout = oriented.copy()
        cutout.putalpha(mask)
        return SegmentationResult(original, mask, cutout, inference_seconds)


def save_comparison(image, mask, cutout, destination):
    """Ghép ảnh gốc, mặt nạ và kết quả trên nền ô caro để xem trực quan."""
    from PIL import ImageDraw

    size, header = 512, 32
    checker = Image.new("RGB", (size, size), "white")
    draw = ImageDraw.Draw(checker)
    for y in range(0, size, 16):
        for x in range(0, size, 16):
            if (x // 16 + y // 16) % 2:
                draw.rectangle((x, y, x + 15, y + 15), fill="#d5d5d5")
    foreground = ImageOps.contain(cutout, (size, size))
    offset = ((size - foreground.width) // 2, (size - foreground.height) // 2)
    checker.paste(foreground, offset, foreground.getchannel("A"))

    comparison = Image.new("RGB", (size * 3, size + header), "#eeeeee")
    draw = ImageDraw.Draw(comparison)
    for index, (title, panel) in enumerate([
        ("Original", image), ("Mask: white = foreground", mask),
        ("BiRefNet / checkerboard = transparent", checker),
    ]):
        panel = ImageOps.contain(panel.convert("RGB"), (size, size))
        left = index * size
        draw.text((left + 10, 9), title, fill="black")
        comparison.paste(panel, (left + (size - panel.width) // 2,
                                header + (size - panel.height) // 2))
    comparison.save(destination)


def save_results(result: SegmentationResult, output: Path, stem: str) -> dict[str, Path]:
    """Chỉ phần xuất kết quả mới ghi ba ảnh PNG ra thư mục được chọn."""
    output.mkdir(parents=True, exist_ok=True)
    paths = {name: output / f"{stem}_{name}.png"
             for name in ("mask", "cutout", "comparison")}
    result.mask.save(paths["mask"])
    result.cutout.save(paths["cutout"])
    save_comparison(result.original, result.mask, result.cutout, paths["comparison"])
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("image", nargs="?", type=Path, default=SAMPLE,
                        help="Ảnh JPEG/PNG; mặc định là acacia-001.jpg trong dataset.")
    parser.add_argument("--output", type=Path,
                        help="Thư mục kết quả; mặc định .qa/birefnet/<tên-ảnh>.")
    parser.add_argument("--threads", type=int, default=DEFAULT_THREADS,
                        help="Số CPU thread (mặc định tối đa 4).")
    args = parser.parse_args()
    if not args.image.is_file():
        parser.error(f"Không tìm thấy ảnh: {args.image}")
    if args.threads < 1:
        parser.error("--threads phải lớn hơn hoặc bằng 1.")

    try:
        image = load_image(args.image)
        print(f"Ảnh: {args.image.resolve()} ({image.width}x{image.height})", flush=True)
        print(f"Đang nạp {MODEL} trên CPU ({args.threads} threads); "
              "dùng lại cache nếu đã có model...", flush=True)
        segmenter = TreeSegmenter(threads=args.threads)
        print(f"Tải/nạp model: {segmenter.load_seconds:.2f}s. Đang tách nền...", flush=True)
        result = segmenter.segment(image)
        output = args.output or PROJECT / ".qa" / "birefnet" / args.image.stem
        outputs = save_results(result, output, args.image.stem)
        print(f"Tách nền: {result.inference_seconds:.2f}s (không gồm tải/nạp model).")
        for name, path in outputs.items():
            print(f"{name}: {path.resolve()}")
        if result.mask.getextrema() in {(0, 0), (255, 255)}:
            print("Chú ý: mặt nạ đồng nhất; model chưa tách được đối tượng.")
    except Exception as error:
        print(f"Không thể tách nền ({type(error).__name__}): {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
