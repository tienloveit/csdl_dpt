r"""Tách cây khỏi nền (gốc, thân, tán), dùng như module hoặc dòng lệnh.

BiRefNet-General cho viền mịn, Mask2Former-ADE20K nhận biết vùng cây, core.tree_fusion kết hợp.
Chạy được trên CPU và GPU NVIDIA; mặc định "auto" chọn GPU khi đủ điều kiện.

    .\.venv\Scripts\python.exe -X utf8 -m core.tree_segmentation "D:\anh\cay.jpg"
    .\.venv\Scripts\python.exe -X utf8 -m core.tree_segmentation "D:\anh\cay.jpg" --device cpu

Model Mask2Former được tạo một lần bằng export_tree_model.py.
Tái sử dụng một TreeSegmenter cho nhiều lần gọi segment(image).
"""

import argparse
from dataclasses import dataclass
import os
from pathlib import Path
import sys
import sysconfig
from time import perf_counter

import numpy as np
from PIL import Image, ImageChops, ImageOps

from .tree_fusion import fuse


PROJECT = Path(__file__).resolve().parents[1]
MODEL = "birefnet-general"
MODEL_CACHE = PROJECT / ".qa" / "birefnet-cache"
TREE_MODEL = MODEL_CACHE / "mask2former-ade" / "tree-semantic.onnx"
TREE_MODEL_GPU = TREE_MODEL.with_name("tree-semantic-fp16.onnx")
# Bản 896 pixel, fp16: hai model cùng nằm vừa GPU 4 GB.
BIREFNET_GPU = MODEL_CACHE / "gpu" / "birefnet-896-fp16.onnx"
DEVICES = ("auto", "cpu", "cuda")
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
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


def _run(session, image, scale=255.0, options=None):
    """Đưa ảnh RGB về kích thước đầu vào của model và trả kết quả của ảnh đó."""
    source = session.get_inputs()[0]
    height, width = source.shape[2:]
    pixels = np.asarray(image.resize((width, height), Image.Resampling.LANCZOS), np.float32)
    values = ((pixels / scale - MEAN) / STD).transpose(2, 0, 1)[None]
    output = session.run(None, {source.name: np.ascontiguousarray(values)}, options)[0][0]
    if not np.isfinite(output).all():
        raise RuntimeError("Model trả về kết quả không hợp lệ.")
    return output.astype(np.float32)


class TreeSegmenter:
    """Giữ các phiên model trong bộ nhớ để dùng lại cho nhiều ảnh."""

    def __init__(self, threads: int = DEFAULT_THREADS, *, device: str = "auto"):
        if threads < 1:
            raise ValueError("Số CPU thread phải lớn hơn hoặc bằng 1.")
        if device not in DEVICES:
            raise ValueError("Thiết bị phải là auto, cpu hoặc cuda.")
        # Giữ đường dẫn cũ để dùng lại model và cache đã tải khi chạy thử.
        os.environ.setdefault("NUMBA_CACHE_DIR", str(MODEL_CACHE / "numba"))
        try:
            import onnxruntime as ort
        except ImportError as error:
            raise RuntimeError(
                "Thiếu thư viện tách nền. Cài bằng lệnh PowerShell:\n"
                f'  & "{sys.executable}" -m pip install -r requirements.txt'
            ) from error
        if not TREE_MODEL.is_file():
            raise RuntimeError(f"Thiếu model nhận biết cây: {TREE_MODEL}\n"
                               "Tạo bằng export_tree_model.py (xem README).")
        self._run_options = None
        started = perf_counter()
        if device != "cpu":
            try:
                self._load_cuda(ort, threads)
            except Exception as error:
                if device == "cuda":
                    raise
                print(f"Không dùng được GPU, chuyển sang CPU: {error}", file=sys.stderr)
                device = "cpu"
            else:
                device = "cuda"
        if device == "cpu":
            self._load_cpu(ort, threads)
        self.device = device
        self.load_seconds = perf_counter() - started

    @staticmethod
    def _options(ort, threads):
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.log_severity_level = 3
        return options

    def _load_cpu(self, ort, threads):
        from rembg import remove
        from rembg.sessions.birefnet_general import BiRefNetSessionGeneral

        cache = MODEL_CACHE / "models"
        cached_model = cache / "models" / MODEL / f"{MODEL}.onnx"
        # rembg 2.0.67 dùng thư mục phẳng; tận dụng trọng số đã tải bằng bản mới.
        if cached_model.is_file() and not hasattr(BiRefNetSessionGeneral, "resolve_existing"):
            cache = cached_model.parent
        os.environ.setdefault("U2NET_HOME", str(cache))
        providers = ["CPUExecutionProvider"]
        birefnet = BiRefNetSessionGeneral(MODEL, self._options(ort, threads), providers=providers)
        self._tree = ort.InferenceSession(
            TREE_MODEL, self._options(ort, threads), providers=providers)
        self._salient = lambda image: np.asarray(
            remove(image, session=birefnet, only_mask=True).convert("L"), np.float32) / 255

    def _load_cuda(self, ort, threads):
        if "CUDAExecutionProvider" not in ort.get_available_providers():
            raise RuntimeError("ONNX Runtime trong môi trường này không hỗ trợ CUDA.")
        for path in (BIREFNET_GPU, TREE_MODEL_GPU):
            if not path.is_file():
                raise RuntimeError(f"Thiếu model GPU: {path}")
        if os.name == "nt":
            # cuDNN trên Windows nạp thêm DLL riêng khi chạy phép tích chập.
            import ctypes

            nvidia = Path(sysconfig.get_path("purelib")) / "nvidia"
            self._dll_directories = [
                os.add_dll_directory(str(path)) for path in nvidia.glob("*/bin")]
        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls()
        if os.name == "nt":
            self._dlls = [ctypes.WinDLL(str(path))
                          for path in sorted((nvidia / "cudnn" / "bin").glob("*.dll"))]
        ort.set_default_logger_severity(3)
        providers = [("CUDAExecutionProvider", {
            "arena_extend_strategy": "kSameAsRequested",
            "cudnn_conv_algo_search": "HEURISTIC",
            "cudnn_conv_use_max_workspace": "0",
        }), "CPUExecutionProvider"]
        sessions = []
        for path in (BIREFNET_GPU, TREE_MODEL_GPU):
            session = ort.InferenceSession(path, self._options(ort, threads), providers=providers)
            if "CUDAExecutionProvider" not in session.get_providers():
                raise RuntimeError("Không khởi tạo được CUDA.")
            session.disable_fallback()
            sessions.append(session)
        birefnet, self._tree = sessions
        # Trả bộ nhớ đệm sau mỗi lượt để hai model không tràn sang RAM trên GPU 4 GB.
        self._run_options = ort.RunOptions()
        self._run_options.add_run_config_entry("memory.enable_memory_arena_shrinkage", "gpu:0")

        def salient(image):
            peak = max(1, max(high for _, high in image.getextrema()))
            score = 1 / (1 + np.exp(-np.clip(_run(birefnet, image, peak, self._run_options)[0], -50, 50)))
            score = (score - score.min()) / max(float(np.ptp(score)), 1e-8)
            mask = Image.fromarray((score * 255).astype(np.uint8))
            return np.asarray(mask.resize(image.size, Image.Resampling.LANCZOS), np.float32) / 255

        self._salient = salient

    def segment(self, image: Image.Image) -> SegmentationResult:
        """Giữ nguyên kích thước; trả mask mềm và ảnh RGBA, chưa lưu ra đĩa."""
        if image.width * image.height > MAX_PIXELS:
            raise ValueError("Ảnh vượt giới hạn 25 triệu pixel.")
        oriented = ImageOps.exif_transpose(image).convert("RGBA")
        background = Image.new("RGBA", oriented.size, "white")
        original = Image.alpha_composite(background, oriented).convert("RGB")

        started = perf_counter()
        alpha = fuse(self._salient(original), _run(self._tree, original, options=self._run_options),
                     np.asarray(original),
                     lambda scene: self._salient(Image.fromarray(scene)))
        mask = Image.fromarray(np.rint(alpha * 255).astype(np.uint8))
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
        ("Tree / checkerboard = transparent", checker),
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
    parser.add_argument("--device", choices=DEVICES, default="auto",
                        help="auto (mặc định) dùng GPU nếu có, không thì CPU.")
    args = parser.parse_args()
    if not args.image.is_file():
        parser.error(f"Không tìm thấy ảnh: {args.image}")
    if args.threads < 1:
        parser.error("--threads phải lớn hơn hoặc bằng 1.")

    try:
        image = load_image(args.image)
        print(f"Ảnh: {args.image.resolve()} ({image.width}x{image.height})", flush=True)
        print("Đang nạp model; dùng lại cache nếu đã có...", flush=True)
        segmenter = TreeSegmenter(threads=args.threads, device=args.device)
        print(f"Tải/nạp model trên {segmenter.device.upper()}: {segmenter.load_seconds:.2f}s. "
              "Đang tách nền...", flush=True)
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
