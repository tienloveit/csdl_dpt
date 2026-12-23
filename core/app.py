from base64 import b64encode
from contextlib import closing
from io import BytesIO
from math import ceil
import os
from pathlib import Path
from threading import Lock

import click
from flask import Flask, abort, render_template, request, send_from_directory
from werkzeug.exceptions import NotFound

from .catalog import Catalog, Index, evaluate, species_name
from .tree_segmentation import TreeSegmenter
from .vision import MAX_UPLOAD_BYTES, decode, extract, prepare, prepare_tree

PROJECT = Path(__file__).resolve().parents[1]
ORIGINAL_DATA = PROJECT / "Dataset_CSDLDPT_512-20261120T163644Z-1-001" / "Dataset_CSDLDPT_512"
DEFAULT_DATA = ORIGINAL_DATA.with_name("Dataset_CSDLDPT_512_tach_nen")
DEFAULT_DATABASE = PROJECT / "instance" / "trees_segmented.db"
PAGE_SIZE = 24


def create_app(dataset=None, database=None):
    app = Flask(
        __name__, template_folder=str(PROJECT / "templates"),
        static_folder=str(PROJECT / "static"), instance_path=str(PROJECT / "instance"),
    )
    root = Path(dataset or os.getenv("TREE_DATASET", DEFAULT_DATA)).resolve()
    catalog = Catalog(Path(database or os.getenv("TREE_DATABASE", DEFAULT_DATABASE)))
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES + 1024 * 1024
    app.extensions["tree_segmenter"] = None
    segmentation_lock = Lock()
    app.jinja_env.filters["label"] = species_name
    app.jinja_env.filters["percent"] = lambda value: f"{value:.2%}".replace(".", ",")
    app.jinja_env.filters["score"] = lambda value: f"{value:.3f}".replace(".", ",")

    def segment_query(image):
        # Nạp model khi có truy vấn hợp lệ đầu tiên, dùng lại cho các truy vấn sau.
        # Tuần tự hóa inference để tránh nhiều ảnh cùng chiếm RAM/CPU.
        with segmentation_lock:
            if app.extensions["tree_segmenter"] is None:
                app.extensions["tree_segmenter"] = TreeSegmenter()
            return app.extensions["tree_segmenter"].segment(image)

    def preview_image(image):
        buffer = BytesIO()
        image.save(buffer, "PNG")
        return b64encode(buffer.getvalue()).decode("ascii")

    def search_page(status=200, **context):
        counts = catalog.counts()
        featured = catalog.items("Acacia", limit=1) or catalog.items(limit=1)
        with closing(catalog.connect()) as db:
            database_count = db.execute("SELECT COUNT(*) FROM images WHERE split_type='database'").fetchone()[0]
        return render_template(
            "search.html", total=sum(counts.values()), groups=len(counts),
            database_count=database_count,
            featured=featured[0] if featured else None, **context,
        ), status

    @app.route("/", methods=["GET", "POST"])
    def search():
        if request.method == "GET":
            return search_page()
        upload = request.files.get("image")
        if not upload or not upload.filename:
            return search_page(400, error="Hãy chọn một ảnh JPEG hoặc PNG để tìm kiếm.")
        content = upload.read(MAX_UPLOAD_BYTES + 1)
        if len(content) > MAX_UPLOAD_BYTES:
            return search_page(413, error="Tệp ảnh vượt giới hạn 10 MB.")
        try:
            image = decode(content)
        except ValueError as error:
            return search_page(400, error=str(error))
        scope = request.form.get('scope', 'database')
        if scope not in ('database', 'all'):
            return search_page(400, error='Chế độ tìm kiếm không hợp lệ.')
        rows = catalog.feature_rows(scope)
        if not rows:
            return search_page(409, error="Kho ảnh đang trống. Hãy chạy lệnh nhập bộ ảnh trước.")
        try:
            segmented = segment_query(image)
            if segmented.mask.getbbox() is None:
                return search_page(422, error="Không tách được đối tượng trong ảnh. Hãy thử ảnh cây rõ hơn.")
            try:
                query, query_mask = prepare_tree(segmented.cutout, segmented.mask)
            except ValueError:
                return search_page(422, error="Không tách được đối tượng trong ảnh. Hãy thử ảnh cây rõ hơn.")
        except Exception:
            app.logger.exception("Không thể tách nền ảnh truy vấn")
            return search_page(503, error="Không thể tách nền ảnh lúc này. Vui lòng thử lại sau.")
        index = Index(rows)
        del rows
        results = index.search(extract(query, mask=query_mask))
        return search_page(
            results=results, preview=preview_image(query), scope=scope,
            original_preview=preview_image(prepare(image)),
            segmentation_seconds=segmented.inference_seconds,
        )

    @app.errorhandler(413)
    def upload_limit(_error):
        return search_page(413, error="Tệp ảnh vượt giới hạn 10 MB.")

    @app.get("/kho-anh")
    def gallery():
        counts = catalog.counts()
        label = request.args.get("loai")
        selected = species_name(label) if label else None
        if selected and selected not in counts:
            abort(404)
        total = sum(counts.values())
        matched = counts[selected] if selected else total
        pages = max(1, ceil(matched / PAGE_SIZE))
        page = min(pages, max(1, request.args.get("trang", 1, type=int)))
        items = catalog.items(selected, PAGE_SIZE, (page - 1) * PAGE_SIZE)
        return render_template(
            "gallery.html", counts=counts, selected=selected, total=total,
            matched=matched, items=items, page=page, pages=pages,
        )

    @app.get("/anh/<tree_id>")
    def media(tree_id):
        item = catalog.item(tree_id)
        if not item:
            abort(404)
        return send_from_directory(root, item.path)

    @app.get("/anh-goc/<tree_id>")
    def original_media(tree_id):
        item = catalog.item(tree_id)
        if not item:
            abort(404)
        relative_path = Path(item.path)
        for suffix in (".jpg", ".jpeg", ".png"):
            try:
                return send_from_directory(ORIGINAL_DATA, relative_path.with_suffix(suffix).as_posix())
            except NotFound:
                continue
        return send_from_directory(root, item.path)

    @app.get("/danh-gia")
    def metrics():
        return render_template("evaluation.html", report=catalog.report())

    @app.cli.command("import-images")
    def import_images():
        """Prevent accidental replacement of the exported Colab vectors."""
        raise click.ClickException(
            'Đã có vector chuẩn từ Colab. Không chạy nhập ảnh lại vì sẽ thay đổi benchmark. '
            'Nếu cần xây CSDL mới, dùng script import_colab.py và bộ export gốc.'
        )

    @app.cli.command("evaluate")
    @click.option("--stratified", is_flag=True, help="Chia 80/20 theo loài trên kho hiện tại.")
    def evaluate_images(stratified):
        """Compute Precision@5 for each configured descriptor."""
        try:
            report = evaluate(catalog, stratified=stratified)
        except ValueError as error:
            raise click.ClickException(str(error)) from error
        click.echo(f"Số lượt truy vấn: {report['queries']}")
        for method, score in zip(report["methods"], report["overall"], strict=True):
            click.echo(f"{method}: {score:.2%}")

    return app
