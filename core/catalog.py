from collections import Counter, defaultdict
from collections.abc import Callable
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import sqlite3

import numpy as np

from .vision import DIMENSIONS, extract, prepare

TOP_K = 5
WEIGHTS = (0.3, 0.4, 0.3)
METHODS = ("HSV", "HOG", "GLCM", "Kết hợp")
ITEM_COLUMNS = "images.Tree_ID, Species_Name, Relative_Path, digest"
IMAGE_FEATURES = "images JOIN image_features USING (Tree_ID)"
SPECIES_NAMES = {
    "acacia": "Acacia", "baobab": "Baobab", "bạch_đàn": "Bạch đàn",
    "cây_liễu": "Liễu", "cây_phượng_vĩ": "Phượng vĩ", "mít": "Mít",
    "neem": "Neem", "sồi": "Sồi", "thông": "Thông", "xoài": "Xoài",
}


def species_name(label: str) -> str:
    return SPECIES_NAMES.get(label.casefold(), label.replace("_", " ").capitalize())


@dataclass(frozen=True)
class Item:
    tree_id: str
    label: str
    path: str
    digest: str


@dataclass(frozen=True)
class Match:
    item: Item
    scores: tuple[float, ...]
    total: float


def combined_score(scores):
    return sum(weight * value for weight, value in zip(WEIGHTS, scores, strict=True))


class Catalog:
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.write() as db:
            columns = {row[1] for row in db.execute("PRAGMA table_info(images)")}
            legacy = "label" in columns
            if legacy:
                db.execute("ALTER TABLE images RENAME TO images_legacy")
            db.execute("""
                CREATE TABLE IF NOT EXISTS images (
                    Tree_ID TEXT NOT NULL PRIMARY KEY,
                    File_Name TEXT NOT NULL,
                    Species_Name TEXT NOT NULL,
                    Width_px INTEGER NOT NULL,
                    Height_px INTEGER NOT NULL,
                    File_Format TEXT NOT NULL,
                    Relative_Path TEXT NOT NULL UNIQUE,
                    Source TEXT,
                    Original_Name TEXT,
                    split_type TEXT,
                    row_index INTEGER
                )
            """)
            db.execute("""
                CREATE INDEX IF NOT EXISTS images_species ON images(Species_Name, Tree_ID)
            """)
            db.execute("""
                CREATE TABLE IF NOT EXISTS image_features (
                    Tree_ID TEXT NOT NULL PRIMARY KEY REFERENCES images(Tree_ID) ON DELETE CASCADE,
                    digest TEXT NOT NULL,
                    HSV BLOB NOT NULL,
                    HOG BLOB NOT NULL,
                    GLCM BLOB NOT NULL
                )
            """)
            db.execute("""
                CREATE TABLE IF NOT EXISTS evaluation (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    payload TEXT NOT NULL
                )
            """)
            existing = {r[1] for r in db.execute('PRAGMA table_info(images)')}
            if 'split_type' not in existing:
                db.execute('ALTER TABLE images ADD COLUMN split_type TEXT')
            if 'row_index' not in existing:
                db.execute('ALTER TABLE images ADD COLUMN row_index INTEGER')
            if legacy:
                migrate_catalog(db)

    def connect(self):
        db = sqlite3.connect(self.path, timeout=60)
        db.execute("PRAGMA foreign_keys = ON")
        return db

    @contextmanager
    def write(self):
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            yield db

    def counts(self) -> dict[str, int]:
        with closing(self.connect()) as db:
            return dict(db.execute("""
                SELECT Species_Name, COUNT(*) FROM images GROUP BY Species_Name ORDER BY Species_Name
            """))

    def items(self, label=None, limit=24, offset=0) -> list[Item]:
        where = "WHERE Species_Name = ?" if label is not None else ""
        params = (label, limit, offset) if label is not None else (limit, offset)
        with closing(self.connect()) as db:
            rows = db.execute(
                f"SELECT {ITEM_COLUMNS} FROM {IMAGE_FEATURES} {where} ORDER BY images.Tree_ID LIMIT ? OFFSET ?",
                params,
            )
            return [Item(*row) for row in rows]

    def item(self, tree_id: str) -> Item | None:
        with closing(self.connect()) as db:
            row = db.execute(
                f"SELECT {ITEM_COLUMNS} FROM {IMAGE_FEATURES} WHERE images.Tree_ID = ?", (tree_id,),
            ).fetchone()
            return Item(*row) if row else None

    @staticmethod
    def read_features(db):
        return db.execute(f"""
            SELECT {ITEM_COLUMNS}, HSV, HOG, GLCM FROM {IMAGE_FEATURES} ORDER BY images.Tree_ID
        """).fetchall()

    def feature_rows(self, scope='database'):
        # Search only the fixed 488-image index by default, to match Colab.
        where = "WHERE split_type='database'" if scope == 'database' else ''
        order = 'ORDER BY row_index' if scope == 'database' else 'ORDER BY images.Tree_ID'
        with closing(self.connect()) as db:
            return db.execute(f"SELECT {ITEM_COLUMNS}, HSV, HOG, GLCM FROM {IMAGE_FEATURES} {where} {order}").fetchall()

    def report(self):
        with closing(self.connect()) as db:
            row = db.execute("SELECT payload FROM evaluation WHERE id = 1").fetchone()
            return json.loads(row[0]) if row else None


def migrate_catalog(db):
    rows = db.execute("SELECT tree_id, label, path, width, height FROM images_legacy")
    db.executemany(
        """INSERT INTO images (
            Tree_ID, File_Name, Species_Name, Width_px, Height_px, File_Format, Relative_Path
        ) VALUES (?, ?, ?, ?, ?, ?, ?)""",
        (
            (tree_id, path.rsplit("/", 1)[-1], species_name(label), width, height,
             "PNG" if path.lower().endswith(".png") else "JPEG", path)
            for tree_id, label, path, width, height in rows
        ),
    )
    db.execute("""
        INSERT INTO image_features (Tree_ID, digest, HSV, HOG, GLCM)
        SELECT tree_id, digest, hsv, hog, glcm FROM images_legacy
    """)
    db.execute("DROP TABLE images_legacy")


def import_dataset(
    root: Path, catalog: Catalog, progress: Callable[[int, int], None] | None = None,
) -> int:
    paths = sorted(
        path for folder in root.iterdir() if folder.is_dir()
        for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    if not paths:
        raise ValueError("Không tìm thấy ảnh trong các thư mục loài.")
    if len({path.stem for path in paths}) != len(paths):
        raise ValueError("Tên ảnh phải cho mã Tree_ID duy nhất trên toàn bộ kho.")

    with catalog.write() as db:
        provenance = {
            (tree_id, digest): (source, original_name)
            for tree_id, digest, source, original_name in db.execute(f"""
                SELECT images.Tree_ID, digest, Source, Original_Name FROM {IMAGE_FEATURES}
                WHERE Source IS NOT NULL OR Original_Name IS NOT NULL
            """)
        }
        db.execute("DELETE FROM images")
        db.execute("DELETE FROM evaluation")
        for number, path in enumerate(paths, 1):
            try:
                data = path.read_bytes()
                image = prepare(data)
                features = extract(image)
            except (OSError, ValueError) as error:
                raise ValueError(f"{path.relative_to(root)} — {error}") from error
            digest = sha256(data).hexdigest()
            file_format = "PNG" if data.startswith(b"\x89PNG\r\n\x1a\n") else "JPEG"
            db.execute(
                """INSERT INTO images (
                    Tree_ID, File_Name, Species_Name, Width_px, Height_px,
                    File_Format, Relative_Path, Source, Original_Name
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    path.stem, path.name, species_name(path.parent.name), *image.size,
                    file_format, path.relative_to(root).as_posix(),
                    *provenance.get((path.stem, digest), (None, None)),
                ),
            )
            db.execute(
                "INSERT INTO image_features (Tree_ID, digest, HSV, HOG, GLCM) VALUES (?, ?, ?, ?, ?)",
                (path.stem, digest, *(vector.tobytes() for vector in features)),
            )
            if progress:
                progress(number, len(paths))
    return len(paths)


class Index:
    """Read the original feature BLOBs, preserving benchmark row order."""
    def __init__(self, rows):
        self.items = [Item(*row[:4]) for row in rows]
        self.matrices = tuple(
            np.stack([np.frombuffer(row[column], dtype=np.float32) for row in rows])
            if rows else np.empty((0, dimension), dtype=np.float32)
            for column, dimension in enumerate(DIMENSIONS, start=4)
        )

    def search(self, features):
        from sklearn.metrics.pairwise import cosine_similarity
        from sklearn.preprocessing import normalize
        if not self.items:
            return []
        parts = [cosine_similarity(
            normalize(np.asarray(vector, dtype=np.float32).reshape(1, -1)),
            normalize(matrix)
        )[0] for vector, matrix in zip(features, self.matrices)]
        total = WEIGHTS[0]*parts[0] + WEIGHTS[1]*parts[1] + WEIGHTS[2]*parts[2]
        rank = np.argsort(-total, kind='stable')[:TOP_K]
        return [Match(self.items[i], tuple(float(g[i]) for g in parts), float(total[i])) for i in rank]


def evaluate(catalog: Catalog, *, stratified=False):
    """Measure Precision@5 using the stored Colab split or a new stratified split."""
    from sklearn.metrics.pairwise import cosine_similarity
    from sklearn.preprocessing import normalize
    if stratified:
        from sklearn.model_selection import train_test_split

        rows = catalog.feature_rows('all')
        rows_d, rows_q = train_test_split(
            rows, test_size=0.2, random_state=42, stratify=[row[1] for row in rows],
        )
        if len(rows_d) < TOP_K:
            raise ValueError(f'Cần ít nhất {TOP_K} ảnh trong tập tìm kiếm để đánh giá.')
    else:
        with closing(catalog.connect()) as db:
            rows_q = db.execute(f"""SELECT {ITEM_COLUMNS}, HSV, HOG, GLCM FROM {IMAGE_FEATURES}
                WHERE split_type='query' ORDER BY row_index""").fetchall()
            rows_d = db.execute(f"""SELECT {ITEM_COLUMNS}, HSV, HOG, GLCM FROM {IMAGE_FEATURES}
                WHERE split_type='database' ORDER BY row_index""").fetchall()
        if (len(rows_q), len(rows_d)) != (122,488):
            raise ValueError('Phải có đúng 122 query và 488 database theo split của Colab.')
    q = Index(rows_q); d = Index(rows_d)
    sims = [cosine_similarity(normalize(qm), normalize(dm))
            for qm, dm in zip(q.matrices, d.matrices)]
    combined = WEIGHTS[0]*sims[0] + WEIGHTS[1]*sims[1] + WEIGHTS[2]*sims[2]
    labels_q = np.array([x.label for x in q.items]); labels_d = np.array([x.label for x in d.items])
    all_sim = sims + [combined]
    sort_kind = 'stable' if stratified else None
    order = [np.argsort(-m, axis=1, kind=sort_kind)[:,:TOP_K] for m in all_sim]
    per_label = []
    for label in sorted(set(labels_q)):
        selected = np.flatnonzero(labels_q == label)
        prec = [float((labels_d[o[selected]] == label).sum() / (len(selected)*TOP_K)) for o in order]
        per_label.append({'label':label,'queries':len(selected),'precision':prec})
    overall = [float((labels_d[o] == labels_q[:,None]).sum() / (len(labels_q)*TOP_K)) for o in order]
    report = {'queries':len(rows_q),'database':len(rows_d), 'methods':list(METHODS),
              'overall':overall, 'per_label':per_label,
              'macro':np.mean([r['precision'] for r in per_label],axis=0).tolist(),
              'protocol':'Colab cố định: 122 ảnh Query, 488 ảnh Database, random_state=42',
              'hits_combined':int((labels_d[order[-1]]==labels_q[:,None]).sum())}
    if stratified:
        report['protocol'] = 'Chia 80/20 theo loài trên kho hiện tại, random_state=42'
        report['stratified'] = True
    with catalog.write() as db:
        db.execute('INSERT OR REPLACE INTO evaluation VALUES (1, ?)',(json.dumps(report),))
    return report
