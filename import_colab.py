"""Import canonical Colab SQLite into the Flask-compatible database WITHOUT re-extracting features."""
import sqlite3
import unicodedata
from pathlib import Path
from hashlib import sha256
from catalog import Catalog, species_name

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / 'Dataset_CSDLDPT_512-20261120T163644Z-1-001' / 'Dataset_CSDLDPT_512'
SOURCE = ROOT / 'reference' / 'colab_trees.db'
DEST = ROOT / 'instance' / 'trees.db'


def main():
    if not SOURCE.exists():
        raise FileNotFoundError(f'Thiếu file tham chiếu: {SOURCE}')
    catalogue = Catalog(DEST)
    con = sqlite3.connect(SOURCE)
    rows = con.execute('''SELECT i.row_index, i.split_type, i.filename, i.relative_path,
                                 i.species, i.sha256, f.hsv, f.hog, f.glcm
                          FROM images i JOIN image_features f ON f.image_id=i.id
                          ORDER BY i.split_type, i.row_index''').fetchall()
    assert len(rows) == 610
    paths = {unicodedata.normalize('NFC', p.relative_to(DATASET).as_posix()):p
             for p in DATASET.glob('*/*') if p.is_file()}
    with catalogue.write() as db:
        db.execute('DELETE FROM image_features')
        db.execute('DELETE FROM images')
        db.execute('DELETE FROM evaluation')
        for number, (idx, split, filename, rel, species, digest, hsv, hog, glcm) in enumerate(rows, 1):
            image_path = paths.get(unicodedata.normalize('NFC', rel))
            if image_path is None:
                raise ValueError(f'Không thấy ảnh tương ứng {rel}')
            actual_rel = image_path.relative_to(DATASET).as_posix()
            if not image_path.is_file() or sha256(image_path.read_bytes()).hexdigest() != digest:
                raise ValueError(f'Ảnh thiếu hoặc khác Colab: {rel}')
            db.execute('''INSERT INTO images (Tree_ID,File_Name,Species_Name,Width_px,Height_px,
                        File_Format,Relative_Path,split_type,row_index)
                        VALUES(?,?,?,?,?,?,?,?,?)''',
                       (image_path.stem,image_path.name,species_name(unicodedata.normalize("NFC", species)),512,512,'JPEG',actual_rel,split,idx))
            db.execute('''INSERT INTO image_features (Tree_ID,digest,HSV,HOG,GLCM)
                          VALUES(?,?,?,?,?)''',(image_path.stem,digest,hsv,hog,glcm))
    report = __import__('catalog').evaluate(catalogue)
    assert report['hits_combined'] == 156, report
    print(f"Imported {len(rows)} images, Precision@5={report['overall'][-1]:.8%}")

if __name__ == '__main__':
    main()
