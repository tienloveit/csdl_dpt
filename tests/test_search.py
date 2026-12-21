"""Upload flow: segmentation precedes extraction and leaves the catalog intact."""
from io import BytesIO
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.app import create_app
from core.catalog import Catalog
from core.vision import DIMENSIONS, extract


class SearchTests(unittest.TestCase):
    def setUp(self):
        (ROOT / '.qa').mkdir(exist_ok=True)
        self.temp = TemporaryDirectory(dir=ROOT / '.qa')
        self.addCleanup(self.temp.cleanup)
        self.database = Path(self.temp.name) / 'trees.db'
        catalog = Catalog(self.database)
        vectors = [np.ones(d, dtype=np.float32).tobytes() for d in DIMENSIONS]
        with catalog.write() as db:
            for i in range(6):
                db.execute('''INSERT INTO images (
                    Tree_ID, File_Name, Species_Name, Width_px, Height_px,
                    File_Format, Relative_Path, split_type, row_index
                ) VALUES (?, ?, 'Acacia', 512, 512, 'JPEG', ?, 'database', ?)''',
                           (str(i), f'{i}.jpg', f'acacia/{i}.jpg', i))
                db.execute('INSERT INTO image_features VALUES (?, ?, ?, ?, ?)',
                           (str(i), f'digest-{i}', *vectors))
        self.app = create_app(dataset=self.temp.name, database=self.database)
        self.app.config['TESTING'] = True
        self.client = self.app.test_client()
        self.original_database = self.database.read_bytes()
        buffer = BytesIO()
        Image.new('RGB', (20, 10), (20, 150, 30)).save(buffer, 'PNG')
        self.upload = buffer.getvalue()

    def post_image(self, **fields):
        return self.client.post('/', data={
            'image': (BytesIO(self.upload), 'tree.png'), **fields,
        }, content_type='multipart/form-data')

    @staticmethod
    def segmentation_result():
        cutout = Image.new('RGBA', (20, 10), (20, 150, 30, 255))
        mask = Image.new('L', cutout.size, 255)
        mask.paste(0, (0, 0, 10, 10))
        cutout.putalpha(mask)
        return SimpleNamespace(cutout=cutout, mask=mask, inference_seconds=0.1)

    def test_segment_before_extract_and_reuse_model(self):
        segmenter = Mock()
        segmenter.segment.return_value = self.segmentation_result()
        with patch('core.app.TreeSegmenter', return_value=segmenter) as factory, \
                patch('core.app.extract', wraps=extract) as extractor:
            for scope in ('database', 'all'):
                response = self.post_image(scope=scope)
                self.assertEqual(response.status_code, 200)
                html = response.get_data(as_text=True)
                self.assertEqual(html.count('class="result-card"'), 5)
                self.assertIn('Sau tách nền', html)
                self.assertIn('Ảnh ban đầu', html)
                query = extractor.call_args.args[0]
                self.assertEqual(query.size, (512, 512))
                self.assertEqual(query.mode, 'RGB')
                self.assertEqual(query.getpixel((64, 256)), (0, 0, 0))
                self.assertEqual(query.getpixel((400, 256)), (20, 150, 30))
            factory.assert_called_once_with()
            self.assertEqual(segmenter.segment.call_count, 2)
            self.assertEqual(segmenter.segment.call_args.args[0].size, (20, 10))
        self.assertEqual(self.database.read_bytes(), self.original_database)

    def test_invalid_upload_and_scope_do_not_load_model(self):
        with patch('core.app.TreeSegmenter') as factory:
            self.assertEqual(self.client.post('/').status_code, 400)
            response = self.client.post('/', data={
                'image': (BytesIO(b'not-an-image'), 'tree.png'),
            }, content_type='multipart/form-data')
            self.assertEqual(response.status_code, 400)
            self.assertEqual(self.post_image(scope='invalid').status_code, 400)
            factory.assert_not_called()

    def test_segmentation_failure_does_not_search_unprocessed_image(self):
        segmenter = Mock()
        segmenter.segment.side_effect = RuntimeError('model unavailable')
        self.app.extensions['tree_segmenter'] = segmenter
        with self.assertLogs(self.app.logger, level='ERROR'), patch('core.app.extract') as extractor:
            response = self.post_image()
        self.assertEqual(response.status_code, 503)
        extractor.assert_not_called()
        self.assertEqual(self.database.read_bytes(), self.original_database)

    def test_empty_mask_does_not_search_black_image(self):
        result = self.segmentation_result()
        result.mask.paste(0, (0, 0, *result.mask.size))
        self.app.extensions['tree_segmenter'] = Mock(segment=Mock(return_value=result))
        with patch('core.app.extract') as extractor:
            response = self.post_image()
        self.assertEqual(response.status_code, 422)
        extractor.assert_not_called()


if __name__ == '__main__':
    unittest.main()
