from contextlib import redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest

import geopandas as gpd
import pandas as pd
import pyarrow.parquet as pq
from shapely.geometry import box


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('setup_data', ROOT / 'scripts/setup_data.py')
setup = importlib.util.module_from_spec(spec)
spec.loader.exec_module(setup)


class SetupDataTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.output = io.StringIO()
        self.redirect = redirect_stdout(self.output)
        self.redirect.__enter__()
        self.addCleanup(self.redirect.__exit__, None, None, None)

    def parquet_inputs(self):
        buildings = self.root / 'data/buildings'
        buildings.mkdir(parents=True)
        frame = gpd.GeoDataFrame({
            'height_roo': [50.], 'ground_ele': [5.], 'doitt_id': [1], 'bin': [3000001],
            'base_bbl': ['1'], 'feature_co': [2100],
        }, geometry=[box(-73.99, 40.69, -73.98, 40.70)], crs=4326)
        frame.to_parquet(buildings / setup.FOOTPRINTS, write_covering_bbox=True)
        pd.DataFrame({name: [1] for name in [
            'Bin', 'House No', 'Street Name', 'Borough', 'Permit Status',
            'Estimated Job Costs', 'Latitude', 'Longitude',
        ]}).to_parquet(buildings / setup.PERMITS)

    def test_missing_data_reports_incomplete(self):
        self.assertEqual(setup.check_data(self.root), 1)
        self.assertIn('INCOMPLETE: Height impact', self.output.getvalue())

    def test_complete_setup_and_optional_permits(self):
        self.parquet_inputs()
        self.assertEqual(setup.check_data(self.root), 0)
        (self.root / 'data/buildings' / setup.PERMITS).unlink()
        self.assertEqual(setup.check_data(self.root), 1)
        self.assertIn('READY: Height impact\n', self.output.getvalue())
        self.assertIn('INCOMPLETE: Height impact with permit overlays', self.output.getvalue())

    def test_parquet_schema_crs_and_covering(self):
        self.parquet_inputs()
        path = self.root / 'data/buildings' / setup.FOOTPRINTS
        table = pq.read_table(path)
        with self.assertRaisesRegex(ValueError, 'Missing columns'):
            setup.check_parquet(path, ['missing'])
        original = dict(table.schema.metadata)
        for change, error in [
            ({'crs': None}, 'CRS is unknown'),
            ({'crs': 'EPSG:2263'}, 'WGS84'),
            ({'covering': {}}, 'covering metadata'),
            ({'covering': {'bbox': {key: ['absent', key] for key in ['xmin', 'ymin', 'xmax', 'ymax']}}}, None),
        ]:
            metadata = dict(original)
            geo = json.loads(metadata[b'geo'])
            geo['columns']['geometry'].update(change)
            metadata[b'geo'] = json.dumps(geo).encode()
            pq.write_table(table.replace_schema_metadata(metadata), path)
            with self.subTest(change=change):
                if error:
                    with self.assertRaisesRegex(ValueError, error):
                        setup.check_parquet(path, ['geometry'], geographic=True)
                else:
                    with self.assertRaises(KeyError):
                        setup.check_parquet(path, ['geometry'], geographic=True)


if __name__ == '__main__':
    unittest.main()
