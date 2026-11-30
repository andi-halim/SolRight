"""Check the supplied local datasets (read-only)."""
import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq
from pyproj import CRS


ROOT = Path(__file__).resolve().parents[1]
FOOTPRINTS = '09_NYC_Building_Footprints.parquet'
PERMITS = '26_dob_solar_approved_permits_11142026.parquet'


def check_parquet(path, columns, *, geographic=False):
    schema = pq.read_schema(path)
    missing = set(columns) - set(schema.names)
    if missing:
        raise ValueError('Missing columns: ' + ', '.join(sorted(missing)))
    if not geographic and 'geometry' not in columns:
        return
    geo = json.loads((schema.metadata or {}).get(b'geo', b'{}'))
    primary = geo.get('primary_column')
    if primary != 'geometry' or primary not in schema.names:
        raise ValueError('Expected GeoParquet metadata with primary column geometry')
    geometry = geo['columns'][primary]
    if geometry.get('encoding') != 'WKB':
        raise ValueError('Expected WKB geometry encoding')
    crs = geometry.get('crs', 'OGC:CRS84')
    if crs is None:
        raise ValueError('Geometry CRS is unknown')
    crs = CRS.from_user_input(crs)
    if geographic:
        if not crs.equals(CRS.from_epsg(4326), ignore_axis_order=True):
            raise ValueError('Footprints must use WGS84 longitude/latitude coordinates')
        bbox = geometry.get('covering', {}).get('bbox', {})
        for key in ('xmin', 'ymin', 'xmax', 'ymax'):
            fields = bbox.get(key)
            if not isinstance(fields, list) or not fields:
                raise ValueError('Missing GeoParquet bounding-box covering metadata')
            try:
                field = schema.field(fields[0])
                for child in fields[1:]:
                    field = field.type.field(child)
            except KeyError:
                raise ValueError(f'Bounding-box covering column {".".join(fields)} is not in the file') from None


def check_data(root=ROOT):
    root = Path(root)
    buildings = root / 'data/buildings'
    problems = {}

    def inspect(label, action):
        try:
            action()
        except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
            problems[label] = str(exc)
            print(f'FAIL {label}: {exc}')
            return False
        print(f'OK   {label}')
        return True

    footprints = inspect(FOOTPRINTS, lambda: check_parquet(buildings / FOOTPRINTS,
        ['geometry', 'height_roo', 'doitt_id', 'bin', 'base_bbl', 'feature_co', 'ground_ele'], geographic=True))
    permits = inspect(PERMITS, lambda: check_parquet(buildings / PERMITS,
        ['Bin', 'House No', 'Street Name', 'Borough', 'Permit Status',
         'Estimated Job Costs', 'Latitude', 'Longitude']))
    features = {
        'Building shadows / calculated solar preparation': footprints,
        'Height impact': footprints,
        'Height impact with permit overlays': footprints and permits,
    }
    for label, ready in features.items():
        print(f'{"READY" if ready else "INCOMPLETE"}: {label}')
    print('Checks cover schemas only; they do not certify geometry or solar caches.')
    return 1 if problems else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('check', help='Read-only check of the local data setup')
    parser.parse_args(argv)
    return check_data()


if __name__ == '__main__':
    raise SystemExit(main())
