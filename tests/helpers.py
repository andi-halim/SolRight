"""Shared test fixtures. Importing this puts src/streamlit on the path, as Streamlit does at run time."""
from pathlib import Path
import sys

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import MultiPolygon, Polygon, box

from solright.roof_solar import cache_directory, day_times
from solright.shadows import STUDY_BOUNDS

ROOT = Path(__file__).resolve().parents[1]
HOME = str(ROOT / 'src/streamlit/Home.py')
sys.path.insert(0, str(ROOT / 'src/streamlit'))

# Fixture coordinates are drawn around (-73.987, 40.6905) and shifted to the current study area.
SHIFT = ((STUDY_BOUNDS[0] + STUDY_BOUNDS[2]) / 2 + 73.987, (STUDY_BOUNDS[1] + STUDY_BOUNDS[3]) / 2 - 40.6905)


def sample() -> gpd.GeoDataFrame:
    """Three footprints: building 1 (courtyard plus a second part, 100 ft), then zero and missing heights."""
    courtyard = Polygon([(-73.99, 40.69), (-73.989, 40.69), (-73.989, 40.691), (-73.99, 40.691)],
                        holes=[[(-73.9898, 40.6902), (-73.9892, 40.6902), (-73.9892, 40.6908), (-73.9898, 40.6908)]])
    frame = gpd.GeoDataFrame({'height_roo': [100., 0., None], 'doitt_id': [1, 2, 3], 'bin': [3000001, 3000002, 3000003],
        'base_bbl': ['a', 'b', 'c'], 'feature_co': [2100, 2100, 2100], 'ground_ele': [0., 0., 0.]},
        geometry=[MultiPolygon([courtyard, box(-73.988, 40.69, -73.9879, 40.6901)]),
                  box(-73.986, 40.69, -73.985, 40.691), box(-73.984, 40.69, -73.983, 40.691)], crs=4326)
    frame.geometry = frame.geometry.translate(*SHIFT)
    return frame


def sample_source(folder: str) -> Path:
    """Writes `sample()` as a footprint GeoParquet in `folder`."""
    source = Path(folder) / 'footprints.parquet'
    sample().to_parquet(source, write_covering_bbox=True)
    return source


def solar_cache(source: Path, irradiance: np.ndarray, sunlit: float = 1.) -> None:
    """Prepared annual and 2026-06-21 caches for building 1 (1400 kWh/m²; `irradiance` has 96 rows)."""
    cache = cache_directory(source)
    cache.mkdir(parents=True)
    pd.DataFrame({'doitt_id': [1], 'roof_area_m2': [100.], 'status': ['ok'],
                  'annual_kwh_m2': [1400.]}).to_parquet(cache / 'annual.parquet')
    times = day_times(pd.Timestamp('2026-06-21').date())
    np.savez_compressed(cache / 'day-2026-06-21.npz', ids=np.array([1]), valid=[True],
                        timestamps=times.as_unit('ms').asi8, irradiance=np.asarray(irradiance).reshape(96, 1),
                        sunlit=np.full((96, 1), sunlit))
