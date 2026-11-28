"""Solar controls use cached numbers without starting analysis on page load."""
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from streamlit.testing.v1 import AppTest

from helpers import HOME, sample_source, solar_cache
import shadow_view


class SolarAppTests(unittest.TestCase):
    def test_annual_timestamp_and_unprepared_date(self):
        with tempfile.TemporaryDirectory() as folder:
            source = sample_source(folder)
            solar_cache(source, np.full(96, 500.), sunlit=.75)
            with patch.object(shadow_view, 'SOURCE', source), \
                 patch('solright.roof_solar.prepare', side_effect=AssertionError('no automatic preparation')):
                at = AppTest.from_file(HOME, default_timeout=30).run()
                at.switch_page('app_pages/shadow_simulation.py').run()
                self.assertFalse(at.exception)
                self.assertEqual(at.segmented_control(key='shadow_color_mode').value, 'Annual clear-sky')
                at.segmented_control(key='shadow_color_mode').set_value('Selected time').run()
                self.assertFalse(at.exception)
                self.assertFalse(any(b.key == 'shadow_prepare_day' for b in at.button))
                at.button(key='shadow_winter').click().run()
                self.assertFalse(at.exception)
                self.assertTrue(at.button(key='shadow_prepare_day'))
                self.assertEqual(at.segmented_control(key='shadow_color_mode').options, ['Annual clear-sky', 'Selected time'])


if __name__ == '__main__':
    unittest.main()
