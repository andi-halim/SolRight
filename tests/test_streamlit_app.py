"""Building shadows page controls; the chat on this page is tested in test_solar_chat_app.py."""
from datetime import date
import tempfile
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from solright.shadows import STUDY_BOUNDS
from helpers import HOME, ROOT, sample_source
import shadow_view


class AppTests(unittest.TestCase):
    def setUp(self):
        self.app = AppTest.from_file(HOME, default_timeout=30)

    def test_solstice_controls_and_area_validation(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(shadow_view, 'SOURCE', sample_source(folder)):
            at = self.app.switch_page('app_pages/shadow_simulation.py').run()
            self.assertFalse(at.exception)
            self.assertEqual(at.toggle(key='shadow_live').value, True)
            at.button(key='shadow_winter').click().run()
            self.assertFalse(at.exception)
            winter = at.date_input(key='shadow_date').value
            assert isinstance(winter, date)
            self.assertEqual(winter.month, 12)
            at.button(key='shadow_summer').click().run()
            self.assertFalse(at.exception)
            summer = at.date_input(key='shadow_date').value
            assert isinstance(summer, date)
            self.assertEqual(summer.month, 6)
            at.selectbox(key='shadow_area').set_value('NYC area').run()
            self.assertFalse(at.exception)
            at.number_input(key='shadow_west').set_value(0.0)
            at.button(key='shadow_load').click().run()
            self.assertFalse(at.exception)
            self.assertTrue(at.error)
            self.assertEqual(at.session_state.shadow_bounds, STUDY_BOUNDS)

    def test_missing_footprints_show_error(self):
        with patch.object(shadow_view, 'SOURCE', ROOT / 'missing-footprints.parquet'):
            at = self.app.switch_page('app_pages/shadow_simulation.py').run()
            self.assertFalse(at.exception)
            self.assertTrue(at.error)


if __name__ == '__main__':
    unittest.main()
