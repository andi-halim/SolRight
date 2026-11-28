"""Solar chat in the real page script: joins, result snapshots, map focus, caching and failures."""
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from streamlit.testing.v1 import AppTest

from solright.shadows import STUDY_BOUNDS
from solright.solar_queries import execute_tool
from helpers import HOME, sample_source, solar_cache
import shadow_view
import solar_chat


def shadow_page() -> AppTest:
    at = AppTest.from_file(HOME, default_timeout=30).run()
    return at.switch_page('app_pages/shadow_simulation.py').run()


class SolarChatAppTests(unittest.TestCase):
    def test_calculated_query_snapshot_map_replay_and_collapsed_notes(self):
        with tempfile.TemporaryDirectory() as folder:
            source = sample_source(folder)
            irradiance = np.full(96, 100.)
            irradiance[48] = 500.
            solar_cache(source, irradiance)
            seen = []

            def answer(client, model, question, conversation, inventory, *, context):
                result = execute_tool('count_buildings', {'roof_area_above_m2': 1500,
                                      'irradiance_above_w_m2': 494}, inventory, context=context)
                seen.append(result)
                return 'One matching roof.', [], [result]

            with patch.object(shadow_view, 'SOURCE', source), patch.object(solar_chat, 'setting', return_value='test-local-model'), \
                 patch.object(solar_chat, 'get_client'), patch.object(solar_chat, 'answer_question', side_effect=answer) as model, \
                 patch('solright.roof_solar.prepare', side_effect=AssertionError('no automatic preparation')):
                at = shadow_page()
                self.assertFalse(at.exception)
                notes = next(expander for expander in at.expander if expander.label == 'About this local assistant')
                self.assertFalse(notes.proto.expanded)
                self.assertTrue(any('test-local-model' in item.value and '24 GB' in item.value for item in at.markdown))
                at.chat_input(key='solar_prompt').set_value('Area above 1500 and irradiance above 494?').run()
                self.assertFalse(at.exception)
                self.assertEqual(seen[0]['total_matches'], 1)
                self.assertIn('12:00', seen[0]['context']['time_label'])
                self.assertEqual(at.session_state.solar_chat['records'], [])  # Counts reach the map only on request.
                self.assertEqual(at.session_state.solar_chat['messages'][-1]['results'][0]['map_building_ids'], ['1'])
                at.session_state['shadow_map'] = {'slot': 49}
                at.run()
                before = at.session_state.shadow_camera_command
                at.button(key='solar_show_results').click().run()
                self.assertFalse(at.exception)
                self.assertEqual([row['building_id'] for row in at.session_state.solar_chat['records']], ['1'])
                self.assertEqual(at.session_state.shadow_camera_command, before + 1)
                self.assertEqual(model.call_count, 1)
                at.chat_input(key='solar_prompt').set_value('Repeat at the current time').run()
                self.assertFalse(at.exception)
                self.assertEqual(seen[-1]['total_matches'], 0)
                self.assertIn('12:15', seen[-1]['context']['time_label'])
                at.button(key='solar_reset').click().run()
                self.assertFalse(at.exception)
                self.assertEqual(at.session_state.solar_chat['messages'], [])

    def test_roof_area_suggestion_answer_is_cached(self):
        question = 'How many buildings have roof areas above 500 square meters?'
        self.addCleanup(solar_chat.cached_answer.clear)
        with tempfile.TemporaryDirectory() as folder:
            source = sample_source(folder)

            def answer(client, model, question, conversation, inventory, *, context):
                result = execute_tool('count_buildings', {'roof_area_above_m2': 500}, inventory, context=context)
                return 'Matching roofs.', [], [result]

            with patch.object(shadow_view, 'SOURCE', source), patch.object(solar_chat, 'setting', return_value='test-local-model'), \
                 patch.object(solar_chat, 'get_client'), patch.object(solar_chat, 'answer_question', side_effect=answer) as model:
                at = shadow_page()
                for _ in range(2):
                    at.pills(key='solar_suggestion').set_value(question).run()
                    self.assertFalse(at.exception)
                    self.assertEqual(at.session_state.solar_chat['messages'][-1]['content'], 'Matching roofs.')
                    at.button(key='solar_reset').click().run()
                self.assertEqual(model.call_count, 1)

    def test_ranked_results_focus_failures_and_scene_change(self):
        with tempfile.TemporaryDirectory() as folder:
            source = sample_source(folder)
            with patch.object(shadow_view, 'SOURCE', source), patch.object(solar_chat, 'setting', return_value='local'), \
                 patch.object(solar_chat, 'get_client'):
                at = shadow_page()
                self.assertFalse(at.exception)
                scene = shadow_view.cached_scene(str(source), STUDY_BOUNDS, shadow_view.source_stamp())
                self.assertIsNone(solar_chat.results_camera(scene.spec, ['missing']))
                result = execute_tool('get_top_buildings', {'metric': 'roof_area_m2', 'limit': 2}, scene.spec['buildingInfo'])
                with patch.object(solar_chat, 'answer_question', return_value=('Here are the roofs.', [], [result])) as answer:
                    at.chat_input(key='solar_prompt').set_value('Top roofs').run()
                    self.assertFalse(at.exception)
                    self.assertEqual(answer.call_count, 1)
                    self.assertEqual(len(at.dataframe), 1)
                    self.assertEqual(solar_chat.focus_camera(scene.spec, result['records'][0]['building_id'])['zoom'], 17)
                    at.button(key='solar_focus').click().run()
                    self.assertFalse(at.exception)
                    self.assertEqual(at.session_state.shadow_camera['zoom'], 17)
                    at.button(key='shadow_winter').click().run()
                    self.assertEqual(len(at.session_state.solar_chat['messages']), 2)  # A date change keeps the chat.
                with patch.object(solar_chat, 'answer_question', side_effect=ValueError('model offline')):
                    at.chat_input(key='solar_prompt').set_value('Count roofs').run()
                    self.assertFalse(at.exception)
                    self.assertTrue(at.error)
                    self.assertEqual(at.session_state.solar_chat['conversation'], [])
                with patch.object(solar_chat, 'setting', return_value=''):
                    at.run()
                    self.assertTrue(at.chat_input(key='solar_prompt').disabled)
                old_scene_id = at.session_state.solar_chat['scene_id']
                at.session_state.solar_chat['records'] = result['records']
                at.session_state.solar_chat['messages'] = [{'role': 'assistant', 'content': 'Old area'}]
                source.touch()
                at.run()
                self.assertNotEqual(at.session_state.solar_chat['scene_id'], old_scene_id)
                self.assertEqual(at.session_state.solar_chat['records'], [])
                self.assertEqual(at.session_state.solar_chat['messages'], [])


if __name__ == '__main__':
    unittest.main()
