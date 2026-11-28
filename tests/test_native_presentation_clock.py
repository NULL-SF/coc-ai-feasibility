"""Frame timing against calls to the pinned original bf8b80 scheduler."""
import json
import math
from pathlib import Path
import struct
import unittest
from coc_battle._legacy import NATIVE
from native_presentation_clock import NativePresentationClock


class NativePresentationClockTests(unittest.TestCase):
    def test_original_scheduler_float32_oracle(self):
        fixture=json.loads((Path(__file__).parent/'fixtures/native-presentation-clock.json').read_text())
        clock=NativePresentationClock(**fixture['defaults'])
        for row in fixture['rows']:
            with self.subTest(elapsed=row['elapsed']):
                frame=clock.begin(row['elapsed'])
                self.assertEqual(frame['ticks'],row['ticks'])
                clock.commit(frame['ticks'])
                self.assertEqual(struct.pack('<f',clock.accumulator),struct.pack('<f',row['accumulator']))

    def test_nonphysical_elapsed_is_rejected(self):
        fixture=json.loads((Path(__file__).parent/'fixtures/native-presentation-clock.json').read_text())
        for elapsed in [-1,math.inf,math.nan]:
            with self.subTest(elapsed=elapsed):
                clock=NativePresentationClock(**fixture['defaults'])
                with self.assertRaises(ValueError):clock.begin(elapsed)

    def test_logic_is_capped_but_visual_time_is_not(self):
        fixture=json.loads((Path(__file__).parent/'fixtures/native-presentation-clock.json').read_text())
        clock=NativePresentationClock(**fixture['defaults'])
        frame=clock.begin(.5)
        self.assertEqual(frame['ticks'],6)
        self.assertEqual(frame['real'],.5)
        self.assertEqual(frame['simulation'],.5)
