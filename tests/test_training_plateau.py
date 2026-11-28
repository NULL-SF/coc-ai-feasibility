import unittest
from training.layout_exploration import training_has_plateaued

class TrainingPlateauTests(unittest.TestCase):
    def test_rising_training_rate_prevents_validation_only_stop(self):
        rows=[dict(cases=128,three_stars=40)]*16+[dict(cases=128,three_stars=44)]*16
        self.assertFalse(training_has_plateaued(rows,16,.01))
        self.assertTrue(training_has_plateaued(rows[:16]*2,16,.01))
        self.assertFalse(training_has_plateaued(rows[:16],16,.01))
        self.assertTrue(training_has_plateaued([],0,.01))

    def test_weighted_by_actual_cases(self):
        rows=[dict(cases=64,three_stars=16),dict(cases=128,three_stars=32),
              dict(cases=128,three_stars=40),dict(cases=64,three_stars=20)]
        self.assertFalse(training_has_plateaued(rows,2,.01))
