import unittest

from minicalc.stats import median


class StatsTest(unittest.TestCase):
    def test_median_odd(self):
        self.assertEqual(median([3, 1, 2]), 2.0)

    def test_median_even(self):
        self.assertEqual(median([4, 1, 3, 2]), 2.5)
