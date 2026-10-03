import unittest

from minicalc.ranges import clamp


class RangesTest(unittest.TestCase):
    def test_invalid_bounds(self):
        with self.assertRaises(ValueError):
            clamp(1, 5, 0)
