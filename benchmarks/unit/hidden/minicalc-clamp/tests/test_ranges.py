import unittest

from minicalc.ranges import clamp


class RangesTest(unittest.TestCase):
    def test_invalid_bounds(self):
        with self.assertRaises(ValueError):
            clamp(1, 5, 0)

    def test_clamp(self):
        self.assertEqual(clamp(5, 0, 10), 5)
        self.assertEqual(clamp(-1, 0, 10), 0)
        self.assertEqual(clamp(11, 0, 10), 10)
