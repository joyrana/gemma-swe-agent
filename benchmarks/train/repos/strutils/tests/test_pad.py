import unittest

from strutils.pad import pad_left


class PadTest(unittest.TestCase):
    def test_bad_fill(self):
        with self.assertRaises(ValueError):
            pad_left("x", 3, "ab")
