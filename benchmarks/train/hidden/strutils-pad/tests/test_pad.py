import unittest

from strutils.pad import pad_left


class PadTest(unittest.TestCase):
    def test_bad_fill(self):
        with self.assertRaises(ValueError):
            pad_left("x", 3, "ab")

    def test_pad_left(self):
        self.assertEqual(pad_left("7", 3, "0"), "007")
        self.assertEqual(pad_left("long", 2), "long")
