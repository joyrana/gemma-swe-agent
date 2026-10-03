import unittest

from minicalc.text import word_count


class TextTest(unittest.TestCase):
    def test_word_count(self):
        self.assertEqual(word_count("a b  c"), 3)
