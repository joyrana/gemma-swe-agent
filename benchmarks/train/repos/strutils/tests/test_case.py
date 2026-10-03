import unittest

from strutils.case import camel_to_snake


class CaseTest(unittest.TestCase):
    def test_camel_to_snake(self):
        self.assertEqual(camel_to_snake("helloWorld"), "hello_world")
