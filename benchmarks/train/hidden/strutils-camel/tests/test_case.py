import unittest

from strutils.case import camel_to_snake, snake_to_camel


class CaseTest(unittest.TestCase):
    def test_camel_to_snake(self):
        self.assertEqual(camel_to_snake("helloWorld"), "hello_world")

    def test_snake_to_camel(self):
        self.assertEqual(snake_to_camel("hello_world"), "helloWorld")
        self.assertEqual(snake_to_camel("x"), "x")
