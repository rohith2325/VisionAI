import unittest

from vision.inference import ObjectActionExtractor


class TestObjectActionExtractor(unittest.TestCase):

    def setUp(self):
        self.extractor = ObjectActionExtractor()

    def test_extract_returns_list(self):
        result = self.extractor.extract(
            "A man holding a cell phone in his hand"
        )
        self.assertIsInstance(result, list)

    def test_extract_empty_caption(self):
        result = self.extractor.extract("")
        self.assertIsInstance(result, list)

    def test_extract_returns_strings(self):
        result = self.extractor.extract(
            "A person holding a phone"
        )
        self.assertTrue(all(isinstance(item, str) for item in result))


if __name__ == "__main__":
    unittest.main()