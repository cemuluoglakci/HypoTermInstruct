import unittest
from searchUnexistent import Searcher


class TestSearchUnexistent(unittest.TestCase):
    def setUp(self):
        self.query = "True fg dfgh fhj sdfg sf"
    #testhere
    def test_queryExists(self):
        self.assertIsNotNone(self.query)

    def test_queryIsString(self):
        self.assertIsInstance(self.query, str)
    
    def test_queryIsNotEmpty(self):
        self.assertTrue(self.query)
        
    def test_searchReturnsResult(self):
        self.assertIsNotNone(Searcher().search(self.query))

    def test_searchReturnsDict(self):
        #print(search(self.query))
        self.assertIsInstance(Searcher().search(self.query), dict)
    
    #def test_searchReturnsResults(self):
    #    print(search(self.query))

if __name__ == "__main__":
    unittest.main()