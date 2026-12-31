"""Negative checks for the current desk. Run with python research/test_desk.py."""
import json
import unittest
from check import root, validate


class DeskTest(unittest.TestCase):
    def setUp(self):
        self.data = json.loads((root / 'research/desk.json').read_text())

    def reject(self, **change):
        self.data['work'][0].update(change)
        with self.assertRaises(ValueError):
            validate(self.data)

    def test_cycle(self):
        self.reject(needs=['W04'])

    def test_no_record(self):
        self.reject(source='missing.md')

    def test_unreviewed(self):
        self.reject(state='Running')

    def test_drift(self):
        self.reject(state='Active', decision='D03')

    def test_incomplete_dependency(self):
        self.reject(state='Active', needs=['W05','W06','W08','W09','W07','W02'])

    def test_score(self):
        self.data['experiments'][0]['gains'][0] += 0.001
        with self.assertRaises(ValueError):
            validate(self.data)


if __name__ == '__main__':
    unittest.main()
