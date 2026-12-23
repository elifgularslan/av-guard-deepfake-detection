import unittest
import numpy as np
from .sync_check import held_out_sync


class SyncTests(unittest.TestCase):
    def setUp(self):
        self.x = np.array([-1.,-3.,-2.,-4.,-1.,-5.])
        self.y = np.array([1,0,1,0,1,0])
        self.fold = np.repeat([1,2,3],2)

    def test_held_out_labels_do_not_change_predictions(self):
        first = held_out_sync(self.x, self.y, self.fold, self.fold)
        self.y[:2] = 1-self.y[:2]
        second = held_out_sync(self.x, self.y, self.fold, self.fold)
        np.testing.assert_allclose(first[:2], second[:2])

    def test_group_leak(self):
        with self.assertRaises(ValueError):
            held_out_sync(self.x, self.y, self.fold, np.zeros(6))

    def test_missing_class(self):
        with self.assertRaises(ValueError):
            held_out_sync(self.x, np.zeros(6), self.fold, self.fold)
