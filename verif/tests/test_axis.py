import unittest
import verif.axis


class TestAxis(unittest.TestCase):
    def test_equal(self):
        self.assertEqual(verif.axis.No(), verif.axis.No())
        self.assertTrue(verif.axis.No() == verif.axis.No())
        self.assertFalse(verif.axis.No() != verif.axis.No())

    def test_pre_epoch_times(self):
        to_time = verif.util.date_to_unixtime
        times = [to_time(19040302), 0]
        for axis, expected in [
            (verif.axis.Year(), [to_time(19040101), 0]),
            (verif.axis.Month(), [to_time(19040301), 0]),
            (verif.axis.Week(), [to_time(19040229), to_time(19691229)]),
            (verif.axis.Day(), times),
            (verif.axis.Dayofyear(), [62, 1]),
            (verif.axis.Dayofmonth(), [2, 1]),
            (verif.axis.Monthofyear(), [3, 1]),
        ]:
            with self.subTest(axis=axis.name()):
                self.assertEqual(axis.compute_from_times(times).tolist(), expected)

    def test_unequal(self):
        self.assertFalse(verif.axis.No() == verif.axis.Location())
        self.assertFalse(verif.axis.No() == verif.axis.Time())
        self.assertTrue(verif.axis.No() != verif.axis.Location())
        self.assertTrue(verif.axis.No() != verif.axis.Time())


if __name__ == "__main__":
    unittest.main()
