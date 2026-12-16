"""Tests for hsi_reader using small synthetic .dat files (no real data needed).

Run with:  python -m unittest discover -s tests -v
"""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hsi_reader import read_cube, read_header  # noqa: E402

N_X, N_Y, N_BANDS = 4, 3, 5


def write_dat(path: Path, cube_xyb: np.ndarray, header=None) -> None:
    """Write a cube indexed [x, y, band] in the big-endian .dat layout."""
    if header is None:
        header = cube_xyb.shape
    with open(path, "wb") as f:
        np.asarray(header, dtype=">i4").tofile(f)
        cube_xyb.astype(">f4").tofile(f)


def synthetic_cube() -> np.ndarray:
    """Every value is unique and inside the (1e-5, 10) clipping range."""
    idx = np.arange(N_X * N_Y * N_BANDS, dtype=np.float64).reshape(N_X, N_Y, N_BANDS)
    return (idx + 1) / 100.0


class ReadCubeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "fake_SpecCube.dat"

    def tearDown(self):
        self.tmp.cleanup()

    def test_header(self):
        write_dat(self.path, synthetic_cube())
        self.assertEqual(read_header(self.path), (N_X, N_Y, N_BANDS))

    def test_shape_and_pixel_positions(self):
        src = synthetic_cube()
        write_dat(self.path, src)
        cube = read_cube(self.path)
        self.assertEqual(cube.shape, (N_Y, N_X, N_BANDS))
        self.assertEqual(cube.dtype, np.float32)
        # np.rot90 on (x, y): output[row, col] == input[x=col, y=N_Y-1-row]
        for row in range(N_Y):
            for col in range(N_X):
                np.testing.assert_allclose(
                    cube[row, col], src[col, N_Y - 1 - row].astype(np.float32)
                )

    def test_band_range_is_inclusive(self):
        src = synthetic_cube()
        write_dat(self.path, src)
        cube = read_cube(self.path, first_band=1, last_band=3)
        self.assertEqual(cube.shape[-1], 3)
        np.testing.assert_allclose(cube[0, 0], src[0, N_Y - 1, 1:4].astype(np.float32))

    def test_clipping(self):
        src = synthetic_cube()
        src[0, 0, 0] = -3.0
        src[1, 1, 1] = 50.0
        write_dat(self.path, src)
        cube = read_cube(self.path)
        self.assertAlmostEqual(float(cube.min()), 1e-5, places=8)
        self.assertEqual(float(cube.max()), 10.0)

    def test_size_mismatch_raises(self):
        write_dat(self.path, synthetic_cube(), header=(N_X, N_Y + 1, N_BANDS))
        with self.assertRaises(ValueError):
            read_cube(self.path)

    def test_bad_band_range_raises(self):
        write_dat(self.path, synthetic_cube())
        with self.assertRaises(ValueError):
            read_cube(self.path, first_band=2, last_band=N_BANDS)

    def test_reader_has_no_side_effects(self):
        """Reading must not create any file (e.g. no usage log)."""
        write_dat(self.path, synthetic_cube())
        before = set(Path(self.tmp.name).rglob("*"))
        read_cube(self.path)
        self.assertEqual(set(Path(self.tmp.name).rglob("*")), before)


if __name__ == "__main__":
    unittest.main()
