"""Minimal, standalone reader for hyperspectral `.dat` cubes.

File layout this reader expects (checked at runtime):
    * 3 big-endian int32 header values: (n_x, n_y, n_bands), e.g. (640, 480, 100)
    * n_x * n_y * n_bands big-endian float32 values, ordered x-major:
      value[x, y, band]

The cube is returned as (height, width, bands) = (n_y, n_x, bands), rotated the
same way as the lab code this replaces (`np.rot90` of the (x, y, band) array),
so that masks drawn on the lab RGB preview line up with the cube.

This module only reads the file. It does not write, log or send anything.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

HEADER_COUNT = 3
MIN_VALUE = 1e-5  # negative / zero reflectance is clipped to this value
MAX_VALUE = 10.0  # implausibly large values are clipped to this value


def read_header(path: str | Path) -> tuple[int, int, int]:
    """Return (n_x, n_y, n_bands) from the first three big-endian int32 values."""
    header = np.fromfile(path, dtype=">i4", count=HEADER_COUNT)
    if header.size != HEADER_COUNT:
        raise ValueError(f"{path}: file is too short to contain a header.")
    n_x, n_y, n_bands = (int(v) for v in header)
    if min(n_x, n_y, n_bands) <= 0:
        raise ValueError(f"{path}: invalid header {header.tolist()}.")
    return n_x, n_y, n_bands


def read_cube(
    path: str | Path,
    first_band: int = 0,
    last_band: int | None = None,
) -> np.ndarray:
    """Read a cube as float32 array of shape (height, width, bands).

    `first_band` and `last_band` are inclusive 0-based band indices.
    """
    n_x, n_y, n_bands = read_header(path)
    values = np.fromfile(path, dtype=">f4", offset=4 * HEADER_COUNT)
    expected = n_x * n_y * n_bands
    if values.size != expected:
        raise ValueError(
            f"{path}: header says {n_x}x{n_y}x{n_bands}={expected} values, "
            f"file has {values.size}."
        )

    if last_band is None:
        last_band = n_bands - 1
    if not 0 <= first_band <= last_band < n_bands:
        raise ValueError(
            f"Band range {first_band}..{last_band} is outside 0..{n_bands - 1}."
        )

    cube = values.reshape(n_x, n_y, n_bands)[..., first_band : last_band + 1]
    cube = np.clip(cube, MIN_VALUE, MAX_VALUE).astype(np.float32)
    return np.ascontiguousarray(np.rot90(cube))
