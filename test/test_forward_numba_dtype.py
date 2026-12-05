# Copyright (c) 2018 The Harmonica Developers.
# Distributed under the terms of the BSD 3-Clause License.
# SPDX-License-Identifier: BSD-3-Clause
#
# This code is part of the Fatiando a Terra project (https://www.fatiando.org)
#
"""
Test that Numba forward modelling functions do not recompile for different input dtypes.
"""

import bordado as bd
import numpy as np
import numpy.testing as npt
import pytest

from harmonica import (
    dipole_magnetic,
    point_gravity,
    prism_gravity,
    prism_magnetic,
    tesseroid_gravity,
)
from harmonica._forward.dipole import _jit_dipole_magnetic_component_cartesian_serial
from harmonica._forward.point import point_mass_cartesian_serial
from harmonica._forward.prisms.gravity import jit_prism_gravity_serial
from harmonica._forward.prisms.magnetic import _jit_prism_magnetic_component_serial
from harmonica._forward.tesseroid_gravity import jit_tesseroid_gravity_serial


@pytest.mark.use_numba
def test_prism_gravity_no_recompilation_across_input_dtypes():
    """Calling prism_gravity with int, float32, and float64 inputs should compile once."""
    coords_f64 = bd.grid_coordinates(
        (-10.0, 10.0, -10.0, 10.0), spacing=10.0, non_dimensional_coords=0.0
    )
    coords_f32 = tuple(c.astype(np.float32) for c in coords_f64)
    coords_int = tuple(c.astype(np.int64) for c in coords_f64)
    prism_int = [-10, 10, -10, 10, -20, -10]
    prism_f64 = [-10.0, 10.0, -10.0, 10.0, -20.0, -10.0]

    res_int = prism_gravity(
        coords_int, prism_int, density=10, field="g_z", parallel=False
    )
    n_sigs = len(jit_prism_gravity_serial.signatures)

    res_f64 = prism_gravity(
        coords_f64, prism_f64, density=10.0, field="g_z", parallel=False
    )
    assert len(jit_prism_gravity_serial.signatures) == n_sigs

    res_f32 = prism_gravity(
        coords_f32,
        np.array(prism_f64, dtype=np.float32),
        density=np.float32(10.0),
        field="g_z",
        parallel=False,
    )
    assert len(jit_prism_gravity_serial.signatures) == n_sigs

    npt.assert_allclose(res_int, res_f64)
    npt.assert_allclose(res_f32, res_f64)


@pytest.mark.use_numba
def test_prism_magnetic_no_recompilation_across_input_dtypes():
    """Calling prism_magnetic with int and float inputs should compile once."""
    coords_f64 = bd.grid_coordinates(
        (-10.0, 10.0, -10.0, 10.0), spacing=10.0, non_dimensional_coords=0.0
    )
    coords_int = tuple(c.astype(np.int64) for c in coords_f64)
    prism_int = [-10, 10, -10, 10, -20, -10]
    prism_f64 = [-10.0, 10.0, -10.0, 10.0, -20.0, -10.0]

    res_int = prism_magnetic(
        coords_int, prism_int, (1, 0, 0), field="b_e", parallel=False
    )
    n_sigs = len(_jit_prism_magnetic_component_serial.signatures)

    res_f64 = prism_magnetic(
        coords_f64, prism_f64, (1.0, 0.0, 0.0), field="b_e", parallel=False
    )
    assert len(_jit_prism_magnetic_component_serial.signatures) == n_sigs
    npt.assert_allclose(res_int, res_f64)


@pytest.mark.use_numba
def test_point_gravity_no_recompilation_across_input_dtypes():
    """Calling point_gravity with int and float inputs should compile once."""
    coords_f64 = (np.array([0.0, 10.0]), np.array([0.0, 10.0]), np.array([10.0, 10.0]))
    coords_int = tuple(c.astype(np.int64) for c in coords_f64)
    points_f64 = (np.array([0.0]), np.array([0.0]), np.array([-10.0]))
    points_int = tuple(p.astype(np.int64) for p in points_f64)

    res_int = point_gravity(
        coords_int, points_int, masses=100, field="g_z", parallel=False
    )
    n_sigs = len(point_mass_cartesian_serial.signatures)

    res_f64 = point_gravity(
        coords_f64, points_f64, masses=100.0, field="g_z", parallel=False
    )
    assert len(point_mass_cartesian_serial.signatures) == n_sigs
    npt.assert_allclose(res_int, res_f64)


@pytest.mark.use_numba
def test_dipole_magnetic_no_recompilation_across_input_dtypes():
    """Calling dipole_magnetic with int and float inputs should compile once."""
    coords_f64 = (np.array([0.0, 10.0]), np.array([0.0, 10.0]), np.array([10.0, 10.0]))
    coords_int = tuple(c.astype(np.int64) for c in coords_f64)
    dipoles_f64 = (np.array([0.0]), np.array([0.0]), np.array([-10.0]))
    dipoles_int = tuple(d.astype(np.int64) for d in dipoles_f64)

    res_int = dipole_magnetic(
        coords_int, dipoles_int, (1, 0, 0), field="b_e", parallel=False
    )
    n_sigs = len(_jit_dipole_magnetic_component_cartesian_serial.signatures)

    res_f64 = dipole_magnetic(
        coords_f64, dipoles_f64, (1.0, 0.0, 0.0), field="b_e", parallel=False
    )
    assert len(_jit_dipole_magnetic_component_cartesian_serial.signatures) == n_sigs
    npt.assert_allclose(res_int, res_f64)


@pytest.mark.use_numba
def test_tesseroid_gravity_no_recompilation_across_input_dtypes():
    """Calling tesseroid_gravity with int and float inputs should compile once."""
    coords_f64 = (np.array([0.0]), np.array([0.0]), np.array([6400e3]))
    coords_int = (np.array([0]), np.array([0]), np.array([6400000]))
    tess_int = [-1, 1, -1, 1, 6370000, 6371000]
    tess_f64 = [-1.0, 1.0, -1.0, 1.0, 6370e3, 6371e3]

    res_int = tesseroid_gravity(
        coords_int, tess_int, density=2670, field="g_z", parallel=False
    )
    n_sigs = len(jit_tesseroid_gravity_serial.signatures)

    res_f64 = tesseroid_gravity(
        coords_f64, tess_f64, density=2670.0, field="g_z", parallel=False
    )
    assert len(jit_tesseroid_gravity_serial.signatures) == n_sigs
    npt.assert_allclose(res_int, res_f64)
