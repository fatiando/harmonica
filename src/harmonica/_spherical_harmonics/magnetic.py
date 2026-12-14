# Copyright (c) 2018 The Harmonica Developers.
# Distributed under the terms of the BSD 3-Clause License.
# SPDX-License-Identifier: BSD-3-Clause
#
# This code is part of the Fatiando a Terra project (https://www.fatiando.org)
#
"""
Evaluation of magnetic fields from spherical harmonic coefficients.
"""

import choclo as cl
import numba
import numpy as np


@numba.jit(nopython=True, parallel=True)
def spherical_harmonics_magnetic_field(
    longitude,
    colatitude,
    normalized_radius,
    g,
    h,
    min_degree,
    max_degree,
    b_east,
    b_north_sph,
    b_radial,
):
    """
    Calculate a spherical harmonic expansion of a magnetic field.
    """
    n_data = longitude.size
    for i in numba.prange(n_data):
        cos_colat = np.cos(colatitude[i])
        sin_colat = np.sin(colatitude[i])
        # Have to allocate here because of the parallel loop. These are small
        # for low degree so not a huge time sink.
        p = np.empty_like(g)
        p_deriv = np.empty_like(g)
        cl.legendre.associated_function_schmidt(cos_colat, max_degree, p)
        cl.legendre.associated_function_schmidt_derivative(max_degree, p, p_deriv)
        # Pre-compute the sin and cos of longitude to avoid repeated
        # computation for every value of n. Use the recursive Chebyshev method
        # to calculate sin/cos(m lon) to save running trig functions. This
        # method is about 20% faster than running the sin and cos several
        # times. See:
        # https://en.wikipedia.org/wiki/List_of_trigonometric_identities
        cos_mlon = np.empty(max_degree + 1)
        sin_mlon = np.empty(max_degree + 1)
        cos_mlon[0] = 1
        sin_mlon[0] = 0
        cos_mlon[1] = np.cos(longitude[i])
        sin_mlon[1] = np.sin(longitude[i])
        for m in range(2, max_degree + 1):
            cos_mlon[m] = 2 * cos_mlon[1] * cos_mlon[m - 1] - cos_mlon[m - 2]
            sin_mlon[m] = 2 * cos_mlon[1] * sin_mlon[m - 1] - sin_mlon[m - 2]
        # Calculating the power like this results in about an 8% performance
        # boost. Not much but I'll take it.
        r_frac = normalized_radius[i] ** (min_degree - 1 + 2)
        for n in range(min_degree, max_degree + 1):
            r_frac *= normalized_radius[i]
            for m in range(n + 1):
                b_east[i] += r_frac * -m * g[n, m] * sin_mlon[m] * p[n, m]
                b_north_sph[i] += r_frac * g[n, m] * cos_mlon[m] * p_deriv[n, m]
                b_radial[i] += (n + 1) * r_frac * g[n, m] * cos_mlon[m] * p[n, m]
                if m > 0:
                    b_east[i] += r_frac * m * h[n, m] * cos_mlon[m] * p[n, m]
                    b_north_sph[i] += r_frac * h[n, m] * sin_mlon[m] * p_deriv[n, m]
                    b_radial[i] += (n + 1) * r_frac * h[n, m] * sin_mlon[m] * p[n, m]
        # The east component is singular at the poles. Set it to zero if close
        # to the poles to avoid this.
        if abs(sin_colat) < 1e-10:
            b_east[i] = 0
        else:
            b_east[i] *= -1 / sin_colat


@numba.jit(nopython=True, parallel=True)
def spherical_harmonics_magnetic_field_grid(
    longitude,
    colatitude,
    normalized_radius,
    g,
    h,
    min_degree,
    max_degree,
    b_east,
    b_north_sph,
    b_radial,
):
    """
    Calculate a spherical harmonic expansion of a magnetic field.
    """
    n_lon = longitude.size
    n_colat = colatitude.size
    # Pre-compute the sin and cos of longitude to avoid repeated computation.
    # Use the recursive Chebyshev method to calculate sin/cos(m lon) to save
    # running trig functions. See:
    # https://en.wikipedia.org/wiki/List_of_trigonometric_identities
    cos_mlon = np.empty((n_lon, max_degree + 1))
    sin_mlon = np.empty((n_lon, max_degree + 1))
    for j in numba.prange(n_lon):
        cos_mlon[j, 0] = 1
        sin_mlon[j, 0] = 0
        cos_mlon[j, 1] = np.cos(longitude[j])
        sin_mlon[j, 1] = np.sin(longitude[j])
        for m in range(2, max_degree + 1):
            cos_mlon[j, m] = (
                2 * cos_mlon[j, 1] * cos_mlon[j, m - 1] - cos_mlon[j, m - 2]
            )
            sin_mlon[j, m] = (
                2 * cos_mlon[j, 1] * sin_mlon[j, m - 1] - sin_mlon[j, m - 2]
            )
    for i in numba.prange(n_colat):
        cos_colat = np.cos(colatitude[i])
        sin_colat = np.sin(colatitude[i])
        # Have to allocate here because of the parallel loop. These are small
        # for low degree so not a huge time sink. Trying to allocate only once
        # per thread caused a slow down as well.
        p = np.empty_like(g)
        p_deriv = np.empty_like(g)
        cl.legendre.associated_function_schmidt(cos_colat, max_degree, p)
        cl.legendre.associated_function_schmidt_derivative(max_degree, p, p_deriv)
        for j in range(n_lon):
            r_frac = normalized_radius[i, j] ** (min_degree - 1 + 2)
            for n in range(min_degree, max_degree + 1):
                r_frac *= normalized_radius[i, j]
                for m in range(n + 1):
                    b_east[i, j] += r_frac * -m * g[n, m] * sin_mlon[j, m] * p[n, m]
                    b_north_sph[i, j] += (
                        r_frac * g[n, m] * cos_mlon[j, m] * p_deriv[n, m]
                    )
                    b_radial[i, j] += (
                        (n + 1) * r_frac * g[n, m] * cos_mlon[j, m] * p[n, m]
                    )
                    if m > 0:
                        b_east[i, j] += r_frac * m * h[n, m] * cos_mlon[j, m] * p[n, m]
                        b_north_sph[i, j] += (
                            r_frac * h[n, m] * sin_mlon[j, m] * p_deriv[n, m]
                        )
                        b_radial[i, j] += (
                            (n + 1) * r_frac * h[n, m] * sin_mlon[j, m] * p[n, m]
                        )
            # The east component is singular at the poles. Set it to zero if close
            # to the poles to avoid this.
            if abs(sin_colat) < 1e-10:
                b_east[i, j] = 0
            else:
                b_east[i, j] *= -1 / sin_colat
