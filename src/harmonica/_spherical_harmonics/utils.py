# Copyright (c) 2018 The Harmonica Developers.
# Distributed under the terms of the BSD 3-Clause License.
# SPDX-License-Identifier: BSD-3-Clause
#
# This code is part of the Fatiando a Terra project (https://www.fatiando.org)
#
"""
General utilities for spherical harmonics.
"""


def calculate_ideal_spacing(max_degree):
    """
    Estimate the ideal spacing for a spherical harmonic synthesis.

    Uses the sampling theorem of [DriscollHealy1994]_ which provides a number
    of points to discretize an expansion with :math:`N` maximum degree as
    :math:`l = 2N + 2`.

    Parameters
    ----------
    max_degree : int
        The maximum degree of the expansion.

    Returns
    -------
    spacing : float
        The spacing in degrees.
    """
    latitude_range = 180
    return latitude_range / (2 * max_degree + 2)
