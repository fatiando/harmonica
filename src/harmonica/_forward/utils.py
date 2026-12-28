# Copyright (c) 2018 The Harmonica Developers.
# Distributed under the terms of the BSD 3-Clause License.
# SPDX-License-Identifier: BSD-3-Clause
#
# This code is part of the Fatiando a Terra project (https://www.fatiando.org)
#
"""
Utilities for forward modelling.
"""

import contextlib

from scipy.spatial.transform import Rotation


def check_coordinate_system(
    coordinate_system, valid_coord_systems=("cartesian", "spherical", "geodetic")
):
    """
    Check if the coordinate system is a valid one.

    Parameters
    ----------
    coordinate_system : str
        Coordinate system to be checked.
    valid_coord_system : tuple or list (optional)
        Tuple or list containing the valid coordinate systems.
        Default (``cartesian``, ``spherical``).
    """
    if coordinate_system not in valid_coord_systems:
        msg = f"Coordinate system {coordinate_system} not recognized."
        raise ValueError(msg)


def initialize_progressbar(total, use_progressbar):
    """
    Generate an instance of ``numba_progress.ProgressBar``.

    This function is meant to be used within other forward modelling functions
    that have a ``progressbar`` optional argument.

    Parameters
    ----------
    total : int
        Number of iterations that will be assumed as the total for the
        :class:`numba_progress.ProgressBar`.
    use_progressbar : bool
        Whether to initialize a progressbar or not. If True, then the function
        will return None.

    Returns
    -------
    :class:`numba_progress.ProgressBar` or :class:`contextlib.nullcontext`
        Instance of :class:`numba_progress.ProgressBar` if ``use_progressbar``
        is True. Instance of :class:`contextlib.nullcontext` if
        ``use_progressbar`` is False.

    Raises
    ------
    ImportError
        If ``numba_progress`` is missing and ``use_progress`` is set to True.

    See Also
    --------
    :func:`harmonica.prism_gravity`

    Examples
    --------
    This function is meant to be used inside a context manager, like ``with``:

    >>> with initialize_progressbar(3, True) as progress_proxy:
    ...     for _ in range(3):
    ...        progress_proxy.update(3) # doctest: +SKIP

    >>> with initialize_progressbar(3, False) as progress_proxy:
    ...     print(progress_proxy is None) # doctest: +SKIP
    True

    """
    # Return None if progressbar is not desired
    if not use_progressbar:
        return contextlib.nullcontext()

    # Lazily load optional dependency
    try:
        from numba_progress import ProgressBar  # noqa: PLC0415
    except ModuleNotFoundError as original:  # pragma: nocover
        error = ImportError(
            "Cannot import the optional dependency 'numba_progress'. "
            "It must be installed to be able to show a progressbar."
        )  # pragma: nocover
        raise error from original  # pragma: nocover

    return ProgressBar(total=total)


def get_rotation_matrix(yaw, pitch, roll):
    """
    Build rotation matrix from yaw, pitch and roll angles.

    Generate a rotation matrix (V) from Tait-Bryan intrinsic angles:
    yaw, pitch, and roll.

    Parameters
    ----------
    yaw : float
        Rotation about the vertical (Z) axis, in degrees.
    pitch : float
        Rotation about the northing (Y) axis, in degrees.
    roll : float
        Rotation about the easting (X) axis, in degrees.

    Returns
    -------
    V : (3, 3) array
        Rotation matrix that transforms coordinates from the local ellipsoid-aligned
        frame to the global coordinate system.

    Notes
    -----
    The rotations are applied in the following order: (ZŶX).
    Yaw (Z) and roll (X) rotations are done using the right-hand rule. Rotations for the
    pitch (Ŷ) are carried out in the opposite direction, so positive pitch *lifts* the
    easting axis.

    This rotation matrix allows to apply rotations from the local coordinate system of
    the ellipsoid into the global coordinate system (easting, northing, upward).
    """
    # using scipy rotation package
    # this produces the local to global rotation matrix (or what would be
    # defined as r.T from global to local)
    # Use capitalized axes for intrinsic rotations.
    m = Rotation.from_euler("ZYX", [yaw, -pitch, roll], degrees=True)
    v = m.as_matrix()

    return v
