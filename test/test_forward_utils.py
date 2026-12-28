# Copyright (c) 2018 The Harmonica Developers.
# Distributed under the terms of the BSD 3-Clause License.
# SPDX-License-Identifier: BSD-3-Clause
#
# This code is part of the Fatiando a Terra project (https://www.fatiando.org)
#
"""
Test utils functions for forward modelling.
"""

import pytest

from harmonica._forward.utils import (
    check_coordinate_system,
    initialize_progressbar,
)

try:
    from numba_progress import ProgressBar
except ImportError:  # pragma: no cover
    ProgressBar = None


def test_check_coordinate_system():
    """Check if invalid coordinate system is passed to _check_coordinate_system."""
    invalid_coord_system = "this-is-not-a-valid-coordinate-system"
    msg = f"Coordinate system {invalid_coord_system} not recognized"
    with pytest.raises(ValueError, match=msg):
        check_coordinate_system(invalid_coord_system)


@pytest.mark.skipif(ProgressBar is None, reason="requires numba_progress")
@pytest.mark.parametrize("use_progressbar", [True, False])
def test_initialize_progressbar(use_progressbar):
    """Test initialize_progressbar."""
    with initialize_progressbar(3, use_progressbar) as progress_proxy:
        if use_progressbar:
            assert isinstance(progress_proxy, ProgressBar)
        else:
            assert progress_proxy is None
