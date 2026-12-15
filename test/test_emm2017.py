# Copyright (c) 2018 The Harmonica Developers.
# Distributed under the terms of the BSD 3-Clause License.
# SPDX-License-Identifier: BSD-3-Clause
#
# This code is part of the Fatiando a Terra project (https://www.fatiando.org)
#
"""
Test the EMM2017 model calculation against values provided by NOAA for testing.
"""

from pathlib import Path

import numpy.testing as npt
import pandas as pd
import pytest

from harmonica._spherical_harmonics.emm2017 import EMM2017

MODULE_DIR = Path(__file__).parent
TEST_DATA_DIR = MODULE_DIR / "data"


@pytest.fixture(name="noaa")
def fixture_noaa():
    "Load the test values provided by NOAA as pandas.DataFrame."
    return pd.read_csv(TEST_DATA_DIR / "emm2017-test-data.csv.xz")


def test_emm2017_against_noaa(noaa):
    "Check results against NOAA provided values."
    atol = 0.5  # nT
    for date, per_date in noaa.groupby("date"):
        coordinates = (
            per_date.longitude,
            per_date.latitude,
            per_date.altitude_geometric_m,
        )
        be, bn, bu = EMM2017(date, lowpass_width=0).predict(coordinates)
        npt.assert_allclose(be, per_date.b_east_nT, atol=atol, rtol=0, err_msg=date)
        npt.assert_allclose(bn, per_date.b_north_nT, atol=atol, rtol=0, err_msg=date)
        npt.assert_allclose(bu, per_date.b_up_nT, atol=atol, rtol=0, err_msg=date)
