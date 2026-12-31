# -*- mode: python; coding: utf-8 -*-
#
# Copyright (C) 2023 Benjamin Thomas Schwertfeger
# All rights reserved.
# https://github.com/btschwertfeger
#

"""
Module implementing the unit tests for all implemented bias correction
techniques.
"""

from __future__ import annotations

import operator
from typing import TYPE_CHECKING

import numpy as np
import pytest
import xarray as xr

from cmethods import adjust
from cmethods.distribution import detrended_quantile_mapping, quantile_delta_mapping
from cmethods.types import NPData_t, XRData_t

from .helper import SEED, is_1d_rmse_better, is_3d_rmse_better

if TYPE_CHECKING:
    from collections.abc import Callable

GROUP: str = "time.month"
N_QUANTILES: int = 100


@pytest.mark.parametrize(
    ("method", "kind"),
    [
        ("linear_scaling", "+"),
        ("linear_scaling", "*"),
        ("variance_scaling", "+"),
        ("delta_method", "+"),
        ("delta_method", "*"),
    ],
)
def test_1d_scaling(
    datasets: dict,
    method: str,
    kind: str,
) -> None:
    obsh: XRData_t = datasets[kind]["obsh"][:, 0, 0]
    obsp: XRData_t = datasets[kind]["obsp"][:, 0, 0]
    simh: XRData_t = datasets[kind]["simh"][:, 0, 0]
    simp: XRData_t = datasets[kind]["simp"][:, 0, 0]

    # not group
    result: XRData_t = adjust(method=method, obs=obsh, simh=simh, simp=simp, kind=kind)
    assert isinstance(result, XRData_t)
    assert is_1d_rmse_better(result=result[kind], obsp=obsp, simp=simp)

    # grouped
    result = adjust(
        method=method,
        obs=obsh,
        simh=simh,
        simp=simp,
        kind=kind,
        group=GROUP,
    )
    assert isinstance(result, XRData_t)
    assert is_1d_rmse_better(result=result[kind], obsp=obsp, simp=simp)


@pytest.mark.parametrize(
    ("method", "kind"),
    [
        ("linear_scaling", "+"),
        ("linear_scaling", "*"),
        ("variance_scaling", "+"),
        ("delta_method", "+"),
        ("delta_method", "*"),
    ],
)
def test_3d_scaling(
    datasets: dict,
    method: str,
    kind: str,
) -> None:
    obsh: XRData_t = datasets[kind]["obsh"]
    obsp: XRData_t = datasets[kind]["obsp"]
    simh: XRData_t = datasets[kind]["simh"]
    simp: XRData_t = datasets[kind]["simp"]

    # not grouped
    result: XRData_t = adjust(
        method=method,
        obs=obsh,
        simh=simh,
        simp=simp,
        kind=kind,
    )

    assert isinstance(result, XRData_t)
    assert is_3d_rmse_better(result=result[kind], obsp=obsp, simp=simp)

    # grouped
    result: XRData_t = adjust(
        method=method,
        obs=obsh,
        simh=simh,
        simp=simp,
        kind=kind,
        group=GROUP,
    )

    assert isinstance(result, XRData_t)
    assert is_3d_rmse_better(result=result[kind], obsp=obsp, simp=simp)


@pytest.mark.parametrize(
    ("method", "kind"),
    [
        ("linear_scaling", "+"),
        ("linear_scaling", "*"),
        ("variance_scaling", "+"),
    ],
)
def test_3d_scaling_different_time_span(
    datasets: dict,
    method: str,
    kind: str,
) -> None:
    obsh: XRData_t = datasets[kind]["obsh"]
    obsp: XRData_t = datasets[kind]["obsp"]
    simh: XRData_t = datasets[kind]["simh"]
    simp: XRData_t = datasets[kind]["simp"]
    simh = simh.sel(time=slice(simh.time[1], None)).rename({"time": "t_simh"})

    time_names = {"obs": "time", "simh": "t_simh", "simp": "time"}

    # not grouped
    result: XRData_t = adjust(
        method=method,
        obs=obsh,
        simh=simh,
        simp=simp,
        kind=kind,
        input_core_dims=time_names,
    )

    assert isinstance(result, XRData_t)
    assert is_3d_rmse_better(result=result[kind], obsp=obsp, simp=simp)

    # grouped
    result: XRData_t = adjust(
        method=method,
        obs=obsh,
        simh=simh,
        simp=simp,
        kind=kind,
        group={"obs": "time.month", "simh": "t_simh.month", "simp": "time.month"},
        input_core_dims=time_names,
    )

    assert isinstance(result, XRData_t)
    assert is_3d_rmse_better(result=result[kind], obsp=obsp, simp=simp)


@pytest.mark.parametrize(
    ("method", "kind"),
    [
        ("quantile_mapping", "+"),
        ("quantile_mapping", "*"),
        ("quantile_delta_mapping", "+"),
        ("quantile_delta_mapping", "*"),
    ],
)
def test_1d_distribution(
    datasets: dict,
    method: str,
    kind: str,
) -> None:
    obsh: XRData_t = datasets[kind]["obsh"][:, 0, 0]
    obsp: XRData_t = datasets[kind]["obsp"][:, 0, 0]
    simh: XRData_t = datasets[kind]["simh"][:, 0, 0]
    simp: XRData_t = datasets[kind]["simp"][:, 0, 0]

    result: XRData_t = adjust(
        method=method,
        obs=obsh,
        simh=simh,
        simp=simp,
        kind=kind,
        n_quantiles=N_QUANTILES,
    )

    assert isinstance(result, XRData_t)
    assert is_1d_rmse_better(result=result[kind], obsp=obsp, simp=simp)


@pytest.mark.parametrize(
    ("method", "kind"),
    [
        ("quantile_mapping", "+"),
        ("quantile_mapping", "*"),
        ("quantile_delta_mapping", "+"),
        ("quantile_delta_mapping", "*"),
    ],
)
def test_3d_distribution(
    datasets: dict,
    method: str,
    kind: str,
) -> None:
    obsh: XRData_t = datasets[kind]["obsh"]
    obsp: XRData_t = datasets[kind]["obsp"]
    simh: XRData_t = datasets[kind]["simh"]
    simp: XRData_t = datasets[kind]["simp"]

    result: XRData_t = adjust(
        method=method,
        obs=obsh,
        simh=simh,
        simp=simp,
        kind=kind,
        n_quantiles=N_QUANTILES,
    )

    assert isinstance(result, XRData_t)
    assert is_3d_rmse_better(result=result[kind], obsp=obsp, simp=simp)


@pytest.mark.parametrize(
    ("method", "kind"),
    [
        ("quantile_mapping", "+"),
        ("quantile_mapping", "*"),
        ("quantile_delta_mapping", "+"),
        ("quantile_delta_mapping", "*"),
    ],
)
def test_3d_distribution_different_time_span(
    datasets: dict,
    method: str,
    kind: str,
) -> None:
    obsh: XRData_t = datasets[kind]["obsh"]
    obsp: XRData_t = datasets[kind]["obsp"]
    simh: XRData_t = datasets[kind]["simh"]
    simp: XRData_t = datasets[kind]["simp"]

    simh = simh.sel(time=slice(simh.time[1], None)).rename({"time": "t_simh"})
    time_names = {"obs": "time", "simh": "t_simh", "simp": "time"}

    result: XRData_t = adjust(
        method=method,
        obs=obsh,
        simh=simh,
        simp=simp,
        kind=kind,
        n_quantiles=N_QUANTILES,
        input_core_dims=time_names,
    )

    assert isinstance(result, XRData_t)
    assert is_3d_rmse_better(result=result[kind], obsp=obsp, simp=simp)


@pytest.mark.filterwarnings("ignore:Do not call quantile_delta_mapping directly")
@pytest.mark.parametrize(
    ("kind", "apply", "bias", "change"),
    [
        ("+", operator.add, lambda s: 2 * s - 5, 30.0),
        ("*", operator.mul, lambda s: s**2 / 10, 3.0),
    ],
)
def test_quantile_delta_mapping_corrects_values_outside_historical_range(
    kind: str,
    apply: Callable,
    bias: Callable,
    change: float,
) -> None:
    """
    The observations are the historical simulation with a bias that depends on
    the value. The projected simulation is the reordered historical simulation
    with a constant change, reaching above everything observed or simulated in
    the past. Each result must be the observation of the same rank with that
    change applied, and a missing value must stay missing.
    """
    simh = np.linspace(10.0, 20.0, 1000)
    obs = bias(simh)
    hist = np.roll(simh, 300)  # not sorted
    simp = apply(hist, change)
    assert simp.max() > max(obs.max(), simh.max())
    expected = apply(bias(hist), change)
    simp[3] = expected[3] = np.nan

    result = quantile_delta_mapping(obs=obs, simh=simh, simp=simp, n_quantiles=1000, kind=kind)

    np.testing.assert_allclose(result, expected, rtol=0.02)


def test_1d_detrended_quantile_mapping_add(datasets: dict) -> None:
    kind: str = "+"
    obsh: XRData_t = datasets[kind]["obsh"][:, 0, 0]
    obsp: XRData_t = datasets[kind]["obsp"][:, 0, 0]
    simh: XRData_t = datasets[kind]["simh"][:, 0, 0]
    simp: XRData_t = datasets[kind]["simp"][:, 0, 0]

    # not group
    result: XRData_t = detrended_quantile_mapping(
        obs=obsh,
        simh=simh,
        simp=simp,
        kind=kind,
        n_quantiles=N_QUANTILES,
    )
    assert isinstance(result, NPData_t)
    assert is_1d_rmse_better(result=result, obsp=obsp, simp=simp)


def test_1d_detrended_quantile_mapping_mult(datasets: dict) -> None:
    kind: str = "*"
    obsh: XRData_t = datasets[kind]["obsh"][:, 0, 0]
    obsp: XRData_t = datasets[kind]["obsp"][:, 0, 0]
    simh: XRData_t = datasets[kind]["simh"][:, 0, 0]
    simp: XRData_t = datasets[kind]["simp"][:, 0, 0]

    # not group
    result: XRData_t = detrended_quantile_mapping(
        obs=obsh,
        simh=simh,
        simp=simp,
        kind=kind,
        n_quantiles=N_QUANTILES,
    )
    assert isinstance(result, NPData_t)
    assert is_1d_rmse_better(result=result, obsp=obsp, simp=simp)


DQM_SIZE: int = 10 * 365  # ten years of daily data


def _daily_series(values: np.ndarray, first_year: int) -> xr.DataArray:
    """Wraps ``values`` into a 1-d daily time series on a 365-day calendar."""
    time = xr.date_range(f"{first_year}-01-01", periods=values.size, freq="D", calendar="noleap", use_cftime=True)
    return xr.DataArray(values, dims="time", coords={"time": time})


def _dqm(kind: str, obs: np.ndarray, simh: np.ndarray, simp: np.ndarray) -> np.ndarray:
    return detrended_quantile_mapping(
        obs=_daily_series(obs, 1971),
        simh=_daily_series(simh, 1971),
        simp=_daily_series(simp, 2001),
        n_quantiles=N_QUANTILES,
        kind=kind,
    )


def _synthetic_inputs(kind: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns ``obs``, ``simh``, and ``simp`` of a model that is biased in the mean
    and in the variability and that projects an increase in the mean.

    - ``+``: Normally distributed temperatures in K. The model is 3 K too cold,
      has a 33 % too low standard deviation, and projects +3 K.
    - ``*``: The gamma distributions of the synthetic example in Cannon et al.
      (2015, section 4). The model projects +40 % in the mean.
    """
    rng = np.random.default_rng(SEED)
    if kind == "+":
        return (rng.normal(288.0, 6.0, DQM_SIZE), rng.normal(285.0, 4.0, DQM_SIZE), rng.normal(288.0, 4.0, DQM_SIZE))
    return (rng.gamma(4.0, 7.5, DQM_SIZE), rng.gamma(8.15, 3.68, DQM_SIZE), rng.gamma(16.0, 2.63, DQM_SIZE))


@pytest.mark.parametrize("kind", ["+", "*"])
def test_dqm_reproduces_observed_distribution_if_simulation_does_not_change(kind: str) -> None:
    """Without a change signal, the corrected model follows the distribution of the observations."""
    obs, simh, _ = _synthetic_inputs(kind)
    quantiles = [0.05, 0.25, 0.5, 0.75, 0.95]

    result = _dqm(kind, obs, simh, simh)

    np.testing.assert_allclose(np.quantile(result, quantiles), np.quantile(obs, quantiles), rtol=0, atol=0.1 * obs.std())


@pytest.mark.parametrize(("kind", "change", "tolerance"), [("+", operator.sub, 0.1), ("*", operator.truediv, 0.06)])
def test_dqm_preserves_change_in_mean(kind: str, change: Callable, tolerance: float) -> None:
    """The change in the mean that the model projects survives the bias correction."""
    obs, simh, simp = _synthetic_inputs(kind)

    result = _dqm(kind, obs, simh, simp)

    assert change(result.mean(), obs.mean()) == pytest.approx(change(simp.mean(), simh.mean()), abs=tolerance)


@pytest.mark.parametrize(
    ("kind", "apply", "bias", "monthly_changes"),
    [
        ("+", operator.add, lambda x: 288.0 + 1.5 * (x - 285.0), [5, 4, 3, 2, 1, 1, 1, 1, 2, 3, 4, 5]),
        ("*", operator.mul, lambda x: 0.5 * x**1.2, [1.6, 1.5, 1.4, 1.3, 1.2, 1.1, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6]),
    ],
)
def test_dqm_applies_monthly_changes_to_bias_corrected_simulation(
    kind: str,
    apply: Callable,
    bias: Callable,
    monthly_changes: list[float],
) -> None:
    """
    The projected simulation repeats the historical simulation, changed by a
    different amount in each month. The observations are a fixed transformation of
    the historical simulation. The correction has to return the observations with
    the same monthly changes.
    """
    simh = _synthetic_inputs(kind)[1]
    obs = bias(simh)
    month = _daily_series(simh, 2001).time.dt.month.to_numpy()
    changes = np.array(monthly_changes)[month - 1]

    result = _dqm(kind, obs, simh, apply(simh, changes))

    # The outermost 1 % of the values are only known to the resolution of the
    # n_quantiles grid and are not compared.
    error = np.abs(result - apply(obs, changes))
    assert np.quantile(error, 0.99) < 0.1 * apply(obs, changes).std()
