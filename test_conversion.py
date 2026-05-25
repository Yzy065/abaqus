"""Unit tests for eng_to_true_bridgman.py"""

import numpy as np
import pytest
from eng_to_true_bridgman import (
    eng_to_true,
    bridgman_factor,
    empirical_a_over_R,
    find_necking_index,
    convert,
)


# ---------------------------------------------------------------------------
# eng_to_true
# ---------------------------------------------------------------------------

def test_eng_to_true_formula():
    eps = np.array([0.001, 0.1])
    sig = np.array([210.0, 500.0])
    et, st = eng_to_true(eps, sig)
    np.testing.assert_allclose(et, np.log(1 + eps))
    np.testing.assert_allclose(st, sig * (1 + eps))


def test_eng_to_true_zero():
    et, st = eng_to_true(np.array([0.0]), np.array([0.0]))
    assert et[0] == 0.0 and st[0] == 0.0


# ---------------------------------------------------------------------------
# bridgman_factor
# ---------------------------------------------------------------------------

def test_bridgman_factor_zero_aR():
    """B = 1 when a/R = 0 (no necking triaxiality)."""
    B = bridgman_factor(np.array([0.0]))
    np.testing.assert_allclose(B, 1.0)


def test_bridgman_factor_known_value():
    """a/R = 1 → B = 3·ln(1.5)."""
    B = bridgman_factor(np.array([1.0]))
    expected = 3.0 * np.log(1.5)
    np.testing.assert_allclose(B, expected, rtol=1e-10)


def test_bridgman_factor_gte_one():
    """B ≥ 1 for all a/R ≥ 0 (σ_flow = σ_avg / B ≤ σ_avg)."""
    aR = np.linspace(0, 3, 50)
    B = bridgman_factor(aR)
    assert np.all(B >= 1.0 - 1e-12)


def test_bridgman_factor_monotone():
    """B increases with a/R."""
    aR = np.linspace(0.01, 3, 100)
    B = bridgman_factor(aR)
    assert np.all(np.diff(B) >= 0)


# ---------------------------------------------------------------------------
# empirical_a_over_R
# ---------------------------------------------------------------------------

def test_empirical_a_over_R_nonneg():
    eps = np.linspace(0, 2, 50)
    assert np.all(empirical_a_over_R(eps) >= 0)


def test_empirical_a_over_R_linear():
    """Above threshold the formula is linear: C0 + C1·ε."""
    eps = np.array([1.0, 2.0])
    aR = empirical_a_over_R(eps, C0=-0.12, C1=0.21)
    expected = -0.12 + 0.21 * eps
    np.testing.assert_allclose(aR, expected)


# ---------------------------------------------------------------------------
# find_necking_index
# ---------------------------------------------------------------------------

def test_find_necking_index():
    sig = np.array([100, 200, 350, 400, 380, 360])
    assert find_necking_index(sig) == 3


def test_find_necking_index_first_element():
    # UTS at very first point (pathological but must not crash)
    sig = np.array([500, 400, 300])
    assert find_necking_index(sig) == 0


# ---------------------------------------------------------------------------
# convert – pre-necking region
# ---------------------------------------------------------------------------

def _make_curve():
    """Realistic curve: monotone eng-strain, UTS at index 4, then necking."""
    eps = np.array([0.01, 0.05, 0.10, 0.20, 0.30, 0.35, 0.40, 0.45])
    sig = np.array([200,  350,  420,  470,  480,  460,  430,  390])
    return eps, sig


def test_pre_necking_no_bridgman():
    """Before UTS, sig_flow must equal sig_true_avg (B=1)."""
    eps, sig = _make_curve()
    df = convert(eps, sig)
    pre = df[df['region'] == 'plastic']
    np.testing.assert_allclose(pre['sig_flow'].values,
                               pre['sig_true_avg'].values, rtol=1e-12)


def test_pre_necking_B_equals_one():
    eps, sig = _make_curve()
    df = convert(eps, sig)
    pre = df[df['region'] == 'plastic']
    np.testing.assert_allclose(pre['bridgman_B'].values, 1.0, rtol=1e-12)


# ---------------------------------------------------------------------------
# convert – Bridgman modes
# ---------------------------------------------------------------------------

def test_const_a_over_R_mode():
    """With const_a_over_R, all post-UTS rows get the same B."""
    eps, sig = _make_curve()
    const_val = 0.5
    df = convert(eps, sig, const_a_over_R=const_val)
    neck = df[df['region'].isin(['UTS', 'necking'])]
    expected_B = bridgman_factor(np.array([const_val]))[0]
    np.testing.assert_allclose(neck['bridgman_B'].values, expected_B, rtol=1e-10)


def test_const_a_over_R_reduces_stress():
    eps, sig = _make_curve()
    df = convert(eps, sig, const_a_over_R=0.5)
    neck = df[df['region'].isin(['UTS', 'necking'])]
    assert np.all(neck['sig_flow'].values <= neck['sig_true_avg'].values + 1e-8)


def test_measured_geometry_mode():
    """With measured a and R arrays, Bridgman uses a/R from columns."""
    eps, sig = _make_curve()
    n = len(eps)
    i_uts = find_necking_index(sig)
    # fake geometry: a=3, R=6 → a/R=0.5 for all points
    a_arr = np.full(n, 3.0)
    R_arr = np.full(n, 6.0)
    df = convert(eps, sig, a_arr=a_arr, R_arr=R_arr)
    neck = df[df['region'].isin(['UTS', 'necking'])]
    expected_B = bridgman_factor(np.array([0.5]))[0]
    np.testing.assert_allclose(neck['bridgman_B'].values, expected_B, rtol=1e-10)


def test_bridgman_points_limit():
    """--bridgman-points N → only N post-UTS rows are corrected."""
    eps, sig = _make_curve()
    i_uts = find_necking_index(sig)
    N = 2
    df = convert(eps, sig, const_a_over_R=0.5, neck_bridgman_points=N)
    beyond = df.iloc[i_uts + 1 + N:]
    np.testing.assert_allclose(beyond['bridgman_B'].values, 1.0)


# ---------------------------------------------------------------------------
# convert – plastic strain for Abaqus
# ---------------------------------------------------------------------------

def test_plastic_strain_column():
    eps, sig = _make_curve()
    df = convert(eps, sig, E=200_000.0)
    assert 'eps_plastic' in df.columns
    assert np.all(df['eps_plastic'].values >= 0)


def test_plastic_strain_increases():
    """Plastic strain must be non-decreasing along the sorted curve."""
    eps, sig = _make_curve()
    df = convert(eps, sig, E=200_000.0)
    plastic = df['eps_plastic'].values
    assert np.all(np.diff(plastic) >= -1e-12)


# ---------------------------------------------------------------------------
# Bridgman mode attribute
# ---------------------------------------------------------------------------

def test_mode_attr_constant():
    eps, sig = _make_curve()
    df = convert(eps, sig, const_a_over_R=0.3)
    assert df.attrs['bridgman_mode'] == 'constant'


def test_mode_attr_measured():
    eps, sig = _make_curve()
    n = len(eps)
    df = convert(eps, sig,
                 a_arr=np.ones(n)*3, R_arr=np.ones(n)*6)
    assert df.attrs['bridgman_mode'] == 'measured'


def test_mode_attr_empirical():
    eps, sig = _make_curve()
    df = convert(eps, sig)
    assert df.attrs['bridgman_mode'] == 'LeRoy-empirical'


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
