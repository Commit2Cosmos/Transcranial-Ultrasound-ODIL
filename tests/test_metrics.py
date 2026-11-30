"""Tests for the ``odil_wave.metrics`` package.

``matplotlib`` uses the non-interactive ``Agg`` backend so ``ssim_map`` tests
do not block on ``plt.show()``.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import odil_wave  # noqa: F401,E402  (import before torch avoids an OpenMP abort)
import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from odil_wave.metrics import mae, mse, ssim, ssim_map  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402

from conftest import make_grid  # noqa: E402


@pytest.fixture(autouse=True)
def _close_figures():
    """Close any figures ``ssim_map`` opens so they don't pile up across tests."""
    yield
    plt.close("all")


# --------------------------------------------------------------------------- #
# Shared grids. mse/mae only need slicing, so a small grid is enough; ssim
# needs an interior >= skimage's default 7x7 SSIM window.
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def small_grid():
    """6x6 interior, pml_width=2 -> (10, 10) full grid."""
    return make_grid(
        interior_extent=((-1.0, 1.0), (-1.0, 1.0)),
        dtype=torch.float32,
        interior_shape=(6, 6),
        c_min=1000.0,
        c_max=2000.0,
        pml_width=2,
        t_max=1e-5,
        init_nt=32,
    )


@pytest.fixture(scope="module")
def ssim_grid():
    """9x9 interior, pml_width=2 -> (13, 13) full grid (>= default win_size=7)."""
    return make_grid(
        interior_extent=((-1.0, 1.0), (-1.0, 1.0)),
        dtype=torch.float32,
        interior_shape=(9, 9),
        c_min=1000.0,
        c_max=2000.0,
        pml_width=2,
        t_max=1e-5,
        init_nt=32,
    )


def _full_field(grid, interior_values, pml_value=0.0):
    """A full-grid array with ``interior_values`` inside and ``pml_value`` outside."""
    full = np.full(grid.shape, pml_value, dtype=np.float64)
    full[grid.interior_slice] = interior_values
    return full


# --------------------------------------------------------------------------- #
# mse / mae
# --------------------------------------------------------------------------- #
def test_mse_zero_for_identical_fields(small_grid):
    interior_vals = np.random.RandomState(0).rand(6, 6)
    full = _full_field(small_grid, interior_vals)
    assert mse(full, full, small_grid) == 0.0


def test_mse_matches_manual_value_and_ignores_pml(small_grid):
    interior_vals = np.random.RandomState(1).rand(6, 6)
    true_full = _full_field(small_grid, interior_vals, pml_value=0.0)
    pred_full = _full_field(small_grid, interior_vals + 3.0, pml_value=1e6)
    assert mse(pred_full, true_full, small_grid) == pytest.approx(9.0)


def test_mae_matches_manual_value_and_ignores_pml(small_grid):
    interior_vals = np.random.RandomState(2).rand(6, 6)
    true_full = _full_field(small_grid, interior_vals, pml_value=0.0)
    pred_full = _full_field(small_grid, interior_vals - 3.0, pml_value=-1e6)
    assert mae(pred_full, true_full, small_grid) == pytest.approx(3.0)


def test_mse_torch_and_numpy_inputs_agree(small_grid):
    interior_vals = np.random.RandomState(3).rand(6, 6)
    true_full = _full_field(small_grid, interior_vals)
    pred_full = _full_field(small_grid, interior_vals + 1.0)
    val_numpy = mse(pred_full, true_full, small_grid)
    val_torch = mse(torch.tensor(pred_full), torch.tensor(true_full), small_grid)
    assert val_torch == pytest.approx(val_numpy)


def test_mse_returns_plain_float(small_grid):
    full = _full_field(small_grid, np.zeros((6, 6)))
    out = mse(full, full, small_grid)
    assert isinstance(out, float)


def test_mse_raises_on_shape_matching_neither_full_nor_interior_grid_shape(small_grid):
    true_full = _full_field(small_grid, np.full((6, 6), 5.0))
    # small_grid: full shape (10, 10), interior shape (6, 6); (3, 3) is neither.
    with pytest.raises(ValueError):
        mse(np.zeros((3, 3)), true_full, small_grid)


def test_mse_accepts_already_interior_shaped_inputs(small_grid):
    interior_vals = np.random.RandomState(17).rand(6, 6)
    true_full = _full_field(small_grid, interior_vals)
    pred_full = _full_field(small_grid, interior_vals + 2.0)
    full_grid_result = mse(pred_full, true_full, small_grid)

    interior_result = mse(interior_vals + 2.0, interior_vals, small_grid)
    assert interior_result == pytest.approx(full_grid_result)
    assert interior_result == pytest.approx(4.0)


def test_mse_accepts_a_tensor_requiring_grad(small_grid):
    interior_vals = np.random.RandomState(20).rand(6, 6)
    pred = torch.tensor(interior_vals + 2.0, requires_grad=True)
    assert mse(pred, interior_vals, small_grid) == pytest.approx(4.0)


def test_mae_accepts_nested_lists_and_int_arrays(small_grid):
    true = np.arange(36, dtype=np.int32).reshape(6, 6)
    pred = (true + 2).tolist()
    assert mae(pred, true, small_grid) == pytest.approx(2.0)


def test_mse_without_a_pml_scores_the_whole_array():
    grid = make_grid(
        interior_extent=((-1.0, 1.0), (-1.0, 1.0)),
        dtype=torch.float32,
        interior_shape=(5, 5),
        c_min=1000.0,
        c_max=2000.0,
        pml_width=0,
        t_max=1e-5,
        init_nt=32,
    )
    vals = np.arange(25, dtype=np.float64).reshape(5, 5)
    assert mse(vals + 3.0, vals, grid) == pytest.approx(9.0)


def test_ssim_is_one_for_identical_fields(ssim_grid):
    interior_vals = np.random.RandomState(4).rand(9, 9)
    full = _full_field(ssim_grid, interior_vals)
    assert ssim(full, full, ssim_grid) == pytest.approx(1.0)


def test_ssim_is_less_than_one_for_different_fields(ssim_grid):
    rng = np.random.RandomState(5)
    true_full = _full_field(ssim_grid, rng.rand(9, 9))
    pred_full = _full_field(ssim_grid, rng.rand(9, 9))
    assert ssim(pred_full, true_full, ssim_grid) < 1.0


def test_ssim_ignores_pml_region(ssim_grid):
    interior_vals = np.random.RandomState(6).rand(9, 9)
    true_full = _full_field(ssim_grid, interior_vals, pml_value=0.0)
    pred_same_interior_garbage_pml = _full_field(
        ssim_grid, interior_vals, pml_value=42.0
    )
    assert ssim(pred_same_interior_garbage_pml, true_full, ssim_grid) == pytest.approx(
        1.0
    )


def test_ssim_default_data_range_matches_true_field_range(ssim_grid):
    rng = np.random.RandomState(7)
    true_interior = rng.rand(9, 9)
    pred_interior = rng.rand(9, 9)
    true_full = _full_field(ssim_grid, true_interior)
    pred_full = _full_field(ssim_grid, pred_interior)
    inferred = ssim(pred_full, true_full, ssim_grid)
    explicit = ssim(
        pred_full,
        true_full,
        ssim_grid,
        data_range=float(true_interior.max() - true_interior.min()),
    )
    assert inferred == pytest.approx(explicit)


def test_ssim_mask_restricts_scoring_to_the_masked_region(ssim_grid):
    rng = np.random.RandomState(8)
    true_full = _full_field(ssim_grid, rng.rand(9, 9))
    pred_full = _full_field(ssim_grid, rng.rand(9, 9))

    mask = np.zeros(ssim_grid.shape, dtype=bool)
    ix0, iy0 = ssim_grid.interior_slice[0].start, ssim_grid.interior_slice[1].start
    mask[ix0 : ix0 + 4, iy0 : iy0 + 9] = True  # top half of the interior

    masked = ssim(pred_full, true_full, ssim_grid, mask=mask)
    unmasked = ssim(pred_full, true_full, ssim_grid)
    assert masked != pytest.approx(unmasked)


def test_ssim_full_grid_mask_and_interior_shaped_mask_agree(ssim_grid):
    rng = np.random.RandomState(9)
    true_full = _full_field(ssim_grid, rng.rand(9, 9))
    pred_full = _full_field(ssim_grid, rng.rand(9, 9))

    full_mask = np.zeros(ssim_grid.shape, dtype=bool)
    full_mask[ssim_grid.interior_slice][:4, :] = True
    interior_mask = np.zeros((9, 9), dtype=bool)
    interior_mask[:4, :] = True

    val_full = ssim(pred_full, true_full, ssim_grid, mask=full_mask)
    val_interior = ssim(pred_full, true_full, ssim_grid, mask=interior_mask)
    assert val_full == pytest.approx(val_interior)


@pytest.mark.parametrize(
    "as_mask",
    [lambda m: torch.from_numpy(m), lambda m: m.astype(np.int64)],
    ids=["torch_bool", "int"],
)
def test_ssim_mask_as_a_tensor_or_ints_scores_as_the_bool_mask(ssim_grid, as_mask):
    rng = np.random.RandomState(21)
    true_full = _full_field(ssim_grid, rng.rand(9, 9))
    pred_full = _full_field(ssim_grid, rng.rand(9, 9))
    mask = np.zeros(ssim_grid.shape, dtype=bool)
    mask[ssim_grid.interior_slice][:4, :] = True

    expected = ssim(pred_full, true_full, ssim_grid, mask=mask)
    got = ssim(pred_full, true_full, ssim_grid, mask=as_mask(mask))
    assert got == pytest.approx(expected, rel=1e-12)


def test_ssim_forwards_kwargs_to_skimage(small_grid):
    # 6x6 interior is smaller than skimage's default win_size=7, so this only
    # succeeds if win_size is actually forwarded through **kwargs.
    interior_vals = np.random.RandomState(10).rand(6, 6)
    full = _full_field(small_grid, interior_vals)
    assert ssim(full, full, small_grid, win_size=5) == pytest.approx(1.0)


def test_ssim_raises_without_win_size_on_too_small_a_grid(small_grid):
    interior_vals = np.random.RandomState(11).rand(6, 6)
    full = _full_field(small_grid, interior_vals)
    with pytest.raises(ValueError):
        ssim(full, full, small_grid)


def test_ssim_mask_with_incompatible_shape_raises(ssim_grid):
    interior_vals = np.random.RandomState(12).rand(9, 9)
    full = _full_field(ssim_grid, interior_vals)
    bad_mask = np.ones((3, 3), dtype=bool)  # neither full-grid nor interior-shaped
    with pytest.raises(ValueError):
        ssim(full, full, ssim_grid, mask=bad_mask)


def test_ssim_accepts_already_interior_shaped_inputs(ssim_grid):
    rng = np.random.RandomState(18)
    true_interior = rng.rand(9, 9)
    pred_interior = rng.rand(9, 9)
    true_full = _full_field(ssim_grid, true_interior)
    pred_full = _full_field(ssim_grid, pred_interior)

    full_grid_result = ssim(pred_full, true_full, ssim_grid)
    interior_result = ssim(pred_interior, true_interior, ssim_grid)
    assert interior_result == pytest.approx(full_grid_result)


def test_ssim_raises_on_pred_shape_matching_neither_full_nor_interior(ssim_grid):
    true_full = _full_field(ssim_grid, np.random.RandomState(19).rand(9, 9))
    with pytest.raises(ValueError):
        ssim(np.zeros((3, 3)), true_full, ssim_grid)


def test_ssim_map_shape_and_perfect_recovery(ssim_grid):
    interior_vals = np.random.RandomState(13).rand(9, 9)
    full = _full_field(ssim_grid, interior_vals)
    S = ssim_map(full, full, ssim_grid)
    assert S.shape == (9, 9)
    assert np.allclose(S, 1.0, atol=1e-8)


def test_ssim_map_blanks_outside_mask_with_nan(ssim_grid):
    rng = np.random.RandomState(14)
    true_full = _full_field(ssim_grid, rng.rand(9, 9))
    pred_full = _full_field(ssim_grid, rng.rand(9, 9))

    mask = np.zeros((9, 9), dtype=bool)
    mask[:4, :] = True

    S = ssim_map(pred_full, true_full, ssim_grid, mask=mask)
    assert np.all(np.isnan(S[~mask]))
    assert np.all(~np.isnan(S[mask]))


def test_ssim_map_matches_ssim_over_the_same_mask(ssim_grid):
    rng = np.random.RandomState(15)
    true_full = _full_field(ssim_grid, rng.rand(9, 9))
    pred_full = _full_field(ssim_grid, rng.rand(9, 9))

    mask = np.zeros((9, 9), dtype=bool)
    mask[:5, :6] = True

    S = ssim_map(pred_full, true_full, ssim_grid, mask=mask)
    masked_mean = ssim(pred_full, true_full, ssim_grid, mask=mask)
    assert float(np.nanmean(S)) == pytest.approx(masked_mean)


def test_ssim_map_no_mask_has_no_nans(ssim_grid):
    interior_vals = np.random.RandomState(16).rand(9, 9)
    full = _full_field(ssim_grid, interior_vals)
    S = ssim_map(full, full, ssim_grid)
    assert not np.any(np.isnan(S))
