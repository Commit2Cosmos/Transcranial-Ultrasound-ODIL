"""Tests for the ``odil_wave.wavefield`` package (``Wavefield`` and its helpers).

``matplotlib`` uses the non-interactive ``Agg`` backend so ``show``/``animate``
don't block or pop up a window.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import odil_wave  # noqa: F401,E402  (import before torch avoids an OpenMP abort)
import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

from odil_wave.grid import FrequencySelection  # noqa: E402
from odil_wave.models import VelocityModel  # noqa: E402
from odil_wave.wavefield import Wavefield  # noqa: E402

from conftest import make_grid, make_model  # noqa: E402


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


# --------------------------------------------------------------------------- #
# Shared small grid/frequency-selection helpers
# --------------------------------------------------------------------------- #
def _make_grid(**overrides):
    kwargs = dict(
        interior_shape=(6, 6),
        c_min=1000.0,
        c_max=2000.0,
        pml_width=2,
        t_max=1e-5,
        init_nt=32,
        interior_extent=((-1.0, 1.0), (-1.0, 1.0)),
        dtype=torch.float32,
    )
    kwargs.update(overrides)
    return make_grid(**kwargs)


def _make_freq(grid, freqs=(8e4,)):
    return FrequencySelection.from_frequencies(grid, list(freqs))


# --------------------------------------------------------------------------- #
# Wavefield construction / validation
# --------------------------------------------------------------------------- #
def test_wavefield_default_amplitude_is_zero_with_expected_shape():
    grid = _make_grid()
    freq = _make_freq(grid, [8e4, 9e4])
    wf = Wavefield(grid=grid, frequency_selection=freq)

    assert wf.n_frequencies == 2
    assert wf.amplitude.shape == (2, grid.nx, grid.ny)
    assert torch.is_complex(wf.amplitude)
    assert torch.count_nonzero(wf.amplitude) == 0


def test_wavefield_dtype_device_and_cdtype_match_grid():
    grid32 = _make_grid(dtype=torch.float32)
    wf32 = Wavefield(grid=grid32, frequency_selection=_make_freq(grid32))
    assert wf32.dtype == torch.float32
    assert wf32.cdtype == torch.complex64
    assert wf32.device == grid32.device
    assert wf32.amplitude.dtype == torch.complex64

    grid64 = _make_grid(dtype=torch.float64)
    wf64 = Wavefield(grid=grid64, frequency_selection=_make_freq(grid64))
    assert wf64.dtype == torch.float64
    assert wf64.cdtype == torch.complex128
    assert wf64.amplitude.dtype == torch.complex128


def test_wavefield_default_velocity_model_is_homogeneous():
    grid = _make_grid()
    wf = Wavefield(grid=grid, frequency_selection=_make_freq(grid))
    assert isinstance(wf.velocity_model, VelocityModel)
    assert wf.velocity_model.profile == "homogeneous"


def test_wavefield_explicit_velocity_model_is_stored_by_identity():
    grid = _make_grid()
    vm = make_model(grid, base=1234.0)
    wf = Wavefield(grid=grid, frequency_selection=_make_freq(grid), velocity_model=vm)
    assert wf.velocity_model is vm


def test_wavefield_init_amplitude_is_cast_and_stored():
    grid = _make_grid()
    freq = _make_freq(grid, [8e4])
    raw = np.arange(grid.nx * grid.ny, dtype=np.float64).reshape(1, grid.nx, grid.ny)
    wf = Wavefield(grid=grid, frequency_selection=freq, init_amplitude=raw)
    assert wf.amplitude.dtype == wf.cdtype
    assert torch.allclose(wf.amplitude.real, torch.as_tensor(raw, dtype=wf.dtype))
    assert torch.count_nonzero(wf.amplitude.imag) == 0


def test_wavefield_accepts_a_second_grid_with_matching_metadata():
    grid_a = _make_grid()
    grid_b = _make_grid()  # separate object, identical construction params
    assert grid_a is not grid_b
    freq_from_b = _make_freq(grid_b, [8e4])
    # Must not raise: nt/dt match even though frequency_selection.grid is not
    # this Wavefield's grid object.
    wf = Wavefield(grid=grid_a, frequency_selection=freq_from_b)
    assert wf.amplitude.shape == (1, grid_a.nx, grid_a.ny)


def test_wavefield_rejects_incompatible_frequency_selection():
    grid_a = _make_grid(init_nt=32)
    grid_b = _make_grid(init_nt=48)  # different nt -> incompatible dt/n_time
    freq_from_b = _make_freq(grid_b, [8e4])
    with pytest.raises(ValueError):
        Wavefield(grid=grid_a, frequency_selection=freq_from_b)


def test_amplitude_setter_casts_and_reshapes_numpy_array():
    grid = _make_grid()
    freq = _make_freq(grid, [8e4, 9e4])
    wf = Wavefield(grid=grid, frequency_selection=freq)

    flat = np.arange(2 * grid.nx * grid.ny, dtype=np.complex128)
    wf.amplitude = flat
    assert wf.amplitude.shape == (2, grid.nx, grid.ny)
    assert wf.amplitude.dtype == wf.cdtype
    assert torch.allclose(
        wf.amplitude.reshape(-1), torch.as_tensor(flat, dtype=wf.cdtype)
    )


def test_amplitude_setter_accepts_torch_tensor_and_casts_dtype():
    grid = _make_grid()
    freq = _make_freq(grid, [8e4])
    wf = Wavefield(grid=grid, frequency_selection=freq)

    value = torch.ones(1, grid.nx, grid.ny, dtype=torch.complex64) * (2.0 + 1.0j)
    wf.amplitude = value
    assert wf.amplitude.dtype == wf.cdtype
    assert torch.allclose(wf.amplitude, value.to(wf.cdtype))


def test_amplitude_setter_rejects_wrong_element_count():
    grid = _make_grid()
    freq = _make_freq(grid, [8e4])
    wf = Wavefield(grid=grid, frequency_selection=freq)
    with pytest.raises(RuntimeError):
        wf.amplitude = torch.zeros(3)  # nf*nx*ny != 3 for this grid


def test_show_raises_for_out_of_range_idx():
    grid = _make_grid()
    wf = Wavefield(grid=grid, frequency_selection=_make_freq(grid, [8e4]))
    with pytest.raises(ValueError):
        wf.show(idx=5)
    with pytest.raises(ValueError):
        wf.show(idx=-1)


def test_show_raises_for_invalid_normalize_mode():
    grid = _make_grid()
    wf = Wavefield(grid=grid, frequency_selection=_make_freq(grid, [8e4]))
    with pytest.raises(ValueError):
        wf.show(idx=0, normalize="bogus")


def _shown_magnitude(wf, idx, normalize) -> np.ndarray:
    """The ``|u|`` panel ``show`` draws, ``(nx, ny)``."""
    wf.show(idx=idx, normalize=normalize)
    return np.asarray(plt.gcf().axes[0].images[0].get_array()).T


def _two_slices(grid, second_scale=10.0) -> Wavefield:
    """Two slices at one frequency, the second ``second_scale`` times the first."""
    wf = Wavefield(grid=grid, frequency_selection=_make_freq(grid, [9e4, 9e4]))
    g = torch.Generator().manual_seed(0)
    base = torch.rand(grid.nx, grid.ny, generator=g) + 0.1
    wf.amplitude = torch.stack([base, second_scale * base]).to(wf.cdtype)
    return wf


@pytest.mark.parametrize("normalize", [None, "none"])
def test_show_without_normalize_draws_the_raw_magnitude(normalize):
    grid = _make_grid()
    wf = _two_slices(grid)
    expected = np.abs(wf.amplitude[1].numpy())
    np.testing.assert_allclose(
        _shown_magnitude(wf, 1, normalize), expected, rtol=1e-6, atol=0
    )


@pytest.mark.parametrize("normalize", ["global", "per_frame"])
def test_show_normalized_draws_the_magnitude_over_its_peak(normalize):
    grid = _make_grid()
    wf = _two_slices(grid)
    raw = np.abs(wf.amplitude[1].numpy())
    shown = _shown_magnitude(wf, 1, normalize)
    np.testing.assert_allclose(shown, raw / raw.max(), rtol=1e-6, atol=0)
    assert shown.max() == pytest.approx(1.0)


@pytest.mark.parametrize("normalize", ["global", "per_frame"])
def test_show_normalized_leaves_a_zero_slice_zero(normalize):
    grid = _make_grid()
    wf = Wavefield(grid=grid, frequency_selection=_make_freq(grid, [8e4]))
    np.testing.assert_array_equal(
        _shown_magnitude(wf, 0, normalize), np.zeros((grid.nx, grid.ny))
    )


def test_animate_writes_a_nonempty_gif(tmp_path):
    grid = _make_grid()
    freq = _make_freq(grid, [8e4, 9e4])
    wf = Wavefield(grid=grid, frequency_selection=freq)
    wf.amplitude = torch.randn(2, grid.nx, grid.ny, dtype=wf.cdtype)

    out_path = tmp_path / "wavefield.gif"
    returned = wf.animate(filename=str(out_path), fps=5)

    assert returned == str(out_path)
    assert out_path.exists()
    assert out_path.stat().st_size > 0


def _gif_frames(path) -> list:
    with Image.open(path) as im:
        frames = []
        for i in range(im.n_frames):
            im.seek(i)
            frames.append(np.asarray(im.convert("RGB")))
    return frames


def test_animate_per_frame_scales_each_frame_by_its_own_peak(tmp_path):
    """Two frames, one 10x the other: per_frame draws them alike, global does
    not."""
    wf = _two_slices(_make_grid())

    per_frame = _gif_frames(wf.animate(str(tmp_path / "p.gif"), normalize="per_frame"))
    for frame in per_frame[1:]:
        np.testing.assert_array_equal(frame, per_frame[0])

    first, second = _gif_frames(wf.animate(str(tmp_path / "g.gif"), normalize="global"))
    assert np.any(first != second)
