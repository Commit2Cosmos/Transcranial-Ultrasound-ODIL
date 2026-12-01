"""Tests for the model latents (``odil_wave.optimisation.latents``)."""

import pytest
import torch

from odil_wave.optimisation.latents import (
    MODEL_LATENTS,
    SlownessLatent,
    make_model_latent,
    saturated_fraction,
)

from conftest import C_MAX, C_MIN

C0 = C_MAX
NEW_LATENTS = ["raw_k", "log_c"]


def _c_init() -> torch.Tensor:
    """A heterogeneous interior initial model inside the box."""
    gen = torch.Generator().manual_seed(0)
    return 1450.0 + 200.0 * torch.rand(4, 5, generator=gen, dtype=torch.float64)


def _latent(name, c_init=None, z_scale=1.0):
    return make_model_latent(
        name,
        _c_init() if c_init is None else c_init,
        c_min=C_MIN,
        c_max=C_MAX,
        c0=C0,
        build_full=lambda x: x,
        z_scale=z_scale,
        logit_clip=1e-6,
    )


def _k(c):
    return (c / C0) ** 2


def test_model_latents_are_the_three_options():
    assert MODEL_LATENTS == ("sigmoid_slowness", "raw_k", "log_c")


def test_unknown_model_latent_is_rejected():
    with pytest.raises(ValueError, match="model_latent"):
        _latent("raw_c")


@pytest.mark.parametrize("z_scale", [1.0, 10.0])
def test_sigmoid_slowness_is_the_sigmoid_k_map_under_an_affine_change(z_scale):
    """Today's latent is the sigmoid-bounded k latent, k = k_min + (k_max -
    k_min) sigmoid(z_scale z_k), with z_k = ln(k_min / k_max) / z_scale - z
    (#18 finding 1)."""
    latent = _latent("sigmoid_slowness", z_scale=z_scale)
    z = torch.linspace(-8.0, 8.0, 41, dtype=torch.float64) / z_scale
    k_min, k_max = _k(C_MIN), _k(C_MAX)
    z_k = torch.log(torch.tensor(k_min / k_max, dtype=torch.float64)) / z_scale - z
    expected = k_min + (k_max - k_min) * torch.sigmoid(z_scale * z_k)
    torch.testing.assert_close(latent.k_of(z), expected, rtol=1e-12, atol=0)


@pytest.mark.parametrize("name", MODEL_LATENTS)
def test_initial_latent_maps_to_the_initial_model(name):
    latent = _latent(name)
    torch.testing.assert_close(
        latent.c_of(latent.initial()), _c_init(), rtol=1e-12, atol=0
    )


@pytest.mark.parametrize("name", NEW_LATENTS)
def test_new_latents_start_at_zero(name):
    z0 = _latent(name).initial()
    torch.testing.assert_close(z0, torch.zeros_like(z0), rtol=0, atol=0)


@pytest.mark.parametrize("name", NEW_LATENTS)
def test_new_latents_are_jacobian_matched_to_the_sigmoid(name):
    """dk/dz at the initial model equals the sigmoid latent's, per cell."""
    sigmoid, latent = _latent("sigmoid_slowness"), _latent(name)
    torch.testing.assert_close(
        latent.dk_dz(latent.initial()),
        sigmoid.dk_dz(sigmoid.initial()),
        rtol=1e-12,
        atol=0,
    )


@pytest.mark.parametrize("name", MODEL_LATENTS)
def test_dk_dz_matches_autograd(name):
    latent = _latent(name)
    gen = torch.Generator().manual_seed(1)
    z = latent.initial() + 0.3 * torch.randn(
        _c_init().shape, generator=gen, dtype=torch.float64
    )
    z.requires_grad_(True)
    (expected,) = torch.autograd.grad(latent.k_of(z).sum(), z)
    torch.testing.assert_close(latent.dk_dz(z.detach()), expected, rtol=1e-12, atol=0)


def test_raw_k_is_affine_in_the_latent():
    latent = _latent("raw_k")
    gen = torch.Generator().manual_seed(2)
    a, b = (torch.randn(4, 5, generator=gen, dtype=torch.float64) for _ in range(2))
    torch.testing.assert_close(
        latent.k_of(0.25 * a + 0.75 * b),
        0.25 * latent.k_of(a) + 0.75 * latent.k_of(b),
        rtol=1e-12,
        atol=0,
    )


def test_log_c_curvature_ratio_does_not_depend_on_c():
    """In log c, k k'' / k'^2 = 1 at every speed (MR section 3.2)."""
    c_init = torch.tensor([1450.0, 1550.0, 1650.0], dtype=torch.float64)
    latent = _latent("log_c", c_init=c_init)
    z = torch.tensor([-0.5, 0.0, 0.7], dtype=torch.float64, requires_grad=True)
    k = latent.k_of(z)
    (dk,) = torch.autograd.grad(k.sum(), z, create_graph=True)
    (d2k,) = torch.autograd.grad(dk.sum(), z)
    torch.testing.assert_close(
        k.detach() * d2k / dk.detach() ** 2,
        torch.ones(3, dtype=torch.float64),
        rtol=1e-12,
        atol=0,
    )


def test_sigmoid_has_no_soft_box():
    latent = _latent("sigmoid_slowness")
    z = torch.tensor([-50.0, 0.0, 50.0], dtype=torch.float64)
    assert float(latent.soft_box(z)) == 0.0


@pytest.mark.parametrize("name", NEW_LATENTS)
def test_soft_box_is_zero_inside_the_box(name):
    latent = _latent(name)
    assert float(latent.soft_box(latent.initial())) == 0.0


def test_soft_box_is_the_mean_squared_k_violation():
    """raw_k: unweighted soft box, mean(relu(k_min - k)^2 + relu(k - k_max)^2)."""
    c_init = torch.full((4,), 1500.0, dtype=torch.float64)
    latent = _latent("raw_k", c_init=c_init)
    k_min, k_max = _k(C_MIN), _k(C_MAX)
    # Latents putting k at k_min - 0.1, inside, inside, k_max + 0.2.
    k_target = torch.tensor(
        [k_min - 0.1, _k(1500.0), _k(1600.0), k_max + 0.2], dtype=torch.float64
    )
    g0 = latent.dk_dz(latent.initial())
    z = (k_target - _k(1500.0)) / g0
    expected = (0.1**2 + 0.2**2) / 4
    assert float(latent.soft_box(z)) == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("name", NEW_LATENTS)
def test_soft_box_gradient_is_continuous_at_the_bounds(name):
    """C^1: the gradient vanishes as a cell reaches a bound from outside."""
    c_init = torch.tensor([C_MIN, C_MAX], dtype=torch.float64)
    latent = _latent(name, c_init=c_init)
    z = latent.initial().clone().requires_grad_(True)
    (g,) = torch.autograd.grad(latent.soft_box(z), z)
    torch.testing.assert_close(g, torch.zeros_like(g), rtol=0, atol=0)


@pytest.mark.parametrize("name", NEW_LATENTS)
def test_reported_speed_is_clipped_to_the_box(name):
    c_init = torch.full((3,), 1500.0, dtype=torch.float64)
    latent = _latent(name, c_init=c_init)
    g0 = latent.dk_dz(latent.initial())
    z = torch.tensor([-1.0, 0.0, 1.0], dtype=torch.float64) * 2.0 / g0.abs()
    c = latent.c_of(z)
    assert float(c.min()) < C_MIN and float(c.max()) > C_MAX
    torch.testing.assert_close(latent.c_full(z), c.clamp(C_MIN, C_MAX), rtol=0, atol=0)


def test_raw_k_speed_stays_finite_where_k_is_negative():
    latent = _latent("raw_k", c_init=torch.full((1,), 1500.0, dtype=torch.float64))
    z = -10.0 / latent.dk_dz(latent.initial())
    assert float(latent.k_of(z)) < 0
    assert torch.isfinite(latent.c_of(z)).all()
    assert float(latent.c_full(z)) == C_MIN


def test_sigmoid_reported_speed_is_the_latent_speed():
    """Clipping the sigmoid's speed would only change rounding."""
    latent = _latent("sigmoid_slowness")
    z = torch.tensor([-50.0, 0.0, 50.0], dtype=torch.float64)
    torch.testing.assert_close(latent.c_full(z), latent.c_of(z), rtol=0, atol=0)


def test_slowness_latent_is_the_sigmoid_map():
    latent = _latent("sigmoid_slowness")
    slowness = SlownessLatent(m_min=1 / C_MAX**2, m_max=1 / C_MIN**2)
    z = torch.linspace(-3.0, 3.0, 7, dtype=torch.float64)
    torch.testing.assert_close(latent.c_of(z), slowness.c_of_z(z), rtol=0, atol=0)


def test_saturated_fraction_counts_cells_within_1_m_s_of_a_bound_or_outside():
    c = torch.tensor(
        [C_MIN - 5.0, C_MIN + 0.5, C_MIN + 1.5, 1500.0, C_MAX - 0.5, C_MAX + 3.0],
        dtype=torch.float64,
    )
    assert saturated_fraction(c, C_MIN, C_MAX) == pytest.approx(4 / 6)
