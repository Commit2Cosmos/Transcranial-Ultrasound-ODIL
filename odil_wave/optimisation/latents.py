"""Model latents: the map from the model block's latent ``z_m`` to the
velocity, one object per ``optimiser.model_latent`` option (``MODEL_LATENTS``).

* :class:`SigmoidSlownessLatent` (``"sigmoid_slowness"``, the default): the
  sigmoid-bounded squared slowness of :class:`SlownessLatent`; the box is hard.
* :class:`RawKLatent` (``"raw_k"``): ``k = k0 + g0 * z_m``, passed straight to
  the residual (``WaveEquation.residual_k``), which is affine in it.
* :class:`LogCLatent` (``"log_c"``): ``c = c_init * exp(g0' * z_m)``.

``raw_k`` and ``log_c`` are Jacobian-matched to the sigmoid: ``z_m = 0`` is the
initial model and ``dk/dz_m`` there is the sigmoid's, per cell. They keep the
box softly through :meth:`soft_box`, which the solver weights by
``box_weight``; their reported speed is clipped to the box. The research
behind them is ``research/model-reparametrisation.md`` (section 6) and
``research/velocity-box-bounds.md`` (recommendation 3).

Every latent gives ``initial()``, ``k_of`` (interior ``k = (c / c0)^2``),
``k_full`` (the residual's full-grid ``k``), ``c_of`` (interior speed, not
clipped), ``c_full`` (full-grid speed, clipped: what is reported and handed
to the next band), ``dk_dz`` and ``soft_box``. The preconditioners that
act on the latent are in :mod:`odil_wave.optimisation.preconditioners`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict

import torch

MODEL_LATENTS = ("sigmoid_slowness", "raw_k", "log_c")

# A cell within this many m/s of a velocity bound, or outside the box, is
# saturated.
SATURATION_MARGIN = 1.0

Pad = Callable[[torch.Tensor], torch.Tensor]


@dataclass(frozen=True)
class SlownessLatent:
    """Bounded squared-slowness reparameterisation ``m = m(z_m)``.

    ``m(z) = m_min + (m_max - m_min) * sigmoid(z_scale * z)`` with velocity
    bounds converted as ``m_min = 1/c_max**2``, ``m_max = 1/c_min**2``.
    ``z_scale`` is a fixed model-coordinate scale.
    """

    m_min: float
    m_max: float
    z_scale: float = 1.0
    logit_clip: float = 1e-6

    def m_of_z(self, z: torch.Tensor) -> torch.Tensor:
        s = torch.sigmoid(self.z_scale * z)
        return self.m_min + (self.m_max - self.m_min) * s

    def c_of_z(self, z: torch.Tensor) -> torch.Tensor:
        return self.m_of_z(z).clamp_min(1e-30).rsqrt()

    def sigmoid_deriv(self, z: torch.Tensor) -> torch.Tensor:
        s = torch.sigmoid(self.z_scale * z)
        return s * (1.0 - s)

    def dm_dz(self, z: torch.Tensor) -> torch.Tensor:
        """Elementwise derivative of ``m_of_z``."""
        return (self.m_max - self.m_min) * self.z_scale * self.sigmoid_deriv(z)

    def z_of_m(self, m: torch.Tensor) -> torch.Tensor:
        """Stable inverse (logit) so that ``m(z_of_m(m)) == m`` (clipped)."""
        frac = (m - self.m_min) / (self.m_max - self.m_min)
        frac = frac.clamp(self.logit_clip, 1.0 - self.logit_clip)
        return torch.log(frac / (1.0 - frac)) / self.z_scale

    def z_of_c(self, c: torch.Tensor) -> torch.Tensor:
        return self.z_of_m(c.clamp_min(1e-30) ** -2)


def saturated_fraction(c: torch.Tensor, c_min: float, c_max: float) -> float:
    """Fraction of the cells of ``c`` (m/s) within ``SATURATION_MARGIN`` of a
    velocity bound or outside ``[c_min, c_max]``: the tape's ``sat_frac``."""
    at_bound = (c <= c_min + SATURATION_MARGIN) | (c >= c_max - SATURATION_MARGIN)
    return int(at_bound.sum()) / at_bound.numel()


class _Latent:
    """What every latent shares: the box, ``c0``, the PML padding, and ``k``
    and the clipped speed derived from ``c_of``."""

    name: str

    def __init__(
        self, c_init: torch.Tensor, c_min: float, c_max: float, c0: float, pad: Pad
    ) -> None:
        self.c_init = c_init
        self.c_min, self.c_max, self.c0 = c_min, c_max, c0
        self.k_min, self.k_max = (c_min / c0) ** 2, (c_max / c0) ** 2
        self.pad = pad

    def c_of(self, z: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def k_of(self, z: torch.Tensor) -> torch.Tensor:
        return (self.c_of(z) / self.c0) ** 2

    def k_full(self, z: torch.Tensor) -> torch.Tensor:
        return (self.pad(self.c_of(z)) / self.c0) ** 2

    def c_full(self, z: torch.Tensor) -> torch.Tensor:
        return self.pad(self.c_of(z).clamp(self.c_min, self.c_max))

    def soft_box(self, z: torch.Tensor) -> torch.Tensor:
        """``mean(relu(k_min - k)^2 + relu(k - k_max)^2)`` over the interior,
        unweighted; C^1 and zero inside the box."""
        k = self.k_of(z)
        below = torch.relu(self.k_min - k)
        above = torch.relu(k - self.k_max)
        return (below.square() + above.square()).mean()

    def info(self) -> Dict[str, object]:
        return {"model_latent": self.name}


class SigmoidSlownessLatent(_Latent):
    """The sigmoid-bounded squared slowness (:class:`SlownessLatent`): the box
    is hard, so there is no penalty and no clipping."""

    name = "sigmoid_slowness"

    def __init__(self, c_init, c_min, c_max, c0, pad, z_scale, logit_clip) -> None:
        super().__init__(c_init, c_min, c_max, c0, pad)
        self.slowness = SlownessLatent(
            m_min=1.0 / c_max**2,
            m_max=1.0 / c_min**2,
            z_scale=z_scale,
            logit_clip=logit_clip,
        )

    def initial(self) -> torch.Tensor:
        return self.slowness.z_of_c(self.c_init).contiguous()

    def c_of(self, z: torch.Tensor) -> torch.Tensor:
        return self.slowness.c_of_z(z)

    def c_full(self, z: torch.Tensor) -> torch.Tensor:
        return self.pad(self.c_of(z))

    def dk_dz(self, z: torch.Tensor) -> torch.Tensor:
        # k = 1 / (c0^2 m)
        m = self.slowness.m_of_z(z)
        return -self.slowness.dm_dz(z) / (self.c0**2 * m.square())

    def soft_box(self, z: torch.Tensor) -> torch.Tensor:
        return torch.zeros((), dtype=z.dtype, device=z.device)


class RawKLatent(_Latent):
    """``k = k0 + g0 * z_m``, Jacobian-matched to the sigmoid; the residual
    takes ``k`` without a round trip through ``c``."""

    name = "raw_k"

    def __init__(self, c_init, c_min, c_max, c0, pad, g0: torch.Tensor) -> None:
        super().__init__(c_init, c_min, c_max, c0, pad)
        self.k0 = (c_init / c0) ** 2
        self.g0 = g0

    def initial(self) -> torch.Tensor:
        return torch.zeros_like(self.c_init)

    def k_of(self, z: torch.Tensor) -> torch.Tensor:
        return self.k0 + self.g0 * z

    def k_full(self, z: torch.Tensor) -> torch.Tensor:
        return self.pad(self.k_of(z))

    def c_of(self, z: torch.Tensor) -> torch.Tensor:
        # k <= 0 has no real speed; the floor keeps c (and its gradient) finite.
        return self.c0 * self.k_of(z).clamp_min(1e-12).sqrt()

    def dk_dz(self, z: torch.Tensor) -> torch.Tensor:
        return self.g0.expand_as(z)


class LogCLatent(_Latent):
    """``c = c_init * exp(g0' * z_m)``, Jacobian-matched to the sigmoid."""

    name = "log_c"

    def __init__(self, c_init, c_min, c_max, c0, pad, g0: torch.Tensor) -> None:
        super().__init__(c_init, c_min, c_max, c0, pad)
        # dk/dz_m = 2 k g0' at z_m = 0.
        self.g0_log = g0 / (2.0 * (c_init / c0) ** 2)

    def initial(self) -> torch.Tensor:
        return torch.zeros_like(self.c_init)

    def c_of(self, z: torch.Tensor) -> torch.Tensor:
        return self.c_init * torch.exp(self.g0_log * z)

    def dk_dz(self, z: torch.Tensor) -> torch.Tensor:
        return 2.0 * self.k_of(z) * self.g0_log


def make_model_latent(
    name: str,
    c_init: torch.Tensor,
    *,
    c_min: float,
    c_max: float,
    c0: float,
    build_full: Pad,
    z_scale: float,
    logit_clip: float,
):
    """The ``name`` latent of the interior initial model ``c_init`` (m/s);
    ``build_full`` pads an interior field to the full grid
    (``VelocityModel.build_full_c``). ``ValueError`` for an unknown name."""
    if name not in MODEL_LATENTS:
        raise ValueError(
            f"model_latent must be one of {list(MODEL_LATENTS)}, got {name!r}"
        )
    sigmoid = SigmoidSlownessLatent(
        c_init, c_min, c_max, c0, build_full, z_scale, logit_clip
    )
    if name == SigmoidSlownessLatent.name:
        return sigmoid
    g0 = sigmoid.dk_dz(sigmoid.initial())
    return _JACOBIAN_MATCHED[name](c_init, c_min, c_max, c0, build_full, g0)


_JACOBIAN_MATCHED = {cls.name: cls for cls in (RawKLatent, LogCLatent)}
