"""Device resolution, shared by :class:`~odil_wave.grid.Grid` and the runs.

A run's config names its device but doesn't check it is present, so a spec
written on one machine validates on another; the device is checked here, when
a run starts or a Grid is built. An unavailable accelerator raises rather than
falling back to the CPU: to run elsewhere, override the device
(``-o runtime.device=cpu``).
"""

from __future__ import annotations

from typing import Union

import torch


class DeviceUnavailableError(RuntimeError):
    """The requested accelerator isn't available on this machine."""


def resolve_device(name: Union[str, torch.device]) -> torch.device:
    """``name`` as a ``torch.device``; raises :class:`DeviceUnavailableError`
    if it is a CUDA or MPS device this machine lacks."""
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise DeviceUnavailableError(_unavailable("CUDA", device))
    if device.type == "mps":
        mps = getattr(torch.backends, "mps", None)
        if mps is None or not mps.is_available():
            raise DeviceUnavailableError(_unavailable("MPS", device))
    return device


def _unavailable(backend: str, device: torch.device) -> str:
    return (
        f"device {str(device)!r} requested but {backend} is not available on "
        "this machine; to run on the CPU, pass -o runtime.device=cpu"
    )
