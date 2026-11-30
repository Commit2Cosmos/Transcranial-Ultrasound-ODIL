"""Device resolution: an unavailable accelerator raises, never falls back."""

import pytest
import torch

from odil_wave.device import DeviceUnavailableError, resolve_device

from conftest import make_grid


@pytest.fixture
def no_accelerators(monkeypatch) -> None:
    """Pretend this machine has neither CUDA nor MPS."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)


@pytest.mark.usefixtures("no_accelerators")
@pytest.mark.parametrize("name", ["cuda", "cuda:1", "mps"])
def test_an_unavailable_accelerator_raises(name):
    with pytest.raises(DeviceUnavailableError, match=name.split(":")[0].upper()):
        resolve_device(name)


@pytest.mark.usefixtures("no_accelerators")
def test_the_cpu_is_always_available():
    assert resolve_device("cpu") == torch.device("cpu")


def test_an_available_accelerator_resolves_to_itself(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert resolve_device("cuda:1") == torch.device("cuda:1")


@pytest.mark.usefixtures("no_accelerators")
@pytest.mark.parametrize("name", ["cuda", "mps"])
def test_a_grid_on_an_unavailable_accelerator_raises(name):
    with pytest.raises(DeviceUnavailableError):
        make_grid(device=name)
