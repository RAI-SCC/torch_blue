"""Tests for LearnableDelta."""

from typing import Callable

import pytest
import torch
from torch import nn

from torch_blue.delta import LearnableDelta

MODES = ["forward", "jacobian"]


@pytest.fixture(autouse=True)
def _seed() -> None:
    torch.manual_seed(0)


def linear_fn(weight: torch.Tensor) -> Callable[[torch.Tensor], torch.Tensor]:
    """Return the linear map x -> x @ weight.T as a plain function."""
    return lambda x: x @ weight.T


def run(
    mode: str,
    model: Callable[[torch.Tensor], torch.Tensor],
    x: torch.Tensor,
    x_error: torch.Tensor,
    k: int = 2,
    seed: int = 0,
    increment: float = 1e-2,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Seed the RNG, then propagate x_error through model with LearnableDelta."""
    torch.manual_seed(seed)
    return LearnableDelta(model, mode=mode, num_directions=k, increment=increment)(
        model, x, x_error
    )


# ---------------------------------------------------------------- exactness


@pytest.mark.parametrize("mode", MODES)
def test_zero_variance_gives_zero_output_variance(mode: str) -> None:
    """Return exactly zero output variance for zero input variance."""
    model = nn.Linear(5, 3).double().eval()
    x = torch.randn(4, 5, dtype=torch.float64)
    _, y_var = run(mode, model, x, torch.zeros_like(x))
    assert torch.equal(y_var, torch.zeros_like(y_var))


@pytest.mark.parametrize("mode", MODES)
def test_negative_variance_is_clamped_to_zero(mode: str) -> None:
    """Treat negative input variance as zero."""
    model = nn.Linear(5, 3).double().eval()
    x = torch.randn(4, 5, dtype=torch.float64)
    _, y_neg = run(mode, model, x, -torch.ones_like(x))
    _, y_zero = run(mode, model, x, torch.zeros_like(x))
    assert torch.equal(y_neg, y_zero)


@pytest.mark.parametrize("k", [1, 3])
def test_elementwise_model_jacobian_mode_is_exact(k: int) -> None:
    """Match cos(x)^2 * var exactly for sin, for any number of directions."""
    # Squared Rademacher sign is 1, so the estimate has zero variance.
    x = torch.randn(4, 5, dtype=torch.float64)
    x_error = torch.rand_like(x)
    _, y_var = run("jacobian", torch.sin, x, x_error, k=k)
    torch.testing.assert_close(y_var, torch.cos(x) ** 2 * x_error)


def test_elementwise_model_forward_mode_is_second_order_accurate() -> None:
    """Match cos(x)^2 * var for sin up to the O(h^2) finite-difference error."""
    x = torch.randn(4, 5, dtype=torch.float64)
    x_error = torch.rand_like(x)
    _, y_var = run("forward", torch.sin, x, x_error, increment=1e-2)
    torch.testing.assert_close(y_var, torch.cos(x) ** 2 * x_error, rtol=1e-3, atol=1e-8)


@pytest.mark.parametrize("k", [1, 4])
def test_modes_agree_exactly_on_linear_model(k: int) -> None:
    """Give identical results in both modes for a linear model and the same seed."""
    # Central difference is exact for linear maps; same seed -> same probes.
    weight = torch.randn(3, 5, dtype=torch.float64)
    x = torch.randn(4, 5, dtype=torch.float64)
    x_error = torch.rand_like(x)
    mu_f, var_f = run("forward", linear_fn(weight), x, x_error, k=k, seed=7)
    mu_j, var_j = run("jacobian", linear_fn(weight), x, x_error, k=k, seed=7)
    torch.testing.assert_close(mu_f, mu_j)
    torch.testing.assert_close(var_f, var_j)


# ------------------------------------------------------- statistical checks


def test_linear_model_converges_to_diag_of_propagated_covariance() -> None:
    """Converge to diag(W Sigma W^T) for a linear model with many directions."""
    weight = torch.randn(3, 5, dtype=torch.float64)
    x = torch.randn(2, 5, dtype=torch.float64)
    x_error = torch.rand_like(x) + 0.1
    expected = x_error @ (weight**2).T  # diag(W Σ Wᵀ) per batch row
    _, y_var = run("forward", linear_fn(weight), x, x_error, k=20_000)
    # Relative std of the estimator is ~sqrt(2/K) ≈ 1%; 5% is ~5 sigma.
    torch.testing.assert_close(y_var, expected, rtol=0.05, atol=0)


@pytest.mark.parametrize("mode", MODES)
def test_output_variance_scales_with_input_variance(mode: str) -> None:
    """Scale the output variance by c when the input variance is scaled by c."""
    weight = torch.randn(3, 5, dtype=torch.float64)
    x = torch.randn(4, 5, dtype=torch.float64)
    x_error = torch.rand_like(x)
    c2 = 9.0
    _, v1 = run(mode, linear_fn(weight), x, x_error, seed=3)
    _, v2 = run(mode, linear_fn(weight), x, c2 * x_error, seed=3)
    torch.testing.assert_close(v2, c2 * v1)


# ------------------------------------------------- shapes, dtypes, devices


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("shape", [(5,), (4, 5), (2, 4, 5)])
def test_shapes_and_non_negativity(mode: str, shape: tuple[int, ...]) -> None:
    """Return mean and variance in the model's output shape, finite and >= 0."""
    model = nn.Sequential(nn.Linear(5, 8), nn.Tanh(), nn.Linear(8, 3)).eval()
    x = torch.randn(*shape)
    y_mu, y_var = run(mode, model, x, torch.rand_like(x))
    expected_shape = model(x).shape
    assert y_mu.shape == y_var.shape == expected_shape
    assert (y_var >= 0).all()
    assert torch.isfinite(y_var).all()


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_dtype_is_preserved(mode: str, dtype: torch.dtype) -> None:
    """Return outputs in the input's dtype."""
    model = nn.Linear(5, 3).to(dtype).eval()
    x = torch.randn(4, 5, dtype=dtype)
    y_mu, y_var = run(mode, model, x, torch.rand_like(x))
    assert y_mu.dtype == y_var.dtype == dtype


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.parametrize("mode", MODES)
def test_runs_on_cuda(mode: str) -> None:
    """Run on a CUDA device and keep the outputs there."""
    model = nn.Linear(5, 3).cuda().eval()
    x = torch.randn(4, 5, device="cuda")
    y_mu, y_var = run(mode, model, x, torch.rand_like(x))
    assert y_mu.device.type == y_var.device.type == "cuda"


@pytest.mark.parametrize("mode", MODES)
def test_mean_is_plain_model_output(mode: str) -> None:
    """Return the unperturbed model output as the mean."""
    model = nn.Sequential(nn.Linear(5, 8), nn.Tanh(), nn.Linear(8, 3)).eval()
    x = torch.randn(4, 5)
    y_mu, _ = run(mode, model, x, torch.rand_like(x))
    assert torch.equal(y_mu, model(x))


def test_stored_model_is_used_when_none_passed() -> None:
    """Fall back to the model given at construction when forward gets None."""
    model = nn.Linear(5, 3).eval()
    x = torch.randn(4, 5)
    torch.manual_seed(0)
    a = LearnableDelta(model)(None, x, torch.rand_like(x))
    torch.manual_seed(0)
    b = LearnableDelta()(model, x, torch.rand_like(x))
    for t1, t2 in zip(a, b):
        assert torch.equal(t1, t2)


# ------------------------------------------------------------ configuration


def test_invalid_mode_raises() -> None:
    """Reject an unknown mode at construction."""
    with pytest.raises(ValueError, match="mode"):
        LearnableDelta(mode="backward")


@pytest.mark.parametrize("k", [0, -1])
def test_invalid_num_directions_raises(k: int) -> None:
    """Reject fewer than one direction at construction."""
    with pytest.raises(ValueError, match="num_directions"):
        LearnableDelta(num_directions=k)


@pytest.mark.parametrize("h", [0.0, -1e-2])
def test_invalid_increment_raises(h: float) -> None:
    """Reject a non-positive finite-difference step at construction."""
    with pytest.raises(ValueError, match="increment"):
        LearnableDelta(increment=h)


@pytest.mark.parametrize("mode", MODES)
def test_same_seed_reproducible_different_seed_differs(mode: str) -> None:
    """Reproduce results with the same seed and differ with another seed."""
    weight = torch.randn(3, 5, dtype=torch.float64)
    x = torch.randn(4, 5, dtype=torch.float64)
    x_error = torch.rand_like(x)
    _, a = run(mode, linear_fn(weight), x, x_error, k=1, seed=1)
    _, b = run(mode, linear_fn(weight), x, x_error, k=1, seed=1)
    _, c = run(mode, linear_fn(weight), x, x_error, k=1, seed=2)
    assert torch.equal(a, b)
    assert not torch.allclose(a, c)


# ---------------------------------------------------------------- gradients


@pytest.mark.parametrize("mode", MODES)
def test_gradients_reach_model_parameters(mode: str) -> None:
    """Backpropagate the variance to the parameters that shape the Jacobian."""
    model = nn.Sequential(nn.Linear(5, 8), nn.Tanh(), nn.Linear(8, 3)).double().eval()
    x = torch.randn(4, 5, dtype=torch.float64)
    _, y_var = run(mode, model, x, torch.rand_like(x))
    y_var.sum().backward()
    # The final bias has no effect on the Jacobian, so its gradient is None or zero.
    for name, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), name
    first, last = model[0], model[2]
    assert isinstance(first, nn.Linear) and isinstance(last, nn.Linear)
    for p in (first.weight, first.bias, last.weight):
        assert p.grad is not None and p.grad.abs().sum() > 0


@pytest.mark.parametrize("mode", MODES)
def test_gradcheck_wrt_input(mode: str) -> None:
    """Pass torch's numerical gradient check with respect to the input."""
    model = nn.Sequential(nn.Linear(3, 4), nn.Tanh(), nn.Linear(4, 2)).double().eval()
    x_error = torch.rand(2, 3, dtype=torch.float64)
    ld = LearnableDelta(mode=mode, num_directions=2)

    def f(x: torch.Tensor) -> torch.Tensor:
        torch.manual_seed(0)  # identical probes on every evaluation
        return ld(model, x, x_error)[1]

    x = torch.randn(2, 3, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(f, (x,))


# ---------------------------------------------------------------- exceptions


def test_forward_raises_without_any_model() -> None:
    """Raise when no model is passed to forward and none was stored."""
    delta = LearnableDelta()
    x = torch.randn(4, 5)
    with pytest.raises(ValueError, match="no model"):
        delta(None, x, torch.rand_like(x))


def test_mode_changed_after_init_raises() -> None:
    """Raise in forward when mode was set to an invalid value after construction."""
    # __init__ validates mode, but the attribute can still be changed later;
    # forward must refuse instead of silently returning zero variance.
    model = nn.Linear(5, 3).eval()
    delta = LearnableDelta(mode="forward")
    delta.mode = "backward"
    x = torch.randn(4, 5)
    with pytest.raises(ValueError, match="mode"):
        delta(model, x, torch.rand_like(x))
