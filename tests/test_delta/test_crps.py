"""Tests for the Gaussian CRPS loss."""

import math

import pytest
import torch

from torch_blue.delta.crps import crps_gaussian_loss


def t(*values: float) -> torch.Tensor:
    """Build a float64 tensor from the given values."""
    return torch.tensor(values, dtype=torch.float64)


def crps_by_integration(
    mu: float, var: float, y: float, n: int = 200_001, width: float = 12.0
) -> float:
    """Compute the CRPS from its definition, the integral of (F(s) - 1[s >= y])^2 ds.

    Split at y so each half is smooth; otherwise the jump at y limits accuracy.
    """
    std = math.sqrt(var)
    lo, hi = min(mu, y) - width * std, max(mu, y) + width * std

    def cdf(s: torch.Tensor) -> torch.Tensor:
        return 0.5 * (1 + torch.erf((s - mu) / (std * math.sqrt(2))))

    left = torch.linspace(lo, y, n, dtype=torch.float64)
    right = torch.linspace(y, hi, n, dtype=torch.float64)
    return float(
        torch.trapezoid(cdf(left) ** 2, left)
        + torch.trapezoid((1 - cdf(right)) ** 2, right)
    )


# ---------------------------------------------------------------- exact values


def test_perfect_prediction_unit_variance() -> None:
    """Match the known value (sqrt(2) - 1) / sqrt(pi) for N(0, 1) and y = 0."""
    expected = (math.sqrt(2) - 1) / math.sqrt(math.pi)
    loss = crps_gaussian_loss(t(0.0), t(1.0), t(0.0))
    assert loss.item() == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize(
    "mu, var, y",
    [
        (0.0, 1.0, 0.0),
        (0.0, 1.0, 1.5),
        (2.0, 0.25, -1.0),
        (-3.0, 4.0, -2.5),
        (0.5, 0.01, 0.6),
    ],
)
def test_matches_numerical_integration(mu: float, var: float, y: float) -> None:
    """Match the CRPS integral computed numerically from the definition."""
    loss = crps_gaussian_loss(t(mu), t(var), t(y))
    assert loss.item() == pytest.approx(
        crps_by_integration(mu, var, y), rel=1e-6, abs=1e-9
    )


def test_small_variance_tends_to_absolute_error() -> None:
    """Approach |y - mu| as the variance goes to zero."""
    loss = crps_gaussian_loss(t(0.0), t(1e-6), t(2.0))
    assert loss.item() == pytest.approx(2.0, abs=1e-3)


# ------------------------------------------------------------------ properties


def test_non_negative() -> None:
    """Never return a negative score."""
    torch.manual_seed(0)
    mu, y = (
        torch.randn(1000, dtype=torch.float64),
        torch.randn(1000, dtype=torch.float64),
    )
    var = torch.rand(1000, dtype=torch.float64) * 5 + 1e-3
    for i in range(1000):
        assert crps_gaussian_loss(mu[i], var[i], y[i]).item() >= 0


def test_symmetric_in_error_sign() -> None:
    """Give the same score for errors of equal size and opposite sign."""
    a = crps_gaussian_loss(t(0.0), t(2.0), t(1.3))
    b = crps_gaussian_loss(t(0.0), t(2.0), t(-1.3))
    torch.testing.assert_close(a, b)


def test_translation_invariant() -> None:
    """Give the same score when prediction and target are shifted together."""
    a = crps_gaussian_loss(t(0.2), t(0.5), t(1.0))
    b = crps_gaussian_loss(t(10.2), t(0.5), t(11.0))
    torch.testing.assert_close(a, b)


@pytest.mark.parametrize("c", [0.1, 3.0, 50.0])
def test_scales_with_target_units(c: float) -> None:
    """Scale by c when mean, std and target are scaled by c."""
    a = crps_gaussian_loss(t(0.3), t(0.7), t(-0.4))
    b = crps_gaussian_loss(t(0.3 * c), t(0.7 * c**2), t(-0.4 * c))
    torch.testing.assert_close(b, c * a)


def test_increases_with_error() -> None:
    """Grow strictly with the size of the error."""
    errors = [0.0, 0.5, 1.0, 2.0, 4.0]
    losses = [crps_gaussian_loss(t(0.0), t(1.0), t(e)).item() for e in errors]
    assert losses == sorted(losses)
    assert len(set(losses)) == len(losses)


def test_proper_score_minimised_at_true_variance() -> None:
    """Score lowest when the predicted variance equals the true variance."""
    torch.manual_seed(0)
    y = torch.randn(200_000, dtype=torch.float64)  # true distribution N(0, 1)
    zeros = torch.zeros_like(y)
    variances = [0.25, 0.5, 1.0, 2.0, 4.0]
    losses = [
        crps_gaussian_loss(zeros, torch.full_like(y, v), y).item() for v in variances
    ]
    assert variances[losses.index(min(losses))] == 1.0


# ------------------------------------------------------- reduction and shapes


@pytest.mark.parametrize("shape", [(5,), (8, 3), (2, 4, 3)])
def test_returns_mean_of_elementwise_scores(shape: tuple[int, ...]) -> None:
    """Return the mean of the element-wise scores as a scalar."""
    torch.manual_seed(0)
    mu = torch.randn(*shape, dtype=torch.float64)
    var = torch.rand(*shape, dtype=torch.float64) + 0.1
    y = torch.randn(*shape, dtype=torch.float64)
    loss = crps_gaussian_loss(mu, var, y)
    elementwise = torch.stack(
        [
            crps_gaussian_loss(m, v, yy)
            for m, v, yy in zip(mu.flatten(), var.flatten(), y.flatten())
        ]
    )
    assert loss.dim() == 0
    torch.testing.assert_close(loss, elementwise.mean())


def test_scalar_variance_broadcasts() -> None:
    """Apply a single variance value to every element."""
    mu = torch.zeros(4, 2, dtype=torch.float64)
    y = torch.ones(4, 2, dtype=torch.float64)
    a = crps_gaussian_loss(mu, t(0.5), y)
    b = crps_gaussian_loss(mu, torch.full_like(mu, 0.5), y)
    torch.testing.assert_close(a, b)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_dtype_preserved(dtype: torch.dtype) -> None:
    """Return the same dtype as the inputs."""
    x = torch.zeros(3, dtype=dtype)
    assert crps_gaussian_loss(x, x + 1, x).dtype == dtype


# -------------------------------------------------------------------- clamping


@pytest.mark.parametrize("var", [0.0, -1.0, 1e-9])
def test_variance_below_eps_is_clamped(var: float) -> None:
    """Treat variances below eps as eps and stay finite."""
    a = crps_gaussian_loss(t(0.0), t(var), t(0.5))
    b = crps_gaussian_loss(t(0.0), t(1e-6), t(0.5))
    torch.testing.assert_close(a, b)
    assert torch.isfinite(a)


def test_variance_above_max_is_clamped() -> None:
    """Cap variances above 1e6."""
    a = crps_gaussian_loss(t(0.0), t(1e9), t(0.5))
    b = crps_gaussian_loss(t(0.0), t(1e6), t(0.5))
    torch.testing.assert_close(a, b)


def test_custom_eps() -> None:
    """Use the given eps as the lower bound on the variance."""
    a = crps_gaussian_loss(t(0.0), t(0.0), t(0.5), eps=0.25)
    b = crps_gaussian_loss(t(0.0), t(0.25), t(0.5))
    torch.testing.assert_close(a, b)


# ------------------------------------------------------------------- gradients


def test_gradcheck() -> None:
    """Pass torch's numerical gradient check for mean and variance."""
    torch.manual_seed(0)
    mu = torch.randn(6, 2, dtype=torch.float64, requires_grad=True)
    var = (torch.rand(6, 2, dtype=torch.float64) + 0.1).requires_grad_()
    y = torch.randn(6, 2, dtype=torch.float64)
    assert torch.autograd.gradcheck(lambda m, v: crps_gaussian_loss(m, v, y), (mu, var))


def test_gradient_wrt_mean_is_zero_at_perfect_prediction() -> None:
    """Have zero gradient in the mean when the mean equals the target."""
    mu = t(1.0).requires_grad_()
    crps_gaussian_loss(mu, t(2.0), t(1.0)).backward()
    assert mu.grad is not None
    assert mu.grad.item() == pytest.approx(0.0, abs=1e-12)


def test_gradient_wrt_mean_pulls_towards_target() -> None:
    """Point the mean gradient so that gradient descent moves towards the target."""
    mu = t(0.0).requires_grad_()
    crps_gaussian_loss(mu, t(1.0), t(2.0)).backward()
    assert mu.grad is not None
    assert mu.grad.item() < 0


def test_variance_gradient_sign() -> None:
    """Grow a too-small variance and shrink a too-large one under gradient descent."""
    small = t(0.01).requires_grad_()
    crps_gaussian_loss(t(0.0), small, t(2.0)).backward()
    large = t(100.0).requires_grad_()
    crps_gaussian_loss(t(0.0), large, t(0.0)).backward()
    assert small.grad is not None and large.grad is not None
    assert small.grad.item() < 0
    assert large.grad.item() > 0


def test_no_variance_gradient_below_eps() -> None:
    """Give no variance gradient below eps (documents the clamp)."""
    var = t(1e-9).requires_grad_()
    crps_gaussian_loss(t(0.0), var, t(1.0)).backward()
    assert var.grad is not None
    assert var.grad.item() == 0.0
