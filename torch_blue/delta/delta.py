from typing import Callable

import torch
from torch import nn


class LearnableDelta(nn.Module):
    r"""
    Propagate input variance through a model with a stochastic delta method.

    The returned output variance is differentiable and is meant to be used as the
    predictive variance in a loss such as Gaussian NLL or CRPS. It estimates the
    diagonal of :math:`J \Sigma_x J^\top` by averaging :math:`(J d)^2` over random
    probes :math:`d = \sigma_x \odot r` with Rademacher vectors :math:`r`. The two
    modes differ only in how :math:`J d` is computed:

    - ``"forward"``: central finite difference
      :math:`(f(x + h d) - f(x - h d)) / (2 h)`. Needs only model evaluations, so it
      works with any model and fused attention kernels; costs two extra forward passes
      per probe and has an :math:`\mathcal{O}(h^2)` error.
    - ``"jacobian"``: exact Jacobian-vector product with :func:`torch.func.jvp`.
      No step-size error, but the model must support forward-mode differentiation,
      and it uses more memory.

    Parameters
    ----------
    model: Optional[Callable], default: None
        Model used when ``None`` is passed to :meth:`~forward`.
    increment: float, default: 1e-2
        Relative finite-difference step in mode ``"forward"``.
    mode: {"forward", "jacobian"}, default: "forward"
        Central finite difference or exact Jacobian-vector product.
    num_directions: int, default: 2
        Number of Rademacher probes.

    """

    def __init__(
        self,
        model: Callable[[torch.Tensor], torch.Tensor],
        increment: float = 1e-2,
        mode: str = "forward",
        num_directions: int = 2,
    ):
        super().__init__()
        if mode not in ("forward", "jacobian"):
            raise ValueError(f"mode must be 'forward' or 'jacobian', got {mode!r}")
        if num_directions < 1:
            raise ValueError(f"num_directions must be >= 1, got {num_directions}")
        if increment <= 0:
            raise ValueError(f"increment must be > 0, got {increment}")
        self.model = model
        self.increment = increment
        self.mode = mode
        self.num_directions = num_directions

    def forward(
        self,
        input_: torch.Tensor,
        input_error: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        r"""
        Compute the model output and its propagated variance.

        Parameters
        ----------
        input_ : Tensor
            Model input.
        input_error: Tensor
            Input variance, same shape as `input_`.

        Returns
        -------
        output: Tensor
            Model output.
        output_variance: Tensor
            Output variance, same shape as `output`.
        """
        model = self.model
        k = self.num_directions
        output = model(input_)
        input_std = input_error.clamp_min(0).sqrt()

        output_variance = torch.zeros_like(output)
        for _ in range(k):
            if self.mode == "jacobian":
                diff = self.jacobian(model, input_, input_std)
                output_variance = output_variance + diff**2
            elif self.mode == "forward":
                diff = self.zeroth_order(model, input_, input_std)
                output_variance = output_variance + diff**2
            else:
                raise ValueError(
                    f"mode must be 'forward' or 'jacobian', got {self.mode!r}"
                )
        return output, output_variance / k

    def jacobian(
        self,
        model: Callable[[torch.Tensor], torch.Tensor],
        input_: torch.Tensor,
        input_std: torch.Tensor,
    ) -> torch.Tensor:
        r"""
        Exact Jacobian-vector product along one random probe.

        Parameters
        ----------
        model: Callable
            Model to differentiate, compatible with :mod:`torch.func`.
        input_: Tensor
            Point at which the Jacobian is evaluated.
        input_std: Tensor
            Input standard deviation, same shape as `input_`.

        Returns
        -------
        Tensor
            :math:`J (\sigma_x \odot r)` for a Rademacher vector :math:`r`, same shape
            as the model output.

        """
        rademacher_tensor = (
            torch.randint(0, 2, input_std.shape, device=input_std.device).to(
                input_std.dtype
            )
            * 2
            - 1
        )
        d = input_std * rademacher_tensor
        _, diff = torch.func.jvp(model, (input_,), (d,))

        return diff

    def zeroth_order(
        self,
        model: Callable[[torch.Tensor], torch.Tensor],
        input_: torch.Tensor,
        input_std: torch.Tensor,
    ) -> torch.Tensor:
        r"""
        Central finite-difference Jacobian-vector product along one random probe.

        Parameters
        ----------
        model: Callable
            Model to evaluate.
        input_: Tensor
            Point at which the Jacobian is approximated.
        input_std: Tensor
            Input standard deviation, same shape as `input_`.

        Returns
        -------
        Tensor
            Approximation of :math:`J (\sigma_x \odot r)` for a Rademacher vector
            :math:`r`, same shape as the model output.

        """
        rademacher_tensor = (
            torch.randint(0, 2, input_std.shape, device=input_std.device).to(
                input_std.dtype
            )
            * 2
            - 1
        )
        d = input_std * rademacher_tensor
        diff = (
            model(input_ + self.increment * d) - model(input_ - self.increment * d)
        ) / (2 * self.increment)

        return diff
