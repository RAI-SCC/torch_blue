import math

import torch
from torch import Tensor
from torch.nn import Module


class GaussianCRPSLoss(Module):
    r"""
    Gaussian CRPS loss, averaged over all elements.

    Parameters
    ----------
    eps: float, default: 1e-10
        Added to the variance before the square root, for numerical stability.

    """

    def __init__(self, eps: float = 1e-10) -> None:
        super().__init__()
        self.eps = eps

    def forward(
        self, mean_pred: Tensor, variance_pred: Tensor, target: Tensor
    ) -> Tensor:
        r"""
        Calculate the Gaussian CRPS loss.

        Parameters
        ----------
        mean_pred: Tensor
            Predicted mean.
        variance_pred: Tensor
            Predicted variance.
        target: Tensor
            Observed target.

        Returns
        -------
        Tensor
            Scalar loss.
        """
        std_pred = torch.sqrt(variance_pred + self.eps)
        z = (target - mean_pred) / std_pred
        pdf_z = torch.exp(-0.5 * z**2) / math.sqrt(2.0 * math.pi)
        cdf_z = 0.5 * (1.0 + torch.erf(z / math.sqrt(2.0)))
        crps = std_pred * (
            z * (2.0 * cdf_z - 1.0) + 2.0 * pdf_z - 1.0 / math.sqrt(math.pi)
        )

        return crps.mean()
