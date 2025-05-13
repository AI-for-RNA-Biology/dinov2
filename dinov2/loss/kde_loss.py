#
# SPDX-FileCopyrightText: Copyright © 2025 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-FileContributor: Albin Vernhes <albin.vernhes@idiap.ch>
#
# SPDX-License-Identifier: GPL-3.0-only
#
import torch
import torch.nn as nn
import torch.nn.functional as F


class KDELoss(nn.Module):
    """
    Kernel Density Estimation (KDE) loss using an unnormalized von Mises-Fisher (vMF) kernel.
    Promotes diversity in embeddings.
    """

    def __init__(self, kappa=1.0):
        """
        Args:
            kappa (float): Concentration parameter for the von Mises-Fisher kernel.
        """
        super().__init__()
        self.kappa = kappa

    def forward(self, embeddings):
        """
        Args:
            embeddings (torch.Tensor): Embedding vectors of shape (batch_size, embedding_dim).
        Returns:
            torch.Tensor: KDE loss value.
        """
        # Normalize embeddings to lie on the unit hypersphere
        embeddings = F.normalize(embeddings, p=2, dim=-1)

        # Compute pairwise similarity matrix (dot products)
        similarity_matrix = torch.mm(embeddings, embeddings.t())  # Shape: (batch_size, batch_size)

        # Compute the von Mises-Fisher kernel
        kernel_matrix = torch.exp(self.kappa * similarity_matrix)  # Shape: (batch_size, batch_size)

        # Compute KDE loss
        # Sum over rows (inner summation over j in the formula)
        kernel_sums = kernel_matrix.sum(dim=1)  # Shape: (batch_size,)
        kde_loss = torch.log(kernel_sums).mean()  # Outer summation over i, then take the mean

        return kde_loss
