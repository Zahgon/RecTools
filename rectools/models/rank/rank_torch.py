#  Copyright 2025 MTS (Mobile Telesystems)
#
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.

"""Torch ranker model."""

import typing as tp

import numpy as np
import torch
from scipy import sparse
from torch.utils.data import DataLoader, TensorDataset

from rectools import InternalIds
from rectools.models.base import Scores
from rectools.models.rank.rank import Distance
from rectools.types import InternalIdsArray


class TorchRanker:
    """
    Ranker model based on torch.

    This ranker is suitable for the following cases of scores calculation:
    1. subject_embeddings.dot(objects_embeddings)
    2. subject_interactions.dot(item-item-similarities)

    Parameters
    ----------
    distance : Distance
        Distance metric.
    device: torch.device | str
        Device to calculate on.
    batch_size: int, default 128
        Batch size for scores calculation.
    subjects_factors : np.ndarray | sparse.csr_matrix | torch.Tensor
        Array of subjects embeddings, shape (n_subjects, n_factors).
        For item-item similarity models subjects vectors from ui_csr are viewed as factors.
    objects_factors : np.ndarray | torch.Tensor
        Array with embeddings of all objects, shape (n_objects, n_factors).
        For item-item similarity models item similarity vectors are viewed as factors.
    dtype: torch.dtype, optional, default `torch.float32`
        dtype to convert non-torch tensors to.
        Conversion is skipped if provided dtype is ``None``.
    """

    epsilon_cosine_dist: torch.Tensor = torch.tensor([1e-8])

    def __init__(
        self,
        distance: Distance,
        device: tp.Union[torch.device, str],
        subjects_factors: tp.Union[np.ndarray, sparse.csr_matrix, torch.Tensor],
        objects_factors: tp.Union[np.ndarray, torch.Tensor],
        batch_size: int = 128,
        dtype: tp.Optional[torch.dtype] = torch.float32,
    ):
        self.dtype = dtype
        self.device = torch.device(device)
        self.batch_size = batch_size
        self.distance = distance
        self._scorer, self._higher_is_better = self._get_scorer(distance)

        self.subjects_factors = self._normalize_tensor(subjects_factors)
        self.objects_factors = self._normalize_tensor(objects_factors)

    def rank(
        self,
        subject_ids: InternalIds,
        k: tp.Optional[int] = None,
        filter_pairs_csr: tp.Optional[sparse.csr_matrix] = None,
        sorted_object_whitelist: tp.Optional[InternalIdsArray] = None,
    ) -> tp.Tuple[InternalIds, InternalIds, Scores]:
        """Rank objects to proceed inference using implicit library topk cpu method.

        Parameters
        ----------
        subject_ids : InternalIds
            Array of ids to recommend for.
        k : int, optional, default ``None``
            Derived number of recommendations for every subject id.
            Return all recs if None.
        filter_pairs_csr : sparse.csr_matrix, optional, default ``None``
            Subject-object interactions that should be filtered from recommendations.
            This is relevant for u2i case.
        sorted_object_whitelist : sparse.csr_matrix, optional, default ``None``
            Whitelist of object ids.
            If given, only these items will be used for recommendations.
            Otherwise all items from dataset will be used.

        Returns
        -------
        (InternalIds, InternalIds, Scores)
            Array of subject ids, array of recommended items, sorted by score descending and array of scores.
        """
        pass

    def _get_scorer(
        self, distance: Distance
    ) -> tp.Tuple[tp.Callable[[torch.Tensor, torch.Tensor], torch.Tensor], bool]:
        """Return scorer and higher_is_better flag"""
        pass




