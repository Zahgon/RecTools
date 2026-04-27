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

import typing as tp
from copy import deepcopy

import numpy as np
import typing_extensions as tpe
from implicit.bpr import BayesianPersonalizedRanking

# pylint: disable=no-name-in-module
from implicit.cpu.bpr import BayesianPersonalizedRanking as CPUBayesianPersonalizedRanking
from implicit.gpu.bpr import BayesianPersonalizedRanking as GPUBayesianPersonalizedRanking

# pylint: enable=no-name-in-module
from pydantic import BeforeValidator, ConfigDict, SerializationInfo, WrapSerializer

from rectools.dataset.dataset import Dataset
from rectools.exceptions import NotFittedError
from rectools.models.base import ModelConfig
from rectools.models.rank import Distance
from rectools.models.vector import Factors, VectorModel
from rectools.utils.misc import get_class_or_function_full_path, import_object
from rectools.utils.serialization import DType, RandomState

BPR_STRING = "BayesianPersonalizedRanking"

AnyBayesianPersonalizedRanking = tp.Union[CPUBayesianPersonalizedRanking, GPUBayesianPersonalizedRanking]
BayesianPersonalizedRankingType = tp.Union[
    tp.Type[AnyBayesianPersonalizedRanking], tp.Literal["BayesianPersonalizedRanking"]
]






BayesianPersonalizedRankingClass = tpe.Annotated[
    BayesianPersonalizedRankingType,
    BeforeValidator(_get_bpr_class),
    WrapSerializer(
        func=_serialize_bpr_class,
        when_used="always",
    ),
]


class BayesianPersonalizedRankingConfig(tpe.TypedDict):
    """Config for implicit `BayesianPersonalizedRanking` model."""

    cls: tpe.NotRequired[BayesianPersonalizedRankingClass]
    factors: tpe.NotRequired[int]
    learning_rate: tpe.NotRequired[float]
    regularization: tpe.NotRequired[float]
    dtype: tpe.NotRequired[DType]
    num_threads: tpe.NotRequired[int]
    iterations: tpe.NotRequired[int]
    verify_negative_samples: tpe.NotRequired[bool]
    random_state: tpe.NotRequired[RandomState]
    use_gpu: tpe.NotRequired[bool]


class ImplicitBPRWrapperModelConfig(ModelConfig):
    """Config for `ImplicitBPRWrapperModel`"""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    model: BayesianPersonalizedRankingConfig
    recommend_n_threads: tp.Optional[int] = None
    recommend_use_gpu_ranking: tp.Optional[bool] = None


class ImplicitBPRWrapperModel(VectorModel[ImplicitBPRWrapperModelConfig]):
    """
    Wrapper for `implicit.bpr.BayesianPersonalizedRanking` model.

    See https://benfred.github.io/implicit/api/models/cpu/bpr.html for details of the base model.

    Please note that implicit BPR model training is not deterministic with num_threads > 1 or use_gpu=True.
    https://github.com/benfred/implicit/issues/710

    Parameters
    ----------
    model : BayesianPersonalizedRanking
        Base model to wrap.
    verbose : int, default ``0``
        Degree of verbose output. If ``0``, no output will be provided.
    recommend_n_threads: Optional[int], default ``None``
        Number of threads to use for recommendation ranking on CPU.
        Specifying ``0`` means to default to the number of cores on the machine.
        If ``None``, then number of threads will be set same as `model.num_threads`.
        If you want to change this parameter after model is initialized,
        you can manually assign new value to model `recommend_n_threads` attribute.
    recommend_use_gpu_ranking: Optional[bool], default ``None``
        Flag to use GPU for recommendation ranking. If ``None``, then will be set same as
        `model.use_gpu`.
        `implicit.gpu.HAS_CUDA` will also be checked before inference.  Please note that GPU and CPU
        ranking may provide different ordering of items with identical scores in recommendation
        table. If you want to change this parameter after model is initialized,
        you can manually assign new value to model `recommend_use_gpu_ranking` attribute.
    """

    recommends_for_warm = False
    recommends_for_cold = False

    u2i_dist = Distance.DOT
    i2i_dist = Distance.COSINE

    config_class = ImplicitBPRWrapperModelConfig

    def __init__(
        self,
        model: AnyBayesianPersonalizedRanking,
        verbose: int = 0,
        recommend_n_threads: tp.Optional[int] = None,
        recommend_use_gpu_ranking: tp.Optional[bool] = None,
    ):
        self._config = self._make_config(
            model=model,
            verbose=verbose,
            recommend_n_threads=recommend_n_threads,
            recommend_use_gpu_ranking=recommend_use_gpu_ranking,
        )
        super().__init__(verbose=verbose)
        self.model: AnyBayesianPersonalizedRanking
        self._model = model  # for refit

        if recommend_n_threads is None:
            recommend_n_threads = model.num_threads if isinstance(model, CPUBayesianPersonalizedRanking) else 0
        self.recommend_n_threads = recommend_n_threads

        if recommend_use_gpu_ranking is None:
            recommend_use_gpu_ranking = isinstance(model, GPUBayesianPersonalizedRanking)
        self.recommend_use_gpu_ranking = recommend_use_gpu_ranking







    def get_vectors(self) -> tp.Tuple[np.ndarray, np.ndarray]:
        """
        Return user and item vector representation from fitted model.

        Returns
        -------
        (np.ndarray, np.ndarray)
            User and item vectors.
            Shapes are (n_users, n_factors) and (n_items, n_factors).
        """
        pass


def get_users_vectors(model: AnyBayesianPersonalizedRanking) -> np.ndarray:
    """
    Get user vectors from BPR model as a numpy array.

    Parameters
    ----------
    model : BayesianPersonalizedRanking
        Fitted BPR model. Can be CPU or GPU model

    Returns
    -------
    np.ndarray
        User vectors.
    """
    pass


def get_items_vectors(model: AnyBayesianPersonalizedRanking) -> np.ndarray:
    """
    Get item vectors from BPR model as a numpy array.

    Parameters
    ----------
    model : BayesianPersonalizedRanking
        Fitted BPR model. Can be CPU or GPU model

    Returns
    -------
    np.ndarray
        Item vectors.
    """
    pass
