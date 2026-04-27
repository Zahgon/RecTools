#  Copyright 2022-2024 MTS (Mobile Telesystems)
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
import warnings
from copy import deepcopy

import implicit.nearest_neighbours
import numpy as np
import typing_extensions as tpe
from implicit.nearest_neighbours import BM25Recommender, CosineRecommender, ItemItemRecommender, TFIDFRecommender
from implicit.utils import ParameterWarning
from pydantic import BeforeValidator, ConfigDict, PlainSerializer
from scipy import sparse
from tqdm.auto import tqdm

from rectools import InternalIds
from rectools.dataset import Dataset
from rectools.types import InternalId, InternalIdsArray
from rectools.utils import fast_isin_for_sorted_test_elements
from rectools.utils.misc import get_class_or_function_full_path, import_object

from .base import ModelBase, ModelConfig, Scores
from .utils import get_viewed_item_ids, recommend_from_scores

_base_item_item_recommender_classes = (
    ItemItemRecommender,
    CosineRecommender,
    TFIDFRecommender,
    BM25Recommender,
)






ItemItemRecommenderClass = tpe.Annotated[
    tp.Type[ItemItemRecommender],
    BeforeValidator(_get_item_item_recommender_class),
    PlainSerializer(
        func=_serialize_item_item_recommender_class,
        return_type=str,
        when_used="json",
    ),
]


class ItemItemRecommenderConfig(tpe.TypedDict):
    """Config for `implicit` `ItemItemRecommender` model and its successors."""

    cls: ItemItemRecommenderClass
    K: tpe.NotRequired[int]
    K1: tpe.NotRequired[float]
    B: tpe.NotRequired[float]
    num_threads: tpe.NotRequired[int]


class ImplicitItemKNNWrapperModelConfig(ModelConfig):
    """Config for `ImplicitItemKNNWrapperModel`."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    model: ItemItemRecommenderConfig


class ImplicitItemKNNWrapperModel(ModelBase[ImplicitItemKNNWrapperModelConfig]):
    """
    Wrapper for `implicit.nearest_neighbours.ItemItemRecommender` and its successors.

    See https://github.com/benfred/implicit/blob/main/implicit/nearest_neighbours.py for details.

    Parameters
    ----------
    model : ItemItemRecommender
        Base model that will be used.
    verbose : int, default 0
        Degree of verbose output. If 0, no output will be provided.
    """

    recommends_for_warm = False
    recommends_for_cold = False
    config_class = ImplicitItemKNNWrapperModelConfig

    def __init__(self, model: ItemItemRecommender, verbose: int = 0):
        super().__init__(verbose=verbose)
        self.model: ItemItemRecommender
        self._model = model







