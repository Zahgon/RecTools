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

"""Popular in category model."""

import typing as tp
import warnings
from datetime import datetime, timedelta
from enum import Enum

import numpy as np
import pandas as pd
import typing_extensions as tpe

from rectools import Columns, InternalIds
from rectools.dataset import Dataset, Interactions, features
from rectools.types import InternalIdsArray

from .base import ModelBase, Scores
from .popular import FixedColdRecoModelMixin, PopularModel, PopularModelConfig, PopularModelMixin, PopularityOptions


class MixingStrategy(Enum):
    """Types of mixing strategy"""

    ROTATE = "rotate"
    GROUP = "group"


class RatioStrategy(Enum):
    """Types of ratio strategy"""

    EQUAL = "equal"
    PROPORTIONAL = "proportional"


class PopularInCategoryModelConfig(PopularModelConfig):
    """Config for `PopularInCategoryModel`."""

    category_feature: str
    n_categories: tp.Optional[int] = None
    mixing_strategy: MixingStrategy = MixingStrategy.ROTATE
    ratio_strategy: RatioStrategy = RatioStrategy.PROPORTIONAL


class PopularInCategoryModel(
    FixedColdRecoModelMixin, PopularModelMixin, ModelBase[PopularInCategoryModelConfig]
):  # pylint: disable=too-many-instance-attributes
    """
    Model generating recommendations based on popularity of items.

    Parameters
    ----------
    category_feature: str
        Name of category feature in item features dataframe.
    n_categories: int, optional, default ``None``
        Number of most popular categories to take for recommendations
    mixing_strategy: {"rotate", "group"}, default `"rotate"`
        Method of mixing recommendations from different categories. The following methods are
        available:
        - `rotate` - items from different categories take turns in final recommendations,
        starting from the most popular category
        - `group` - items from each category are grouped together. Categories are sorted
        by popularity
    ratio_strategy: {"equal", "proportional"}, default `"proportional"`
        Method of defining ratios for categories. The following methods are available:
        - `equal` - all categories gain equal ratios in recommendations. Exceeding places
        for items are given to most popular categories
        - `proportional` - categories gain ratios in recommendations based on their popularity.
        Each category gains at least one item in recommendations
        if number of categories doesn't exceed number of recs.
    popularity : {"n_users", "n_interactions", "mean_weight", "sum_weight"}, default `"n_users"`
        Method of calculating item popularity.
        To evaluate `popularity score` the following methods are available:
        - `n_users` - number of unique users that interacted with item;
        - `n_interactions` - number of interactions with item;
        - `mean_weight` - mean item interactions weight;
        - `sum_weight` - total item interactions weight.
    period : timedelta, optional, default ``None``
        Period before last interaction to consider interactions for popularity calculation.
        Either `period` or `begin_from` can be set at once.
        If both are ``None`` all interactions will be used.
    begin_from : datetime, optional, default ``None``
        Exact datetime to consider interactions from for popularity calculation.
        Either `period` or `begin_from` can be set at once.
        If both are ``None`` all interactions will be used.
    add_cold : bool, default ``False``
        If ``True`` cold items will be added to the end of popularity list and can be recommended.
        Item is cold if it's not present in interactions at all (but present in id map)
        or not present in last interactions defined by either `period` or `begin_from` arguments.
        Order of cold items is unpredictable.
        Cold items score will be equal to ``0``.
    inverse : bool, default ``False``
        If ``True`` least popular items will be selected.
    verbose : int, default ``0``
        Degree of verbose output. If ``0``, no output will be provided.
    """

    recommends_for_warm = False
    recommends_for_cold = True

    config_class = PopularInCategoryModelConfig

    def __init__(
        self,
        category_feature: str,
        n_categories: tp.Optional[int] = None,
        mixing_strategy: tp.Literal["rotate", "group"] = "rotate",
        ratio_strategy: tp.Literal["proportional", "equal"] = "proportional",
        popularity: PopularityOptions = "n_users",
        period: tp.Optional[timedelta] = None,
        begin_from: tp.Optional[datetime] = None,
        add_cold: bool = False,
        inverse: bool = False,
        verbose: int = 0,
    ):
        super().__init__(
            verbose=verbose,
        )

        self.popularity = self._validate_popularity(popularity)
        self._validate_time_attributes(period, begin_from)
        self.period = period
        self.begin_from = begin_from

        self.add_cold = add_cold
        self.inverse = inverse

        self.category_feature = category_feature
        try:
            self.mixing_strategy = MixingStrategy(mixing_strategy)
        except ValueError:
            possible_values = {item.value for item in MixingStrategy.__members__.values()}
            raise ValueError(f"`mixing_strategy` must be one of the {possible_values}. Got {mixing_strategy}.")

        try:
            self.ratio_strategy = RatioStrategy(ratio_strategy)
        except ValueError:
            possible_values = {item.value for item in RatioStrategy.__members__.values()}
            raise ValueError(f"`ratio_strategy` must be one of the {possible_values}. Got {ratio_strategy}.")
        self.category_columns: tp.List[int] = []
        self.category_interactions: tp.Dict[int, pd.DataFrame] = {}
        self.category_scores: pd.Series
        self.models: tp.Dict[int, PopularModel] = {}
        self.n_effective_categories: int

        if n_categories is None or n_categories > 0:
            self.n_categories = n_categories
        else:
            raise ValueError(f"`n_categories` must be a positive number. Got {n_categories}")











