#  Copyright 2024 MTS (Mobile Telesystems)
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

"""Debias module."""

import typing as tp
from collections import defaultdict

import attr
import pandas as pd

from rectools import Columns

from .base import MetricAtK


@attr.s(frozen=True)
class DebiasConfig:
    """
    Config for debiasing method parameters.

    Parameters
    ----------
    iqr_coef : float, default 1.5
        The interquartile range (IQR) coefficient required to calculate the maximum accepted popularity border
        (Q3 + iqr_coef * IQR), which is necessary to down-sample every item to a value that does not exceed it.
    random_state : int, optional, default None
        Pseudorandom number generator state to control the down-sampling.
    """

    iqr_coef: float = attr.ib(default=1.5)
    random_state: tp.Optional[int] = attr.ib(default=None)


@attr.s
class DebiasableMetrikAtK(MetricAtK):
    """
    Debiasing metric base class.

    Warning: This class should not be used directly.
    Use derived classes instead.

    Parameters
    ----------
    k : int
        Number of items at the top of recommendations list that will be used to calculate metric.
    debias_config : DebiasConfig, default None
        Config with debias method parameters (iqr_coef, random_state).
    """

    debias_config: DebiasConfig = attr.ib(default=None)



def debias_interactions(interactions: pd.DataFrame, config: DebiasConfig) -> pd.DataFrame:
    """
    Down-sample the size of interactions, excluding some interactions with popular items.

    Algorithm:

        1. Calculate item "popularity"
        (here: number of unique users that had interaction with the item) distribution from interactions;
        2. Find first (Q1) and third (Q3) quartiles in items "popularity" distribution;
        3. Calculate interquartile range (IQR) = Q3 - Q1;
        4. Calculate maximum value inside by formula: Q3 + iqr_coef * IQR;
        5. Down-sample for all exceeding items in interactions,
        randomly keeping the maximum group of users to a size not exceeding
        maximum value inside

    Parameters
    ----------
    interactions : pd.DataFrame
        Table with previous user-item interactions,
        with columns `Columns.User`, `Columns.Item`.
    config : DebiasConfig
        Config with debias method parameters (iqr_coef, random_state).

    Returns
    -------
    pd.DataFrame
        Downsampling interactions.
    """
    pass


def calc_debiased_fit_task(
    metrics: tp.Iterable[DebiasableMetrikAtK],
    interactions: pd.DataFrame,
    prev_debiased_interactions: tp.Optional[tp.Dict[DebiasConfig, pd.DataFrame]] = None,
) -> tp.Dict[DebiasConfig, tp.Tuple[int, pd.DataFrame]]:
    """
    Calculate for each of the unique debias configs `k_max` and debiased `interactions`
    to then apply them in the `fit` methods of the corresponding metrics.

    Parameters
    ----------
    metrics : tp.Iteraple[DebiasableMetrikAtK]
        Dict of metric objects to calculate, where key is metric name and value is metric object.
    interactions : pd.DataFrame
        Interactions or merging table with columns `Columns.User`, `Columns.Item`, `Columns.Rank` (for merging).
        Obligatory only for some types of metrics.
    prev_debiased_interactions : dict(DebiasConfig->pd.DataFrame]), optinonal
        Debiased interactions for certain debias configs calculated earlier.

    Returns
    -------
    dict(DebiasConfig->list[(int | pd.DataFrame)])
        Dictionary, where key is debias config
        and values are a tuple of the corresponding `k_max` and debiased `interactions`.
    """
    pass


def debias_for_metric_configs(
    metrics: tp.Iterable[DebiasableMetrikAtK],
    interactions: pd.DataFrame,
    prev_debiased_interactions: tp.Optional[tp.Dict[DebiasConfig, pd.DataFrame]] = None,
) -> tp.Dict[DebiasConfig, pd.DataFrame]:
    """
    Calculate for each of the unique debias configs debiased `interactions`.

    Parameters
    ----------
        metrics : tp.Iterable[DebiasableMetrikAtK]
            List of metrics to calculate debiased differential metrics for.
        interactions : pd.DataFrame
            List of interactions to calculate debiased differential metrics for.
        prev_debiased_interactions : dict(DebiasConfig->pd.DataFrame]), optinonal
            Debiased interactions for certain debias configs calculated earlier.

    Returns
    -------
    dict(DebiasConfig->pd.DataFrame])
        Dictionary, where key is debias config and values are debiased `interactions`.
    """
    pass
