#  Copyright 2026 MTS (Mobile Telesystems)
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
from collections import defaultdict
from functools import reduce

import numpy as np
import pandas as pd
import typing_extensions as tpe

from rectools import Columns
from rectools.dataset import Dataset
from rectools.dataset.identifiers import ExternalIds
from rectools.exceptions import NotFittedForStageError
from rectools.model_selection import Splitter
from rectools.models.base import ErrorBehaviour, ModelBase


@tp.runtime_checkable
class ClassifierBase(tp.Protocol):
    """
    A protocol that defines the interface for a classifier model. Classes implementing this protocol
    should provide methods for fitting the model and predicting class probabilities.

    Methods
    -------
    fit
        Fit the classifier to the training data.
    predict_proba
        Predict class probabilities for the given input data. The implementation should return
        an array where each element is a probability distribution over the classes.
    """

    def fit(self, *args: tp.Any, **kwargs: tp.Any) -> tpe.Self:
        """
        Fit the classifier to the training data.

        Parameters
        ----------
        *args : any
            Positional arguments for fitting the classifier.
        **kwargs : any
            Keyword arguments for fitting the classifier.

        Returns
        -------
        tpe.Self
            The fitted classifier instance.
        """

    def predict_proba(self, *args: tp.Any, **kwargs: tp.Any) -> np.ndarray:
        """
        Predict class probabilities for the given input data.

        Parameters
        ----------
        *args : any
            Positional arguments for predicting probabilities.
        **kwargs : any
            Keyword arguments for predicting probabilities.

        Returns
        -------
        np.ndarray
            An array of predicted probabilities, where each element is a distribution over the classes.
        """


@tp.runtime_checkable
class RankerBase(tp.Protocol):
    """
    A protocol that defines the interface for a ranker model. Classes implementing this protocol
    should provide methods for fitting the model and predicting scores for ranking.

    Methods
    -------
    fit
        Fit the ranker to the training data.
    predict
        Predict scores for the given input data. The implementation should return an array of
        scores that can be used for ranking items.
    """

    def fit(self, *args: tp.Any, **kwargs: tp.Any) -> tpe.Self:
        """
        Fit the ranker to the training data.

        Parameters
        ----------
        *args : any
            Positional arguments for fitting the ranker.
        **kwargs : any
            Keyword arguments for fitting the ranker.

        Returns
        -------
        tpe.Self
            The fitted ranker instance.
        """

    def predict(self, *args: tp.Any, **kwargs: tp.Any) -> np.ndarray:
        """
        Predict scores for the given input data.

        Parameters
        ----------
        *args : any
            Positional arguments for predicting scores.
        **kwargs : any
            Keyword arguments for predicting scores.

        Returns
        -------
        np.ndarray
            An array of predicted scores, which can be used for ranking items.
        """


class Reranker:
    """
    A class used to re-rank candidates from first stage using ranking model.
    The model can be either a classifier or a ranker.
    """

    def __init__(
        self,
        model: tp.Union[ClassifierBase, RankerBase],
        fit_kwargs: tp.Optional[tp.Dict[str, tp.Any]] = None,
    ):
        """
        Initialize the Reranker with `model` and `fit_kwargs`.

        Parameters
        ----------
        model : ClassifierBase | RankerBase
            Ranking model. It must implement `fit` and `predict` or `predict_proba`.
        fit_kwargs : dict(str -> any), optional, default ``None``
            Additional keyword arguments to pass to the model's fit method.
        """
        self.model = model
        self.fit_kwargs = fit_kwargs

    def prepare_fit_kwargs(self, candidates_with_target: pd.DataFrame) -> tp.Dict[str, tp.Any]:
        """
        Prepare the keyword arguments for fitting the model, based on the provided candidates with targets.

        Parameters
        ----------
        candidates_with_target : pd.DataFrame
            A DataFrame containing the features and target labels for the candidates.

        Returns
        -------
        dict(str -> any)
            A dictionary containing the features (`X`) and target labels (`y`) for fitting the model.
        """
        pass

    def fit(self, candidates_with_target: pd.DataFrame) -> None:
        """
        Fit the model using the provided candidates with target labels.

        Parameters
        ----------
        candidates_with_target : pd.DataFrame
            A DataFrame containing the features and target labels for the candidates.
        """
        pass

    def predict_scores(self, candidates: pd.DataFrame) -> np.ndarray:
        """
        Predict scores for the provided candidates using the fitted model.

        Parameters
        ----------
        candidates : pd.DataFrame
            A DataFrame containing the features for the candidates.

        Returns
        -------
        np.ndarray
            An array containing the predicted scores for each candidate. If the model is a classifier, the scores
            represent probabilities for the positive class.
        """
        pass

    @classmethod
    def recommend(cls, scored_pairs: pd.DataFrame, k: int, add_rank_col: bool = True) -> pd.DataFrame:
        """
        Generate top-k recommendations for each user based on the provided scores.

        Parameters
        ----------
        scored_pairs : pd.DataFrame
            A DataFrame containing user-item pairs with associated scores.
            The DataFrame must have columns `Columns.User` and `Columns.Score`.
        k : int
            The number of top items to recommend for each user.
        add_rank_col : bool, default ``True``
            Whether to add a rank column to the resulting DataFrame, indicating the rank
            of each item within the user's recommendations.

        Returns
        -------
        pd.DataFrame
            A DataFrame containing the top-k recommended items for each user. If `add_rank_col` is True, the DataFrame
            will include an additional column `Columns.Rank` for the rank of each item.
        """
        pass


class CandidateFeatureCollector:
    """
    Base class for collecting features for candidates user-item pairs. Useful for creating train with features for
    CandidateRankingModel.
    Using this in CandidateRankingModel will result in not adding any features at all.
    Inherit from this class and rewrite private methods to grab features from dataset and external sources
    """

    # TODO: this class can be used in pipelines directly. It will keep scores and ranks and add nothing
    # TODO: create an inherited class that will get all features from dataset?




    def collect_features(
        self, useritem: pd.DataFrame, dataset: Dataset, fold_info: tp.Optional[tp.Dict[str, tp.Any]]
    ) -> pd.DataFrame:
        """
        Collect features for users-item pairs from any desired sources.

        Parameters
        ----------
        useritem : pd.DataFrame
            Candidates with score/rank features from first stage. Ids are either external or 1x internal
        dataset : Dataset
            Dataset will have either external -> 2x internal id maps to internal -> 2x internal.
        fold_info : dict(str -> any), optional, default ``None``
            Fold info from splitter can be used for adding time-based features.

        Returns
        -------
        pd.DataFrame
            `useritem` dataframe enriched with features for users, items and useritem pairs.
        """
        pass


class NegativeSamplerBase:
    """A base class for negative sampling."""

    def sample_negatives(self, train: pd.DataFrame) -> pd.DataFrame:
        """
        Sample negative examples from the given training data.

        Parameters
        ----------
        train : pd.DataFrame
            A DataFrame containing the training data from which negative examples will be sampled.

        Returns
        -------
        pd.DataFrame
            A DataFrame containing the sampled negative examples.
        """
        raise NotImplementedError()


class PerUserNegativeSampler(NegativeSamplerBase):
    """
    A negative sampler that samples a specified number of negative examples per user from the training data.
    This class implements a per-user negative sampling strategy, where a fixed number of negative examples are
    randomly selected for each user.
    """

    def __init__(
        self,
        n_negatives: int = 3,
        random_state: tp.Optional[int] = None,
    ):
        """
        Initialize the PerUserNegativeSampler with `n_negatives` and `random_state`.

        Parameters
        ----------
        n_negatives : int, default ``3``
            The number of negative examples to sample for each user.
        random_state : int, optional, default ``None``
            An optional random seed for reproducibility of the sampling process.
        """
        self.n_negatives = n_negatives
        self.random_state = random_state

    def sample_negatives(self, train: pd.DataFrame) -> pd.DataFrame:
        """
        Sample negative examples from the given training data for each user.

        Parameters
        ----------
        train : pd.DataFrame
            A DataFrame containing the training data with user-item interactions.

        Returns
        -------
        pd.DataFrame
            A DataFrame containing the sampled training data, which includes the specified number of negative
            examples per user along with all positive examples. The resulting DataFrame is shuffled.
        """
        pass


class CandidateGenerator:
    """
    A class responsible for generating recommendation candidates using a specified model. The generator
    can be configured to retain or discard ranks and scores, and it supports both training and recommendation
    modes.
    """

    def __init__(
        self,
        model: ModelBase,
        num_candidates: int,
        keep_ranks: bool,
        keep_scores: bool,
        scores_fillna_value: tp.Optional[float] = None,
        ranks_fillna_value: tp.Optional[float] = None,
    ):
        """
        Initialize the CandidateGenerator with model, num_candidates, keep_ranks, keep_scores,
        scores_fillna_value and ranks_fillna_value.

        Parameters
        ----------
        model : ModelBase
            The model used for generating recommendation candidates.
        num_candidates : int
            The number of candidates to generate for each user.
        keep_ranks : bool
            Whether to include rank information in the generated candidates.
        keep_scores : bool
            Whether to include score information in the generated candidates.
        scores_fillna_value : float, optional, default ``None``
            The value to fill missing scores with, if any. If None, missing scores are not filled.
        ranks_fillna_value : float, optional, default ``None``
            The value to fill missing ranks with, if any. If None, missing ranks are not filled.
        """
        self.model = model
        self.num_candidates = num_candidates
        self.keep_ranks = keep_ranks
        self.keep_scores = keep_scores
        self.scores_fillna_value = scores_fillna_value
        self.ranks_fillna_value = ranks_fillna_value
        self.is_fitted_for_train = False
        self.is_fitted_for_recommend = False

    def fit(self, dataset: Dataset, for_train: bool) -> None:
        """
        Fit the model using the provided dataset, configuring the generator for either training or recommendation.

        Parameters
        ----------
        dataset : Dataset
            The dataset to fit the model with. This should contain the necessary data for training or recommending.
        for_train : bool
            If True, configure the generator for training; otherwise, configure it for recommendation.
        """
        pass

    def generate_candidates(
        self,
        users: ExternalIds,
        dataset: Dataset,
        filter_viewed: bool,
        for_train: bool,
        items_to_recommend: tp.Optional[ExternalIds] = None,
        on_unsupported_targets: ErrorBehaviour = "raise",
    ) -> pd.DataFrame:
        """
        Generate candidates for recommendations.

        Parameters
        ----------
        users : ExternalIds
            The users for whom to generate recommendation candidates.
        dataset : Dataset
            The dataset containing user-item interactions and additional data needed for recommendation.
        filter_viewed : bool
            Whether to filter out items that have already been viewed by the user.
        for_train : bool
            Whether the candidates are being generated for training purposes.
        items_to_recommend : ExternalIds, optional, default ``None``
            Specific items to recommend. If None, recommend from all available items.
        on_unsupported_targets : ErrorBehaviour, default ``"raise"``
            Behavior when encountering unsupported targets. Can be "raise" to raise an error.

        Returns
        -------
        pd.DataFrame
            A DataFrame containing the generated recommendation candidates.
        """
        pass


class CandidateRankingModel(ModelBase):
    """Candidate Ranking Model for recommendation systems."""

    def __init__(
        self,
        candidate_generators: tp.List[CandidateGenerator],
        splitter: Splitter,
        reranker: Reranker,
        sampler: tp.Optional[NegativeSamplerBase] = None,
        feature_collector: tp.Optional[CandidateFeatureCollector] = None,
        verbose: int = 0,
    ) -> None:
        """
        Initialize the CandidateRankingModel with candidate generators, splitter, reranker, sampler
        and feature collector.

        Parameters
        ----------
        candidate_generators : list(CandidateGenerator)
            List of candidate generators.
        splitter : Splitter
            Splitter for dataset splitting by train and test sets.
            Must have only one fold.
        reranker : Reranker
            Reranker for reranking candidates.
        sampler : NegativeSamplerBase, optional, default ``None``
            Sampler for negative sampling.
            If set as ``None``, ``PerUserNegativeSampler()`` will be used.
        feature_collector : CandidateFeatureCollector, optional, default ``None``
            Collector for user-item features.
            If set as ``None``, ``CandidateFeatureCollector()`` will be used.
        verbose : int, default ``0``
            Verbosity level.
        """
        super().__init__(verbose=verbose)

        if hasattr(splitter, "n_splits"):
            if splitter.n_splits != 1:
                raise ValueError("Splitter must have only one fold")

        if sampler is None:
            sampler = PerUserNegativeSampler()
        if feature_collector is None:
            feature_collector = CandidateFeatureCollector()

        self.splitter = splitter
        self.sampler = sampler
        self.reranker = reranker
        self.cand_gen_dict = self._create_cand_gen_dict(candidate_generators)
        self.feature_collector = feature_collector

    def _create_cand_gen_dict(
        self, candidate_generators: tp.List[CandidateGenerator]
    ) -> tp.Dict[str, CandidateGenerator]:
        """
        Create a dictionary of candidate generators with unique identifiers.

        Parameters
        ----------
        candidate_generators : list(CandidateGenerator)
            List of candidate generators.

        Returns
        -------
        dict(str -> CandidateGenerator)
            Dictionary with candidate generator identifiers as keys and candidate generators as values.
        """
        pass

    def split_to_history_dataset_and_train_targets(
        self, dataset: Dataset, splitter: Splitter
    ) -> tp.Tuple[Dataset, pd.DataFrame, tp.Dict[str, tp.Any]]:
        """
        Split interactions into history and train sets for first-stage and second-stage model training.

        Parameters
        ----------
        dataset : Dataset
            The dataset to split.
        splitter : Splitter
            The splitter to use for splitting the dataset.

        Returns
        -------
        Dataset, pd.DataFrame, dict(str -> any)
            Tuple containing the history dataset, train targets, and fold information.
        """
        pass

    def _fit(self, dataset: Dataset, *args: tp.Any, refit_candidate_generators: bool = True, **kwargs: tp.Any) -> None:
        """
        Fits all first-stage models on history dataset
        Generates candidates
        Sets targets
        Samples negatives
        Collects features for candidates
        Trains reranker on prepared train
        Fits all first-stage models on full dataset
        """
        pass

    def get_train_with_targets_for_reranker(self, dataset: Dataset) -> pd.DataFrame:
        """
        Prepare training data for the reranker.

        Parameters
        ----------
        dataset : Dataset
            The dataset to prepare training data from.

        Returns
        -------
        pd.DataFrame
            DataFrame containing training data with targets and 2 extra columns: `Columns.User`, `Columns.Item`.
        """
        pass

    def get_full_candidates_with_targets(self, train_targets: pd.DataFrame, history_dataset: Dataset) -> pd.DataFrame:
        """
        Prepare candidates with target values set from first-stage candidate generators.

        Parameters
        ----------
        train_targets : pd.DataFrame
            DataFrame containing training targets.
        history_dataset : Dataset
            The dataset to fit the candidate generators on.

        Returns
        -------
        pd.DataFrame
            DataFrame with target values set.
        """
        pass

    def _set_targets_to_candidates(self, candidates: pd.DataFrame, train_targets: pd.DataFrame) -> pd.DataFrame:
        """
        Set target values to the candidate items.

        Parameters
        ----------
        candidates : pd.DataFrame
            DataFrame containing candidate items.
        train_targets : pd.DataFrame
            DataFrame containing training targets.

        Returns
        -------
        pd.DataFrame
            DataFrame with target values set.
        """
        pass

    def _fit_candidate_generators(self, dataset: Dataset, for_train: bool) -> None:
        """
        Fit the first-stage candidate generators on the dataset.

        Parameters
        ----------
        dataset : Dataset
            The dataset to fit the candidate generators on.
        for_train : bool
            Whether the fitting is for training or not.
        """
        pass

    def _get_candidates_from_first_stage(
        self,
        users: ExternalIds,
        dataset: Dataset,
        filter_viewed: bool,
        for_train: bool,
        items_to_recommend: tp.Optional[ExternalIds] = None,
        on_unsupported_targets: ErrorBehaviour = "raise",
    ) -> pd.DataFrame:
        """
        Get candidates from the first-stage models.

        Parameters
        ----------
        users : ExternalIds
            List of user IDs to get candidates for.
        dataset : Dataset
            The dataset to get candidates from.
        filter_viewed : bool
            Whether to filter already viewed items.
        for_train : bool
            Whether the candidates are for training or not.
        items_to_recommend : ExternalIds, optional, default ``None``
            List of items to recommend.

        Returns
        -------
        pd.DataFrame
            DataFrame containing the candidates.
        """
        pass

    def _process_ranks_and_scores(
        self,
        all_candidates: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Process ranks and scores of the candidates.

        Parameters
        ----------
        all_candidates : pd.DataFrame
            DataFrame containing all candidates.

        Returns
        -------
        pd.DataFrame
            DataFrame with processed ranks and scores.
        """
        pass

    def recommend(
        self,
        users: ExternalIds,
        dataset: Dataset,
        k: int,
        filter_viewed: bool,
        items_to_recommend: tp.Optional[ExternalIds] = None,
        add_rank_col: bool = True,
        on_unsupported_targets: ErrorBehaviour = "raise",
        context: tp.Optional[pd.DataFrame] = None,
        force_fit_candidate_generators: bool = False,
    ) -> pd.DataFrame:
        """
        Generate k recommendations for specified users using the dataset.

        Parameters
        ----------
        users : ExternalIds
            List of user ids for whom recommendations are generated.
        dataset : Dataset
            Dataset containing user-item interaction data and possibly additional features.
        k : int
            The number of recommendations to generate for each user.
        filter_viewed : bool
            If true, viewed items will be excluded from the recommendations.
        items_to_recommend : ExternalIds, optional, default ``None``
            List of item ids from which recommendations should be generated.
            If not provided, it will include all items available in the dataset.
        add_rank_col : bool, default ``True``
            If true, a rank column is added to the returned DataFrame.
            The rank column shows the position of the item in the sorted order of predictions.
        on_unsupported_targets : ErrorBehaviour, default ``"raise"``
            Controls the behavior when a target is encountered during prediction,
            for which the Model makes no prediction.
            If "raise", a ValueError is raised. If "warn", it outputs a warning,
            and if "ignore", it silently continues.
        context : pd.DataFrame, optional, default ``None``
            Is not supported for this model. If provided, it will be ignored.
        force_fit_candidate_generators : bool, default ``False``
            If true, the candidate generators are fitted even if they are already fitted.

        Returns
        -------
        pd.DataFrame
            DataFrame with the recommended items for users.
        """
        pass
