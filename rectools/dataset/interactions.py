#  Copyright 2022-2025 MTS (Mobile Telesystems)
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

"""Structure for saving user-item interactions."""

import typing as tp

import attr
import numpy as np
import pandas as pd
from scipy import sparse

from rectools import Columns

from .identifiers import IdMap


@attr.s(frozen=True, slots=True)
class Interactions:
    """
    Structure to store info about user-item interactions.

    Usually it's more convenient to use `from_raw` method instead of direct creating.

    Parameters
    ----------
        df : pd.DataFrame
            Table where every row contains user-item interaction and columns are:
                - `Columns.User` - internal user id (non-negative int values);
                - `Columns.Item` - internal item id (non-negative int values);
                - `Columns.Weight` - weight of interaction, float, use ``1`` if interactions have no weight;
                - `Columns.Datetime` - timestamp of interactions,
                  assign random value if you're not going to use it later.
            Extra columns can also be present.
    """

    df: pd.DataFrame = attr.ib()


    @staticmethod
    def convert_weight_and_datetime_types(df: pd.DataFrame) -> None:
        """
        Convert weight column to float and datetime column to datetime64[ns] in-place.

        This method ensures that the specified weight column contains numeric values
        and that the datetime column can be converted to pandas' datetime64[ns] format.
        The conversion is done in-place, so the original DataFrame will be modified.

        Parameters
        ----------
        df : pd.DataFrame
            Input DataFrame that must contain the following columns:
                - `Columns.Weight` - interaction weight;
                - `Columns.Datetime` - interaction timestamp.
        """
        pass



    def __attrs_post_init__(self) -> None:
        """Convert datetime and weight columns to the right data types."""
        self.convert_weight_and_datetime_types(self.df)


    @classmethod
    def from_raw(
        cls, interactions: pd.DataFrame, user_id_map: IdMap, item_id_map: IdMap, keep_extra_cols: bool = False
    ) -> "Interactions":
        """
        Create `Interactions` from dataset with external ids and id mappings.

        Parameters
        ----------
        interactions : pd.DataFrame
            Table where every row contains user-item interaction and columns are:
                - `Columns.User` - user id;
                - `Columns.Item` - item id;
                - `Columns.Weight` - weight of interaction, float, use ``1`` if interactions have no weight;
                - `Columns.Datetime` - timestamp of interactions,
                  assign random value if you're not going to use it later.
        user_id_map : IdMap
            User identifiers mapping.
        item_id_map : IdMap
            Item identifiers mapping.
        keep_extra_cols: bool, default ``False``
            Flag to keep all columns from interactions besides the default ones.

        Returns
        -------
            Interactions
        """
        pass

    def get_user_item_matrix(self, include_weights: bool = True, dtype: tp.Type = np.float32) -> sparse.csr_matrix:
        """
        Form a user-item CSR matrix based on interactions data.

        Parameters
        ----------
        include_weights : bool, default ``True``
             Whether include interaction weights in matrix or not.
             If ``False``, all values in returned matrix will be equal to ``1``.

        Returns
        -------
        csr_matrix
        """
        pass

    def to_external(
        self,
        user_id_map: IdMap,
        item_id_map: IdMap,
        include_weight: bool = True,
        include_datetime: bool = True,
        include_extra_cols: tp.Union[bool, tp.List[str]] = True,
    ) -> pd.DataFrame:
        """
        Convert itself to `pd.DataFrame` with replacing internal user and item ids to external ones.

        Parameters
        ----------
        user_id_map : IdMap
            User id map that has to be used for converting internal user ids to external ones.
        item_id_map : IdMap
            Item id map that has to be used for converting internal item ids to external ones.
        include_weight : bool, default ``True``
            Whether to include weight column into resulting table or not
        include_datetime : bool, default ``True``
            Whether to include datetime column into resulting table or not.
        include_extra_cols: bool or List[str], default ``True``
            If bool, indicates whether to include all extra columns into resulting table or not.
            If list of strings, indicates which extra columns to include into resulting table.

        Returns
        -------
        pd.DataFrame
        """
        pass
