# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

"""A package containing dataframe processing utilities."""

import ast
import json
from typing import Any

import pandas as pd

from graphrag.data_model.schemas import (
    ATTRIBUTES,
    COMMUNITY_CHILDREN,
    COMMUNITY_ID,
    COMMUNITY_LEVEL,
    CONFIDENCE,
    COVARIATE_IDS,
    EDGE_DEGREE,
    EDGE_WEIGHT,
    ENTITY_IDS,
    FINDINGS,
    MEMBER_NODE_IDS,
    N_TOKENS,
    NODE_DEGREE,
    NODE_FREQUENCY,
    PERIOD,
    PROVENANCE,
    RATING,
    RELATIONSHIP_IDS,
    SHORT_ID,
    SIZE,
    TEXT_UNIT_IDS,
)


def _safe_int(series: pd.Series, fill: int = -1) -> pd.Series:
    """Convert a series to int, filling NaN values first."""
    return series.fillna(fill).astype(int)


def split_list_column(value: Any) -> list[Any]:
    r"""Split a column containing a list string into an actual list.

    Handles two CSV serialization formats:
    - Comma-separated (standard ``str(list)``): ``"['a', 'b']"``
    - Newline-separated (pandas ``to_csv`` of numpy arrays):
      ``"['a'\\n 'b']"``

    Both formats are stripped of brackets, quotes, and whitespace so
    that existing indexes produced by the old pandas-based indexer
    remain readable.
    """
    if isinstance(value, str):
        if not value:
            return []
        normalized = value.replace("\n", ",")
        items = [item.strip("[] '\"") for item in normalized.split(",")]
        return [item for item in items if item]
    return value


def _split_dict_column(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        if not value:
            return {}
        try:
            parsed = json.loads(value)
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            try:
                parsed = ast.literal_eval(value)
                return parsed if isinstance(parsed, dict) else {}
            except (ValueError, SyntaxError):
                return {}
    return {}


# Backward-compatible alias so internal callers keep working.
_split_list_column = split_list_column


def entities_typed(df: pd.DataFrame) -> pd.DataFrame:
    """Return the entities dataframe with correct types, in case it was stored in a weakly-typed format."""
    if SHORT_ID in df.columns:
        df[SHORT_ID] = _safe_int(df[SHORT_ID])
    if TEXT_UNIT_IDS in df.columns:
        df[TEXT_UNIT_IDS] = df[TEXT_UNIT_IDS].apply(_split_list_column)
    if NODE_FREQUENCY in df.columns:
        df[NODE_FREQUENCY] = _safe_int(df[NODE_FREQUENCY], 0)
    if NODE_DEGREE in df.columns:
        df[NODE_DEGREE] = _safe_int(df[NODE_DEGREE], 0)

    return df


def relationships_typed(df: pd.DataFrame) -> pd.DataFrame:
    """Return the relationships dataframe with correct types, in case it was stored in a weakly-typed format."""
    if SHORT_ID in df.columns:
        df[SHORT_ID] = _safe_int(df[SHORT_ID])
    if EDGE_WEIGHT in df.columns:
        df[EDGE_WEIGHT] = df[EDGE_WEIGHT].astype(float)
    if EDGE_DEGREE in df.columns:
        df[EDGE_DEGREE] = _safe_int(df[EDGE_DEGREE], 0)
    if TEXT_UNIT_IDS in df.columns:
        df[TEXT_UNIT_IDS] = df[TEXT_UNIT_IDS].apply(_split_list_column)

    return df


def communities_typed(df: pd.DataFrame) -> pd.DataFrame:
    """Return the communities dataframe with correct types, in case it was stored in a weakly-typed format."""
    if SHORT_ID in df.columns:
        df[SHORT_ID] = df[SHORT_ID].astype(int)
    df[COMMUNITY_ID] = df[COMMUNITY_ID].astype(int)
    df[COMMUNITY_LEVEL] = df[COMMUNITY_LEVEL].astype(int)
    df[COMMUNITY_CHILDREN] = df[COMMUNITY_CHILDREN].apply(_split_list_column)
    if ENTITY_IDS in df.columns:
        df[ENTITY_IDS] = df[ENTITY_IDS].apply(_split_list_column)
    if RELATIONSHIP_IDS in df.columns:
        df[RELATIONSHIP_IDS] = df[RELATIONSHIP_IDS].apply(_split_list_column)
    if TEXT_UNIT_IDS in df.columns:
        df[TEXT_UNIT_IDS] = df[TEXT_UNIT_IDS].apply(_split_list_column)
    df[PERIOD] = df[PERIOD].astype(str)
    df[SIZE] = df[SIZE].astype(int)

    return df


def community_reports_typed(df: pd.DataFrame) -> pd.DataFrame:
    """Return the community reports dataframe with correct types, in case it was stored in a weakly-typed format."""
    if SHORT_ID in df.columns:
        df[SHORT_ID] = df[SHORT_ID].astype(int)
    df[COMMUNITY_ID] = df[COMMUNITY_ID].astype(int)
    df[COMMUNITY_LEVEL] = df[COMMUNITY_LEVEL].astype(int)
    df[COMMUNITY_CHILDREN] = df[COMMUNITY_CHILDREN].apply(_split_list_column)
    df[RATING] = df[RATING].astype(float)
    df[FINDINGS] = df[FINDINGS].apply(_split_list_column)
    df[SIZE] = df[SIZE].astype(int)

    return df


def covariates_typed(df: pd.DataFrame) -> pd.DataFrame:
    """Return the covariates dataframe with correct types, in case it was stored in a weakly-typed format."""
    if SHORT_ID in df.columns:
        df[SHORT_ID] = df[SHORT_ID].astype(int)

    return df


def text_units_typed(df: pd.DataFrame) -> pd.DataFrame:
    """Return the text units dataframe with correct types, in case it was stored in a weakly-typed format."""
    if SHORT_ID in df.columns:
        df[SHORT_ID] = df[SHORT_ID].astype(int)
    df[N_TOKENS] = df[N_TOKENS].astype(int)
    if ENTITY_IDS in df.columns:
        df[ENTITY_IDS] = df[ENTITY_IDS].apply(_split_list_column)
    if RELATIONSHIP_IDS in df.columns:
        df[RELATIONSHIP_IDS] = df[RELATIONSHIP_IDS].apply(_split_list_column)
    if COVARIATE_IDS in df.columns:
        df[COVARIATE_IDS] = df[COVARIATE_IDS].apply(_split_list_column)

    return df


def documents_typed(df: pd.DataFrame) -> pd.DataFrame:
    """Return the documents dataframe with correct types, in case it was stored in a weakly-typed format."""
    if SHORT_ID in df.columns:
        df[SHORT_ID] = df[SHORT_ID].astype(int)
    if TEXT_UNIT_IDS in df.columns:
        df[TEXT_UNIT_IDS] = df[TEXT_UNIT_IDS].apply(_split_list_column)

    return df


def hyperedges_typed(df: pd.DataFrame) -> pd.DataFrame:
    """Return the hyperedges dataframe with correctly typed columns."""
    if SHORT_ID in df.columns:
        df[SHORT_ID] = _safe_int(df[SHORT_ID], 0)
    if MEMBER_NODE_IDS in df.columns:
        df[MEMBER_NODE_IDS] = df[MEMBER_NODE_IDS].apply(_split_list_column)
    if ATTRIBUTES in df.columns:
        df[ATTRIBUTES] = df[ATTRIBUTES].apply(_split_dict_column)
    if PROVENANCE in df.columns:
        df[PROVENANCE] = df[PROVENANCE].apply(_split_dict_column)
    if CONFIDENCE in df.columns:
        df[CONFIDENCE] = df[CONFIDENCE].astype(float)
    return df
