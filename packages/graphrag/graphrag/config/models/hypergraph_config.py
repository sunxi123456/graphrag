# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

"""Hypergraph indexing configuration settings."""

from typing import Literal

from pydantic import BaseModel, Field

from graphrag.config.defaults import graphrag_config_defaults


class HypergraphConfig(BaseModel):
    """Configuration section for hypergraph extraction/indexing."""

    enabled: bool = Field(
        description="Enable hypergraph event extraction and indexing.",
        default=graphrag_config_defaults.hypergraph.enabled,
    )
    grouping_strategy: Literal["chunk", "document"] = Field(
        description="Strategy used to group extracted graph outputs into candidate events.",
        default="chunk",
    )
