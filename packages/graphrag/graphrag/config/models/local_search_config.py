# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

"""Parameterization settings for the local search configuration."""

from typing import Literal

from pydantic import BaseModel, Field

from graphrag.config.defaults import graphrag_config_defaults


class LocalSearchConfig(BaseModel):
    """The default configuration section for Cache."""

    prompt: str | None = Field(
        description="The local search prompt to use.",
        default=graphrag_config_defaults.local_search.prompt,
    )
    completion_model_id: str = Field(
        description="The model ID to use for local search.",
        default=graphrag_config_defaults.local_search.completion_model_id,
    )
    embedding_model_id: str = Field(
        description="The model ID to use for text embeddings.",
        default=graphrag_config_defaults.local_search.embedding_model_id,
    )
    text_unit_prop: float = Field(
        description="The text unit proportion.",
        default=graphrag_config_defaults.local_search.text_unit_prop,
    )
    community_prop: float = Field(
        description="The community proportion.",
        default=graphrag_config_defaults.local_search.community_prop,
    )
    conversation_history_max_turns: int = Field(
        description="The conversation history maximum turns.",
        default=graphrag_config_defaults.local_search.conversation_history_max_turns,
    )
    top_k_entities: int = Field(
        description="The top k mapped entities.",
        default=graphrag_config_defaults.local_search.top_k_entities,
    )
    top_k_relationships: int = Field(
        description="The top k mapped relations.",
        default=graphrag_config_defaults.local_search.top_k_relationships,
    )
    max_context_tokens: int = Field(
        description="The maximum tokens.",
        default=graphrag_config_defaults.local_search.max_context_tokens,
    )
    retrieval_mode: Literal["graph", "hypergraph"] = Field(
        description="Retrieval mode to use for local search.",
        default="graph",
    )
    hypergraph_prompt: str | None = Field(
        description="Prompt to use when retrieval_mode=hypergraph.",
        default=graphrag_config_defaults.local_search.hypergraph_prompt,
    )
    top_k_hyperedges: int = Field(
        description="Top K hyperedges to retrieve for hypergraph mode.",
        default=graphrag_config_defaults.local_search.top_k_hyperedges,
    )
    hypergraph_expansion_depth: int = Field(
        description="Number of adjacent hyperedge expansion hops.",
        default=graphrag_config_defaults.local_search.hypergraph_expansion_depth,
    )
    hypergraph_max_context_hyperedges: int = Field(
        description="Maximum hyperedges to include in context after expansion.",
        default=graphrag_config_defaults.local_search.hypergraph_max_context_hyperedges,
    )
