# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

"""Hypergraph search orchestration."""

from collections.abc import AsyncGenerator, AsyncIterator
from typing import TYPE_CHECKING

from graphrag_llm.utils import CompletionMessagesBuilder

from graphrag.callbacks.query_callbacks import QueryCallbacks
from graphrag.hypergraph.retrieval import HypergraphRetriever
from graphrag.prompts.query.hypergraph_search_system_prompt import (
    HYPERGRAPH_LOCAL_SEARCH_SYSTEM_PROMPT,
)

if TYPE_CHECKING:
    from graphrag_llm.completion import LLMCompletion
    from graphrag_llm.types import LLMCompletionChunk


class HypergraphSearch:
    """Local-search style response generation backed by hypergraph retrieval."""

    def __init__(
        self,
        model: "LLMCompletion",
        retriever: HypergraphRetriever,
        response_type: str,
        system_prompt: str | None = None,
        callbacks: list[QueryCallbacks] | None = None,
        model_params: dict | None = None,
    ):
        self.model = model
        self.retriever = retriever
        self.response_type = response_type
        self.system_prompt = system_prompt or HYPERGRAPH_LOCAL_SEARCH_SYSTEM_PROMPT
        self.callbacks = callbacks or []
        self.model_params = model_params or {}

    async def stream_search(
        self,
        query: str,
        top_k_hyperedges: int,
        hypergraph_expansion_depth: int,
        hypergraph_max_context_hyperedges: int,
    ) -> AsyncGenerator[str, None]:
        """Retrieve hypergraph context and stream the final response."""
        context = self.retriever.retrieve(
            query=query,
            top_k_hyperedges=top_k_hyperedges,
            expansion_depth=hypergraph_expansion_depth,
            max_context_hyperedges=hypergraph_max_context_hyperedges,
        )
        prompt = self.system_prompt.format(
            context_data=context.context_text,
            response_type=self.response_type,
        )
        messages_builder = (
            CompletionMessagesBuilder()
            .add_system_message(prompt)
            .add_user_message(query)
        )
        for callback in self.callbacks:
            callback.on_context(context.context_records)

        response_stream: AsyncIterator[
            LLMCompletionChunk
        ] = await self.model.completion_async(
            messages=messages_builder.build(),
            stream=True,
            **self.model_params,
        )  # type: ignore

        async for chunk in response_stream:
            response_text = chunk.choices[0].delta.content or ""
            for callback in self.callbacks:
                callback.on_llm_new_token(response_text)
            yield response_text
