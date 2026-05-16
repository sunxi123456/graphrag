# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

"""Hypergraph retrieval implementation."""

from dataclasses import dataclass

import pandas as pd
from graphrag_vectors import VectorStore

from graphrag.data_model.entity import Entity
from graphrag.hypergraph.hyperedge import HyperEdge


@dataclass
class HypergraphRetrievalResult:
    """Structured hypergraph retrieval output."""

    context_records: dict[str, pd.DataFrame]
    context_text: str


class HypergraphRetriever:
    """Retriever that searches hyperedges and expands by shared member nodes."""

    def __init__(
        self,
        hyperedges: list[HyperEdge],
        entities: list[Entity],
        hyperedge_embeddings: VectorStore,
        text_embedder,
    ):
        self._hyperedges = {edge.id: edge for edge in hyperedges}
        self._entities = {entity.id: entity for entity in entities}
        self._node_to_hyperedges = self._build_node_to_hyperedges(hyperedges)
        self._hyperedge_embeddings = hyperedge_embeddings
        self._text_embedder = text_embedder

    def retrieve(
        self,
        query: str,
        top_k_hyperedges: int,
        expansion_depth: int,
        max_context_hyperedges: int,
    ) -> HypergraphRetrievalResult:
        """Retrieve top hyperedges and optionally expand over shared nodes."""
        initial_results = self._hyperedge_embeddings.similarity_search_by_text(
            text=query,
            text_embedder=lambda t: (
                self._text_embedder.embedding(input=[t]).first_embedding
            ),
            k=top_k_hyperedges,
            include_vectors=False,
        )
        selected_ids = [str(result.document.id) for result in initial_results]
        ordered_ids = self._expand(
            selected_ids, expansion_depth, max_context_hyperedges
        )
        selected_edges = [
            self._hyperedges[edge_id]
            for edge_id in ordered_ids
            if edge_id in self._hyperedges
        ]
        selected_node_ids = sorted({
            node_id for edge in selected_edges for node_id in edge.member_node_ids
        })
        selected_nodes = [
            self._entities[node_id]
            for node_id in selected_node_ids
            if node_id in self._entities
        ]

        hyperedges_df = pd.DataFrame([
            {
                "id": edge.id,
                "member_node_ids": edge.member_node_ids,
                "timestamp": edge.timestamp,
                "location": edge.location,
                "confidence": edge.confidence,
                "provenance": edge.provenance,
                "attributes": edge.attributes,
            }
            for edge in selected_edges
        ])
        nodes_df = pd.DataFrame([
            {
                "id": node.short_id if node.short_id else node.id,
                "entity_id": node.id,
                "entity": node.title,
                "description": node.description or "",
                "type": node.type or "",
            }
            for node in selected_nodes
        ])

        context_text = self._format_context(hyperedges_df, nodes_df)
        return HypergraphRetrievalResult(
            context_records={
                "hyperedges": hyperedges_df,
                "member_nodes": nodes_df,
            },
            context_text=context_text,
        )

    def _expand(
        self,
        selected_ids: list[str],
        expansion_depth: int,
        max_context_hyperedges: int,
    ) -> list[str]:
        ordered_ids: list[str] = []
        seen: set[str] = set()
        frontier: list[str] = []
        for edge_id in selected_ids:
            if edge_id not in seen:
                seen.add(edge_id)
                ordered_ids.append(edge_id)
                frontier.append(edge_id)

        for _ in range(expansion_depth):
            if len(ordered_ids) >= max_context_hyperedges:
                break
            next_frontier: list[str] = []
            for edge_id in frontier:
                edge = self._hyperedges.get(edge_id)
                if edge is None:
                    continue
                for node_id in edge.member_node_ids:
                    for adjacent_id in self._node_to_hyperedges.get(node_id, []):
                        if adjacent_id in seen:
                            continue
                        seen.add(adjacent_id)
                        ordered_ids.append(adjacent_id)
                        next_frontier.append(adjacent_id)
                        if len(ordered_ids) >= max_context_hyperedges:
                            return ordered_ids
            frontier = next_frontier
            if not frontier:
                break
        return ordered_ids

    @staticmethod
    def _build_node_to_hyperedges(hyperedges: list[HyperEdge]) -> dict[str, list[str]]:
        node_map: dict[str, list[str]] = {}
        for edge in hyperedges:
            for node_id in edge.member_node_ids:
                node_map.setdefault(node_id, []).append(edge.id)
        return node_map

    @staticmethod
    def _format_context(hyperedges_df: pd.DataFrame, nodes_df: pd.DataFrame) -> str:
        hyperedges_text = hyperedges_df.to_csv(index=False, sep="|")
        nodes_text = nodes_df.to_csv(index=False, sep="|")
        return f"Hyperedges\n{hyperedges_text}\nMemberNodes\n{nodes_text}"
