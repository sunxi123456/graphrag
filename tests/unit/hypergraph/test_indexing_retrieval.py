# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

from typing import Any, cast

import pandas as pd
from graphrag.data_model.entity import Entity
from graphrag.hypergraph.hyperedge import HyperEdge
from graphrag.hypergraph.indexing import build_hyperedges
from graphrag.hypergraph.retrieval import HypergraphRetriever
from graphrag_vectors import (
    TextEmbedder,
    VectorStore,
    VectorStoreDocument,
    VectorStoreSearchResult,
)


class _FakeTextEmbedder:
    class _Result:
        first_embedding = (1.0, 0.0, 0.0)

    def embedding(self, texts: list[str] | None = None, **kwargs):
        del texts, kwargs
        return self._Result()


class _MockVectorStore(VectorStore):
    def __init__(self, documents: list[VectorStoreDocument]):
        super().__init__(index_name="mock")
        self.documents = documents

    def connect(self) -> None:
        return None

    def create_index(self) -> None:
        return None

    def load_documents(self, documents: list[VectorStoreDocument]) -> None:
        self.documents = documents

    def similarity_search_by_vector(
        self,
        query_embedding: list[float],
        k: int = 10,
        select: list[str] | None = None,
        filters: Any = None,
        include_vectors: bool = True,
    ) -> list[VectorStoreSearchResult]:
        return [
            VectorStoreSearchResult(document=document, score=1.0)
            for document in self.documents[:k]
        ]

    def similarity_search_by_text(
        self,
        text: str,
        text_embedder: TextEmbedder,
        k: int = 10,
        select: list[str] | None = None,
        filters: Any = None,
        include_vectors: bool = True,
    ) -> list[VectorStoreSearchResult]:
        return self.similarity_search_by_vector(
            query_embedding=text_embedder(text) or [],
            k=k,
            select=select,
            filters=filters,
            include_vectors=include_vectors,
        )

    def search_by_id(
        self, id: str, select: list[str] | None = None, include_vectors: bool = True
    ) -> VectorStoreDocument:
        return next(document for document in self.documents if str(document.id) == id)

    def count(self) -> int:
        return len(self.documents)

    def remove(self, ids: list[str]) -> None:
        return None

    def update(self, document: VectorStoreDocument) -> None:
        return None


def test_build_hyperedges_and_retrieve_context():
    entities = pd.DataFrame([
        {"id": "e1", "title": "field-A"},
        {"id": "e2", "title": "rice"},
        {"id": "e3", "title": "blast-disease"},
    ])
    relationships = pd.DataFrame([
        {
            "id": "r1",
            "source": "rice",
            "target": "blast-disease",
            "weight": 0.8,
            "text_unit_ids": ["t1"],
        }
    ])
    text_units = pd.DataFrame([
        {
            "id": "t1",
            "document_id": "d1",
            "entity_ids": ["e1", "e2", "e3"],
            "relationship_ids": ["r1"],
        }
    ])
    documents = pd.DataFrame([
        {"id": "d1", "creation_date": "2024-06-01", "raw_data": {"location": "plot-9"}}
    ])

    hyperedges_df = build_hyperedges(
        entities=entities,
        relationships=relationships,
        text_units=text_units,
        documents=documents,
        grouping_strategy="chunk",
    )
    assert len(hyperedges_df) == 1
    assert hyperedges_df.iloc[0]["provenance"]["document_id"] == "d1"

    hyperedges = [
        HyperEdge.from_dict(cast("dict[str, Any]", record))
        for record in hyperedges_df.reset_index(drop=True).to_dict("records")
    ]
    vector_store = _MockVectorStore([
        VectorStoreDocument(id=hyperedges[0].id, vector=[1.0, 0.0, 0.0])
    ])
    retriever = HypergraphRetriever(
        hyperedges=hyperedges,
        entities=[
            Entity(id="e1", short_id="1", title="field-A"),
            Entity(id="e2", short_id="2", title="rice"),
            Entity(id="e3", short_id="3", title="blast-disease"),
        ],
        hyperedge_embeddings=vector_store,
        text_embedder=_FakeTextEmbedder(),
    )

    result = retriever.retrieve(
        query="rice disease control in field-A",
        top_k_hyperedges=1,
        expansion_depth=1,
        max_context_hyperedges=5,
    )

    assert not result.context_records["hyperedges"].empty
    assert not result.context_records["member_nodes"].empty
    assert "Hyperedges" in result.context_text
