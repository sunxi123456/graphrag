# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

from graphrag.hypergraph.hyperedge import HyperEdge


def test_hyperedge_embedding_text_is_stable():
    edge_a = HyperEdge(
        id="edge-1",
        member_node_ids=["n2", "n1"],
        attributes={"b": {"z": 1, "a": 2}, "a": "x"},
        provenance={"chunk_ids": ["c2", "c1"], "document_id": "d1"},
        timestamp="2024-01-01T00:00:00Z",
        location="field-A",
        confidence=0.9,
    )
    edge_b = HyperEdge(
        id="edge-1",
        member_node_ids=["n1", "n2"],
        attributes={"a": "x", "b": {"a": 2, "z": 1}},
        provenance={"document_id": "d1", "chunk_ids": ["c2", "c1"]},
        timestamp="2024-01-01T00:00:00Z",
        location="field-A",
        confidence=0.9,
    )

    assert edge_a.to_embedding_text() == edge_b.to_embedding_text()
