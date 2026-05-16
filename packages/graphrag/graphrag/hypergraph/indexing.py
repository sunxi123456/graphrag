# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

"""Build hyperedges from graph extraction outputs."""

from collections import defaultdict
from hashlib import sha1
import json
from typing import Literal

import pandas as pd

from graphrag.hypergraph.hyperedge import HyperEdge

GroupingStrategy = Literal["chunk", "document"]


def build_hyperedges(
    entities: pd.DataFrame,
    relationships: pd.DataFrame,
    text_units: pd.DataFrame,
    documents: pd.DataFrame,
    grouping_strategy: GroupingStrategy = "chunk",
) -> pd.DataFrame:
    """Assemble candidate hyperedges from extracted entities/relationships."""
    entity_title_to_id = {
        str(row["title"]): str(row["id"]) for _, row in entities.iterrows()
    }
    relationship_by_id = {str(row["id"]): row for _, row in relationships.iterrows()}
    document_by_id = {str(row["id"]): row for _, row in documents.iterrows()}

    text_unit_groups = _group_text_units(text_units, grouping_strategy)
    hyperedges: list[dict] = []
    human_readable_id = 0

    for group_key, rows in text_unit_groups.items():
        chunk_ids = sorted({str(row["id"]) for row in rows})
        document_ids = {
            str(row.get("document_id")) for row in rows if row.get("document_id")
        }
        document_id = sorted(document_ids)[0] if document_ids else None
        document_row = document_by_id.get(document_id or "")

        member_node_ids: set[str] = set()
        relationship_ids: set[str] = set()
        relationship_weights: list[float] = []

        for row in rows:
            for entity_id in row.get("entity_ids") or []:
                member_node_ids.add(str(entity_id))
            for relationship_id in row.get("relationship_ids") or []:
                relationship_id = str(relationship_id)
                relationship_ids.add(relationship_id)
                relationship_row = relationship_by_id.get(relationship_id)
                if relationship_row is None:
                    continue
                source_id = entity_title_to_id.get(str(relationship_row.get("source")))
                target_id = entity_title_to_id.get(str(relationship_row.get("target")))
                if source_id:
                    member_node_ids.add(source_id)
                if target_id:
                    member_node_ids.add(target_id)
                weight = relationship_row.get("weight")
                if weight is not None:
                    relationship_weights.append(float(weight))

        if len(member_node_ids) < 2:
            continue

        if relationship_weights:
            confidence = sum(relationship_weights) / len(relationship_weights)
        else:
            confidence = 0.5
        location = _extract_location(document_row)
        timestamp = (
            str(document_row.get("creation_date"))
            if document_row is not None and document_row.get("creation_date")
            else None
        )

        provenance = {
            "document_id": document_id,
            "chunk_ids": chunk_ids,
        }
        attributes = {
            "grouping_key": group_key,
            "grouping_strategy": grouping_strategy,
            "relationship_count": len(relationship_ids),
            "relationship_ids": sorted(relationship_ids),
        }
        edge_id = _stable_hyperedge_id(
            grouping_key=group_key,
            member_node_ids=sorted(member_node_ids),
            chunk_ids=chunk_ids,
            document_id=document_id,
        )
        hyperedge = HyperEdge(
            id=edge_id,
            member_node_ids=sorted(member_node_ids),
            attributes=attributes,
            provenance=provenance,
            timestamp=timestamp,
            location=location,
            confidence=round(confidence, 4),
        )
        hyperedges.append({
            "id": hyperedge.id,
            "human_readable_id": human_readable_id,
            "member_node_ids": hyperedge.member_node_ids,
            "attributes": hyperedge.attributes,
            "provenance": hyperedge.provenance,
            "timestamp": hyperedge.timestamp,
            "location": hyperedge.location,
            "confidence": hyperedge.confidence,
            "embedding_text": hyperedge.to_embedding_text(),
        })
        human_readable_id += 1

    return pd.DataFrame(hyperedges)


def _group_text_units(
    text_units: pd.DataFrame,
    grouping_strategy: GroupingStrategy,
) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for _, row in text_units.iterrows():
        row_dict = row.to_dict()
        if grouping_strategy == "document":
            key = str(row_dict.get("document_id") or "__missing_document__")
        else:
            key = str(row_dict["id"])
        grouped[key].append(row_dict)
    return grouped


def _stable_hyperedge_id(
    grouping_key: str,
    member_node_ids: list[str],
    chunk_ids: list[str],
    document_id: str | None,
) -> str:
    payload = json.dumps(
        {
            "grouping_key": grouping_key,
            "document_id": document_id,
            "member_node_ids": member_node_ids,
            "chunk_ids": chunk_ids,
        },
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )
    return sha1(payload.encode("utf-8"), usedforsecurity=False).hexdigest()


def _extract_location(document_row: pd.Series | None) -> str | None:
    if document_row is None:
        return None
    raw_data = document_row.get("raw_data")
    if isinstance(raw_data, dict):
        location = raw_data.get("location")
        return str(location) if location else None
    return None
