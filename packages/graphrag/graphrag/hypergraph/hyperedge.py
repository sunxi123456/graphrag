# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

"""Hyperedge model for hypergraph retrieval."""

import json
from dataclasses import dataclass
from typing import Any


def _normalize_for_stable_json(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: _normalize_for_stable_json(value[key]) for key in sorted(value.keys())
        }
    if isinstance(value, list):
        return [_normalize_for_stable_json(item) for item in value]
    return value


@dataclass
class HyperEdge:
    """An event-like hyperedge connecting multiple member nodes."""

    id: str
    member_node_ids: list[str]
    attributes: dict[str, Any]
    provenance: dict[str, Any]
    timestamp: str | None = None
    location: str | None = None
    confidence: float | None = None

    def to_embedding_text(self) -> str:
        """Return a stable, deterministic string representation for embedding."""
        payload = {
            "attributes": _normalize_for_stable_json(self.attributes),
            "confidence": self.confidence,
            "id": self.id,
            "location": self.location,
            "member_node_ids": sorted(self.member_node_ids),
            "provenance": _normalize_for_stable_json(self.provenance),
            "timestamp": self.timestamp,
        }
        return json.dumps(
            payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True
        )

    @classmethod
    def from_dict(cls, row: dict[str, Any]) -> "HyperEdge":
        """Create a hyperedge from a dictionary row."""
        return cls(
            id=str(row["id"]),
            member_node_ids=list(row.get("member_node_ids") or []),
            attributes=dict(row.get("attributes") or {}),
            provenance=dict(row.get("provenance") or {}),
            timestamp=row.get("timestamp"),
            location=row.get("location"),
            confidence=float(row["confidence"])
            if row.get("confidence") is not None
            else None,
        )
