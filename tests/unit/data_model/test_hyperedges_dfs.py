# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

import pandas as pd
from graphrag.data_model.dfs import hyperedges_typed


def test_hyperedges_typed_parses_list_and_dict_columns():
    df = pd.DataFrame([
        {
            "id": "h1",
            "human_readable_id": "1",
            "member_node_ids": "['n1','n2']",
            "attributes": '{"dose":"10ml","source":"spray"}',
            "provenance": "{'document_id': 'd1', 'chunk_ids': ['c1']}",
            "confidence": "0.85",
        }
    ])

    typed = hyperedges_typed(df)
    row = typed.iloc[0]

    assert row["human_readable_id"] == 1
    assert row["member_node_ids"] == ["n1", "n2"]
    assert row["attributes"] == {"dose": "10ml", "source": "spray"}
    assert row["provenance"] == {"document_id": "d1", "chunk_ids": ["c1"]}
    assert row["confidence"] == 0.85


def test_hyperedges_typed_handles_invalid_dict_strings():
    df = pd.DataFrame([
        {
            "id": "h1",
            "human_readable_id": "1",
            "member_node_ids": "['n1']",
            "attributes": "not-a-dict",
            "provenance": "",
            "confidence": 0.5,
        }
    ])

    typed = hyperedges_typed(df)
    row = typed.iloc[0]

    assert row["attributes"] == {}
    assert row["provenance"] == {}
