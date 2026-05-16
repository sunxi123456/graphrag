# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

"""Workflow to build hyperedges from graph extraction output."""

import logging

from graphrag.config.embeddings import hyperedge_event_embedding
from graphrag.config.models.graph_rag_config import GraphRagConfig
from graphrag.data_model.data_reader import DataReader
from graphrag.data_model.schemas import HYPEREDGES_FINAL_COLUMNS
from graphrag.hypergraph.indexing import build_hyperedges
from graphrag.index.typing.context import PipelineRunContext
from graphrag.index.typing.workflow import WorkflowFunctionOutput

logger = logging.getLogger(__name__)


async def run_workflow(
    config: GraphRagConfig,
    context: PipelineRunContext,
) -> WorkflowFunctionOutput:
    """Assemble and persist hyperedges when hypergraph mode is enabled."""
    logger.info("Workflow started: create_hyperedges")

    if not config.hypergraph.enabled:
        logger.info("Hypergraph mode disabled; skipping hyperedge creation.")
        return WorkflowFunctionOutput(result={"hyperedges": 0})

    reader = DataReader(context.output_table_provider)
    entities = await reader.entities()
    relationships = await reader.relationships()
    text_units = await reader.text_units()
    documents = await reader.documents()

    hyperedges = build_hyperedges(
        entities=entities,
        relationships=relationships,
        text_units=text_units,
        documents=documents,
        grouping_strategy=config.hypergraph.grouping_strategy,
    )

    if len(hyperedges) == 0:
        logger.warning("No hyperedges were generated from current extraction output.")
        return WorkflowFunctionOutput(result={"hyperedges": 0})

    ordered_columns = [c for c in HYPEREDGES_FINAL_COLUMNS if c in hyperedges.columns]
    hyperedges = hyperedges.loc[:, ordered_columns]
    await context.output_table_provider.write_dataframe("hyperedges", hyperedges)

    if hyperedge_event_embedding not in config.embed_text.names:
        config.embed_text.names.append(hyperedge_event_embedding)

    logger.info("Workflow completed: create_hyperedges (%d rows)", len(hyperedges))
    return WorkflowFunctionOutput(result={"hyperedges": len(hyperedges)})
