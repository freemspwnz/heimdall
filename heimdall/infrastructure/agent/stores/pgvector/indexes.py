from typing import Literal

from langchain_postgres.v2.indexes import (
    BaseIndex,
    HNSWIndex,
    HNSWQueryOptions,
    IVFFlatIndex,
    IVFFlatQueryOptions,
    QueryOptions,
)


def build_index(idx_type: Literal["hnsw", "ivfflat"]) -> tuple[BaseIndex, QueryOptions]:
    match idx_type:
        case "hnsw":
            return HNSWIndex(
                name="heimdall_hnsw",
                m=16,
                ef_construction=64,
            ), HNSWQueryOptions(
                ef_search=64,
            )
        case "ivfflat":
            return IVFFlatIndex(
                name="heimdall_ivfflat",
                lists=100,
            ), IVFFlatQueryOptions(
                probes=1,
            )
        case _:
            raise ValueError(f"Invalid index type: {idx_type}")
