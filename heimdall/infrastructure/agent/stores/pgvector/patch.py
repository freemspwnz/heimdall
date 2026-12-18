from collections.abc import Sequence
from typing import Any, cast

from langchain_postgres.v2.async_vectorstore import AsyncPGVectorStore
from sqlalchemy import RowMapping, text


async def fix_query_collection(
    self: AsyncPGVectorStore,
    embedding: list[float],
    *,
    k: int | None = None,
    filter: dict[str, Any] | None = None,
    **kwargs: Any,
) -> Sequence[RowMapping]:
    """
    Perform similarity search (or hybrid search) query on database.
    Queries might be slow if the hybrid search column does not exist.
    For best hybrid search performance, consider creating a TSV column
    and adding GIN index.
    """
    hybrid_search_config = kwargs.get("hybrid_search_config", self.hybrid_search_config)

    final_k = k if k is not None else self.k

    dense_limit = final_k
    if hybrid_search_config:
        dense_limit = hybrid_search_config.primary_top_k

    operator = self.distance_strategy.operator
    search_function = self.distance_strategy.search_function

    columns = [
        self.id_column,
        self.content_column,
        self.embedding_column,
        *self.metadata_columns,
    ]
    if self.metadata_json_column:
        columns.append(self.metadata_json_column)

    column_names = ", ".join(f'"{col}"' for col in columns)

    safe_filter = None
    filter_dict = None
    if filter and isinstance(filter, dict):
        safe_filter, filter_dict = self._create_filter_clause(filter)

    inline_template_func = getattr(
        self.embedding_service, "embed_query_inline_template", None
    )
    param_dict: dict[str, Any] = {"dense_limit": dense_limit}
    if not embedding and callable(inline_template_func) and "query" in kwargs:
        embedding_data_string = inline_template_func(":query_text")
        param_dict["query_text"] = kwargs["query"]
    else:
        query_embedding = f"{[float(dimension) for dimension in embedding]}"
        embedding_data_string = ":query_embedding"
        param_dict["query_embedding"] = query_embedding
    where_filters = f"WHERE {safe_filter}" if safe_filter else ""
    dense_query_stmt = (
        f"SELECT {column_names}, "
        f'{search_function}("{self.embedding_column}", '
        f"{embedding_data_string}) as distance "
        f'FROM "{self.schema_name}"."{self.table_name}" '
        f"{where_filters} "
        f'ORDER BY "{self.embedding_column}" {operator} '
        f"{embedding_data_string} LIMIT :dense_limit;"
    )
    if filter_dict:
        param_dict.update(filter_dict)
    if self.index_query_options:
        async with self.engine.connect() as conn:
            async with conn.begin():
                for query_option in self.index_query_options.to_parameter():
                    await conn.execute(text(f"SET LOCAL {query_option}"))
                result = await conn.execute(text(dense_query_stmt), param_dict)
                dense_results = result.mappings().fetchall()
    else:
        async with self.engine.connect() as conn:
            result = await conn.execute(text(dense_query_stmt), param_dict)
            result_map = result.mappings()
            dense_results = result_map.fetchall()

    fts_query = (
        hybrid_search_config.fts_query
        if hybrid_search_config and hybrid_search_config.fts_query
        else kwargs.get("fts_query", "")
    )
    if hybrid_search_config and fts_query:
        fusion_params = {
            **hybrid_search_config.fusion_function_parameters,
            "fetch_top_k": final_k,
        }
        # do the sparse query
        lang = (
            f"'{hybrid_search_config.tsv_lang}',"
            if hybrid_search_config.tsv_lang
            else ""
        )
        query_tsv = f"websearch_to_tsquery({lang} :fts_query)"
        param_dict["fts_query"] = fts_query
        param_dict["secondary_top_k"] = hybrid_search_config.secondary_top_k
        if hybrid_search_config.tsv_column:
            content_tsv = f'"{hybrid_search_config.tsv_column}"'
        else:
            content_tsv = f'to_tsvector({lang} "{self.content_column}")'
        and_filters = f"AND ({safe_filter})" if safe_filter else ""
        sparse_query_stmt = (
            f"SELECT {column_names}, "
            f"ts_rank_cd({content_tsv}, {query_tsv}) as distance "
            f'FROM "{self.schema_name}"."{self.table_name}" '
            f"WHERE {content_tsv} @@ {query_tsv} {and_filters} "
            "ORDER BY distance desc "
            "LIMIT :secondary_top_k;"
        )
        async with self.engine.connect() as conn:
            result = await conn.execute(text(sparse_query_stmt), param_dict)
            result_map = result.mappings()
            sparse_results = result_map.fetchall()

        combined_results = hybrid_search_config.fusion_function(
            dense_results,
            sparse_results,
            **fusion_params,
            distance_strategy=self.distance_strategy,
        )
        return cast(Sequence[RowMapping], combined_results)
    return dense_results
