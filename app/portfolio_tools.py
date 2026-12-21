"""Tools de consulta vetorial ao catálogo de Produtos e Kits do Portfólio Sebrae-SP no BigQuery."""

from __future__ import annotations

import json
from typing import Any

from google.cloud import bigquery

from .config import config

_VALID_TIPOS = {"PRODUTO", "KIT"}

_bq_client: bigquery.Client | None = None


def _get_portfolio_fqns() -> tuple[str, str]:
    """Retorna os nomes totalmente qualificados da tabela vetorial e do modelo de embedding."""
    project_id = config.portfolio_project_id
    if not project_id:
        raise ValueError(
            "PORTFOLIO_PROJECT_ID não configurado. Defina a variável de ambiente para consultar o portfólio."
        )
    catalogo_fqn = f"{project_id}.{config.portfolio_dataset}.{config.portfolio_table}"
    model_fqn = f"{project_id}.{config.portfolio_dataset}.{config.portfolio_model}"
    return catalogo_fqn, model_fqn


def _get_bq_client() -> bigquery.Client:
    """Retorna cliente BigQuery reutilizável na região do catálogo vetorial."""
    global _bq_client
    if _bq_client is None:
        _bq_client = bigquery.Client(
            project=config.portfolio_project_id,
            location=config.portfolio_location,
        )
    return _bq_client


def _to_iso(value: Any) -> str | None:
    if value is None:
        return None
    if hasattr(value, "isoformat"):
        return str(value.isoformat())
    return str(value)


def _parse_metadados(raw_meta: Any) -> dict[str, Any]:
    if raw_meta is None:
        return {}
    if isinstance(raw_meta, dict):
        return raw_meta
    if isinstance(raw_meta, str):
        cleaned = raw_meta.strip()
        if not cleaned:
            return {}
        try:
            parsed = json.loads(cleaned)
            return parsed if isinstance(parsed, dict) else {"valor": parsed}
        except json.JSONDecodeError:
            return {"raw": cleaned}
    return {"raw": str(raw_meta)}


def _normalize_tipo_item(tipo_item: str | None) -> tuple[str | None, str | None]:
    if tipo_item is None or not tipo_item.strip():
        return None, None
    norm = tipo_item.strip().upper()
    if norm not in _VALID_TIPOS:
        return None, (
            f"tipo_item inválido: '{tipo_item}'. Valores aceitos: 'PRODUTO' ou 'KIT'."
        )
    return norm, None


def buscar_portfolio_sebrae(
    consulta: str,
    tipo_item: str | None = None,
    instrumento: str | None = None,
    categoria: str | None = None,
    setor: str | None = None,
    segmento: str | None = None,
    limite: int = 8,
) -> dict[str, Any]:
    """Busca semântica de Produtos e Kits ativos no Portfólio Sebrae-SP.

    Use esta tool sempre que o colaborador descrever uma necessidade do cliente,
    tema de negócio, dor empresarial ou procurar soluções (cursos, consultorias,
    oficinas, palestras ou kits) no portfólio do Sebrae-SP.

    Args:
        consulta: Pergunta ou descrição da necessidade em linguagem natural
            (ex.: "consultoria para organizar fluxo de caixa de restaurante").
        tipo_item: Filtro opcional por tipo de item: "PRODUTO" ou "KIT".
        instrumento: Filtro opcional por instrumento de atendimento
            (ex.: "Consultoria", "Curso", "Oficina", "Palestra").
        categoria: Filtro opcional por categoria do produto/kit.
        setor: Filtro opcional por setor econômico atendido.
        segmento: Filtro opcional por segmento/porte de público.
        limite: Quantidade máxima de resultados retornados (entre 1 e 20; padrão 8).

    Returns:
        Dicionário com status da busca, filtros aplicados e lista de itens
        ordenados por similaridade semântica, incluindo `id_catalogo` para
        posterior detalhamento via `obter_detalhes_item()`.
    """
    if not consulta or not consulta.strip():
        return {
            "status": "erro",
            "mensagem": "O parâmetro 'consulta' não pode ser vazio.",
            "itens": [],
        }

    tipo_norm, tipo_err = _normalize_tipo_item(tipo_item)
    if tipo_err:
        return {"status": "erro", "mensagem": tipo_err, "itens": []}

    try:
        catalogo_fqn, model_fqn = _get_portfolio_fqns()
    except ValueError as exc:
        return {"status": "erro", "mensagem": str(exc), "itens": []}

    top_k = max(1, min(int(limite), 20))

    where_clauses = [
        "ds_status = 'Ativo'",
        "ARRAY_LENGTH(embedding) = 768",
    ]
    query_params: list[bigquery.ScalarQueryParameter] = [
        bigquery.ScalarQueryParameter("consulta", "STRING", consulta.strip()),
    ]

    if tipo_norm:
        where_clauses.append("tipo_item = @tipo_item")
        query_params.append(
            bigquery.ScalarQueryParameter("tipo_item", "STRING", tipo_norm)
        )

    for param_name, col_name, raw_val in (
        ("instrumento", "ds_instrumento", instrumento),
        ("categoria", "ds_categoria", categoria),
        ("setor", "ds_setor", setor),
        ("segmento", "ds_segmento", segmento),
    ):
        if raw_val and raw_val.strip():
            where_clauses.append(
                f"LOWER(COALESCE({col_name}, '')) LIKE CONCAT('%', LOWER(@{param_name}), '%')"
            )
            query_params.append(
                bigquery.ScalarQueryParameter(param_name, "STRING", raw_val.strip())
            )

    where_sql = "\n      AND ".join(where_clauses)
    sql = f"""
    WITH vetor_pergunta AS (
      SELECT ml_generate_embedding_result AS q_embedding
      FROM ML.GENERATE_EMBEDDING(
        MODEL `{model_fqn}`,
        (SELECT @consulta AS content),
        STRUCT(
          TRUE AS flatten_json_output,
          'RETRIEVAL_QUERY' AS task_type,
          768 AS output_dimensionality
        )
      )
    )
    SELECT
      base.id_catalogo,
      base.id_item,
      base.tipo_item,
      base.nm_item,
      base.ds_categoria,
      base.ds_instrumento,
      base.ds_setor,
      base.ds_segmento,
      base.dt_vigencia,
      ROUND(1 - distance, 4) AS similaridade,
      base.conteudo_texto
    FROM VECTOR_SEARCH(
      (
        SELECT *
        FROM `{catalogo_fqn}`
        WHERE {where_sql}
      ),
      'embedding',
      TABLE vetor_pergunta,
      query_column_to_search => 'q_embedding',
      top_k => {top_k},
      distance_type => 'COSINE'
    )
    ORDER BY distance ASC
    """.strip()

    try:
        client = _get_bq_client()
        job_config = bigquery.QueryJobConfig(query_parameters=query_params)
        rows = list(client.query(sql, job_config=job_config).result())
    except Exception as exc:
        return {
            "status": "erro",
            "mensagem": f"Falha ao consultar o catálogo vetorial: {exc}",
            "itens": [],
        }

    itens = [
        {
            "id_catalogo": row["id_catalogo"],
            "id_item": row["id_item"],
            "tipo_item": row["tipo_item"],
            "nm_item": row["nm_item"],
            "ds_categoria": row["ds_categoria"],
            "ds_instrumento": row["ds_instrumento"],
            "ds_setor": row["ds_setor"],
            "ds_segmento": row["ds_segmento"],
            "dt_vigencia": _to_iso(row["dt_vigencia"]),
            "similaridade": (
                float(row["similaridade"]) if row["similaridade"] is not None else None
            ),
            "conteudo_texto": row["conteudo_texto"],
        }
        for row in rows
    ]

    filtros_aplicados = {
        k: v
        for k, v in {
            "tipo_item": tipo_norm,
            "instrumento": (
                instrumento.strip() if instrumento and instrumento.strip() else None
            ),
            "categoria": categoria.strip() if categoria and categoria.strip() else None,
            "setor": setor.strip() if setor and setor.strip() else None,
            "segmento": segmento.strip() if segmento and segmento.strip() else None,
        }.items()
        if v is not None
    }

    if not itens:
        return {
            "status": "sem_resultados",
            "mensagem": (
                "Nenhum item ativo encontrado para a consulta com os filtros informados. "
                "Tente reformular a busca ou relaxar filtros como instrumento/categoria/setor."
            ),
            "consulta": consulta.strip(),
            "filtros_aplicados": filtros_aplicados,
            "total_encontrados": 0,
            "itens": [],
        }

    return {
        "status": "sucesso",
        "consulta": consulta.strip(),
        "filtros_aplicados": filtros_aplicados,
        "total_encontrados": len(itens),
        "itens": itens,
    }


def obter_detalhes_item(
    id_catalogo: str,
    tipo_item: str | None = None,
) -> dict[str, Any]:
    """Obtém detalhes completos e metadados operacionais de um Produto ou Kit.

    Use esta tool após `buscar_portfolio_sebrae()` quando precisar informar
    detalhes comerciais/operacionais (como `vl_custo`, `id_produto_foco`,
    `ds_competencia`, `ds_nivel_complexidade`, `id_contrato`, `in_disponivel_rae`,
    vigência ou descrição completa) ou quando o colaborador informar um ID exato.

    Args:
        id_catalogo: Chave global do item (ex.: "PRODUTO:1234" ou "KIT:567")
            ou o ID numérico original (`id_produto_rae` / `id_kit`).
        tipo_item: Opcional ("PRODUTO" ou "KIT"). Útil para desambiguar quando
            for informado apenas o ID numérico sem prefixo.

    Returns:
        Dicionário com os campos cadastrais, texto completo e `metadados`
        operacionais extraídos de `metadados_json`.
    """
    if not id_catalogo or not id_catalogo.strip():
        return {
            "status": "erro",
            "mensagem": "O parâmetro 'id_catalogo' não pode ser vazio.",
        }

    tipo_norm, tipo_err = _normalize_tipo_item(tipo_item)
    if tipo_err:
        return {"status": "erro", "mensagem": tipo_err}

    try:
        catalogo_fqn, _ = _get_portfolio_fqns()
    except ValueError as exc:
        return {"status": "erro", "mensagem": str(exc)}

    raw_id = id_catalogo.strip()

    if ":" in raw_id:
        prefix, _, rest = raw_id.partition(":")
        resolved_id = f"{prefix.strip().upper()}:{rest.strip()}"
        where_sql = "id_catalogo = @identificador"
        param_val = resolved_id
    elif tipo_norm:
        where_sql = "id_catalogo = @identificador"
        param_val = f"{tipo_norm}:{raw_id}"
    else:
        where_sql = "id_item = @identificador"
        param_val = raw_id

    sql = f"""
    SELECT
      id_catalogo,
      id_item,
      tipo_item,
      nm_item,
      ds_categoria,
      ds_instrumento,
      ds_setor,
      ds_segmento,
      ds_status,
      dt_vigencia,
      conteudo_texto,
      metadados_json,
      dt_extracao_origem,
      dt_atualizacao
    FROM `{catalogo_fqn}`
    WHERE {where_sql}
    ORDER BY ds_status ASC, tipo_item ASC
    LIMIT 5
    """.strip()

    try:
        client = _get_bq_client()
        job_config = bigquery.QueryJobConfig(
            query_parameters=[
                bigquery.ScalarQueryParameter("identificador", "STRING", param_val)
            ]
        )
        rows = list(client.query(sql, job_config=job_config).result())
    except Exception as exc:
        return {
            "status": "erro",
            "mensagem": f"Falha ao consultar detalhes do item '{raw_id}': {exc}",
        }

    if not rows:
        return {
            "status": "nao_encontrado",
            "mensagem": f"Nenhum item encontrado para '{raw_id}'.",
        }

    if len(rows) > 1:
        return {
            "status": "ambiguo",
            "mensagem": (
                f"Mais de um item encontrado para o ID '{raw_id}'. "
                "Informe 'id_catalogo' completo (ex.: PRODUTO:<id> ou KIT:<id>)."
            ),
            "candidatos": [
                {
                    "id_catalogo": r["id_catalogo"],
                    "tipo_item": r["tipo_item"],
                    "nm_item": r["nm_item"],
                    "ds_status": r["ds_status"],
                }
                for r in rows
            ],
        }

    row = rows[0]
    return {
        "status": "sucesso",
        "item": {
            "id_catalogo": row["id_catalogo"],
            "id_item": row["id_item"],
            "tipo_item": row["tipo_item"],
            "nm_item": row["nm_item"],
            "ds_status": row["ds_status"],
            "ds_categoria": row["ds_categoria"],
            "ds_instrumento": row["ds_instrumento"],
            "ds_setor": row["ds_setor"],
            "ds_segmento": row["ds_segmento"],
            "dt_vigencia": _to_iso(row["dt_vigencia"]),
            "conteudo_texto": row["conteudo_texto"],
            "metadados": _parse_metadados(row["metadados_json"]),
            "dt_extracao_origem": _to_iso(row["dt_extracao_origem"]),
            "dt_atualizacao": _to_iso(row["dt_atualizacao"]),
        },
    }
