import psycopg
from src.core.config import DB_NAME, DB_USER, DB_PASS, DB_HOST, embeddings_model


def _get_conn_str() -> str:
    return f"dbname={DB_NAME} user={DB_USER} password={DB_PASS} host={DB_HOST}"


def _append_filters(sql: str, params: list, *, max_price=None, gender=None, relationship=None) -> str:
    """
    Append budget, gender, and relationship WHERE-clause fragments.
    Shared by search_gifts and search_similar_by_id to avoid duplication.
    """
    if max_price and max_price > 0:
        sql += " AND price <= %s"
        params.append(max_price)

    if gender and gender != "unisex":
        sql += " AND audience IN (%s, 'unisex')"
        params.append(gender)

    if relationship and relationship != "any":
        sql += " AND relationship IN (%s, 'any')"
        params.append(relationship)

    return sql


def search_gifts(
    query: str,
    max_price: float = None,
    gender: str = None,
    relationship: str = None,
    limit: int = 5,
) -> list[dict]:
    """
    Semantic search: embed the query and find the closest gift vectors.
    """
    query_vec = embeddings_model.embed_query(query)

    try:
        with psycopg.connect(_get_conn_str()) as conn:
            with conn.cursor() as cur:
                sql = """
                    SELECT id, title, description, price, category, audience,
                           relationship, url, image_url,
                           1 - (embedding <=> %s::vector) AS similarity
                    FROM gifts
                    WHERE 1=1
                """
                params: list = [str(query_vec)]

                sql = _append_filters(sql, params, max_price=max_price, gender=gender, relationship=relationship)

                sql += " ORDER BY similarity DESC LIMIT %s;"
                params.append(limit)

                cur.execute(sql, params)
                results = cur.fetchall()

                return [
                    {
                        "id": r[0], "title": r[1], "description": r[2],
                        "price": float(r[3]), "category": r[4], "audience": r[5],
                        "relationship": r[6], "url": r[7], "image_url": r[8],
                        "similarity": float(r[9]),
                    }
                    for r in results
                ]

    except Exception as e:
        print(f"Search error: {e}")
        return []


def search_similar_by_id(
    product_id: int,
    exclude_ids: list[int] = None,
    max_price: float = None,
    gender: str = None,
    relationship: str = None,
    limit: int = 3,
) -> list[dict]:
    """
    Find products most semantically similar to a given product using
    its stored vector embedding (nearest-neighbor search).
    The reference product and any IDs in *exclude_ids* are excluded
    from the results.
    """
    try:
        with psycopg.connect(_get_conn_str()) as conn:
            with conn.cursor() as cur:
                # Build full exclusion set (always exclude reference product)
                all_excluded = list(set([product_id] + (exclude_ids or [])))

                sql = """
                    SELECT id, title, description, price, category, audience,
                           relationship, url, image_url,
                           1 - (embedding <=> (
                               SELECT embedding FROM gifts WHERE id = %s
                           )) AS similarity
                    FROM gifts
                    WHERE 1=1
                """
                params: list = [product_id]

                # Exclude reference + previously shown products
                placeholders = ",".join(["%s"] * len(all_excluded))
                sql += f" AND id NOT IN ({placeholders})"
                params.extend(all_excluded)

                sql = _append_filters(sql, params, max_price=max_price, gender=gender, relationship=relationship)

                sql += " ORDER BY similarity DESC LIMIT %s;"
                params.append(limit)

                cur.execute(sql, params)
                results = cur.fetchall()

                return [
                    {
                        "id": r[0], "title": r[1], "description": r[2],
                        "price": float(r[3]), "category": r[4], "audience": r[5],
                        "relationship": r[6], "url": r[7], "image_url": r[8],
                        "similarity": float(r[9]),
                    }
                    for r in results
                ]

    except Exception as e:
        print(f"Similar search error: {e}")
        return []