import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.core.config import DB_NAME, DB_USER, DB_PASS, DB_HOST, embeddings_model

# Remove local duplicates - use config instead
import psycopg


def advanced_search(query_text, max_price=None, audience=None, relationship=None):
    print(f"\n🔎 Searching for: '{query_text}'")

    filters = []
    if max_price: filters.append(f"💰 Budget: ${max_price}")
    if audience: filters.append(f"👤 Audience: {audience}")
    if relationship: filters.append(f"❤️ Relationship: {relationship}")
    print(f"   Active Filters: {', '.join(filters) if filters else 'None'}")

    query_vector = embeddings_model.embed_query(query_text)

    try:
        with psycopg.connect(f"dbname={DB_NAME} user={DB_USER} password={DB_PASS} host={DB_HOST}") as conn:
            with conn.cursor() as cur:
                sql_query = """
                    SELECT title, price, audience, relationship, 1 - (embedding <=> %s::vector) as similarity
                    FROM gifts
                    WHERE 1=1
                """
                params = [query_vector]

                if max_price:
                    sql_query += " AND price <= %s"
                    params.append(max_price)

                if audience:
                    sql_query += " AND audience IN (%s, 'unisex')"
                    params.append(audience)

                if relationship:
                    sql_query += " AND relationship IN (%s, 'any')"
                    params.append(relationship)

                sql_query += " ORDER BY similarity DESC LIMIT 3;"

                cur.execute(sql_query, params)
                results = cur.fetchall()

                if results:
                    for r in results:
                        print(f"   🏆 {r[0]} (${r[1]}) [{r[2]}, {r[3]}] | Score: {r[4]:.4f}")
                else:
                    print("   ❌ No results found matching all criteria.")

    except Exception as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    print("--- TEST 1: The 'Dad' Test ---")
    advanced_search("Gift for a father who loves coffee", max_price=50, audience="man", relationship="parent")

    print("\n--- TEST 2: The 'Wife' Test ---")
    advanced_search("Romantic gift for my partner", max_price=200, audience="woman", relationship="couple")

    print("\n--- TEST 3: The 'Budget Gamer' Test ---")
    advanced_search("Fun game", max_price=30, audience="unisex", relationship="any")