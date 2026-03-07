import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import pandas as pd
import psycopg
from concurrent.futures import ThreadPoolExecutor, as_completed
from src.core.config import DB_NAME, DB_USER, DB_PASS, DB_HOST, embeddings_model
from src.services.embedding_util import build_embedding_text
import time


def _embed_row(args: tuple) -> tuple:
    """
    Worker function — runs in a separate thread.
    Returns (index, row_data, vector).
    Does NOT touch the DB — pure embedding only.
    """
    index, row = args
    text_to_embed = build_embedding_text(row)
    vector = embeddings_model.embed_query(text_to_embed)
    return (
        index,
        {
            "title": row["title"],
            "description": row["description"],
            "price": row["price"],
            "category": row["category"],
            "audience": row["audience"],
            "relationship": row["relationship"],
            "url": row.get("url", ""),
            "image_url": row.get("image_url", ""),
        },
        vector,
    )


def ingest_data(max_workers: int = 20, mode: str = "replace"):
    """
    Ingest gifts from CSV into the database.

    Args:
        max_workers: Number of parallel embedding threads.
        mode: 'replace' (DROP + recreate) or 'upsert' (insert new, skip existing).
    """
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    # Prefer production data; fall back to the demo catalog shipped with the repo
    csv_path = os.path.join(base_dir, "data", "gifts_demo.csv")
    if not os.path.exists(csv_path):
        csv_path = os.path.join(base_dir, "data", "gifts_demo.csv")

    if not os.path.exists(csv_path):
        print(f"❌ Error: No CSV found in data/ (looked for production_data.csv and gifts_demo.csv)")
        return

    print("📊 Reading CSV file...")
    try:
        df = pd.read_csv(csv_path)
        print(f"✅ Found {len(df)} gifts in CSV.")
    except Exception as e:
        print(f"❌ Error reading CSV: {e}")
        return

    # =========================================================
    # PHASE 1: Setup DB (fast — no threading needed)
    # =========================================================
    try:
        conn_str = f"dbname={DB_NAME} user={DB_USER} password={DB_PASS} host={DB_HOST}"
        with psycopg.connect(conn_str, autocommit=True) as conn:
            with conn.cursor() as cur:
                cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")

                if mode == "replace":
                    print("🛠️  Recreating table 'gifts'...")
                    cur.execute("DROP TABLE IF EXISTS gifts;")
                    cur.execute("""
                        CREATE TABLE gifts (
                            id SERIAL PRIMARY KEY,
                            title TEXT,
                            description TEXT,
                            price NUMERIC,
                            category TEXT,
                            audience TEXT,
                            relationship TEXT,
                            url TEXT,
                            image_url TEXT,
                            embedding vector(1536)
                        );
                    """)
                    print("✅ Table created.")
                elif mode == "upsert":
                    print("📎 Upsert mode — keeping existing data...")
                    cur.execute("""
                        CREATE TABLE IF NOT EXISTS gifts (
                            id SERIAL PRIMARY KEY,
                            title TEXT,
                            description TEXT,
                            price NUMERIC,
                            category TEXT,
                            audience TEXT,
                            relationship TEXT,
                            url TEXT,
                            image_url TEXT,
                            embedding vector(1536)
                        );
                    """)
                    # Filter out products that already exist in DB
                    cur.execute("SELECT title FROM gifts;")
                    existing_titles = {row[0] for row in cur.fetchall()}
                    before = len(df)
                    df = df[~df["title"].isin(existing_titles)]
                    skipped = before - len(df)
                    print(f"   ⏭️  Skipped {skipped} existing products, {len(df)} new to add.")
                    if df.empty:
                        print("✅ Nothing new to ingest.")
                        return
    except Exception as e:
        print(f"❌ DB setup error: {e}")
        return

    # =========================================================
    # PHASE 2: Compute ALL embeddings in parallel threads
    # This is the slow part — runs independently of DB writes.
    # =========================================================
    print(f"\n🚀 Computing embeddings with {max_workers} parallel threads...")
    t_start = time.time()

    rows_with_embeddings: list[tuple] = [None] * len(df)
    tasks = [(i, row) for i, row in df.iterrows()]

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(_embed_row, task): task[0] for task in tasks}

        completed = 0
        for future in as_completed(futures):
            try:
                index, row_data, vector = future.result()
                rows_with_embeddings[index] = (row_data, vector)
                completed += 1
                # Progress every 50 items
                if completed % 50 == 0 or completed == len(df):
                    elapsed = time.time() - t_start
                    print(f"   ⚡ {completed}/{len(df)} embeddings done ({elapsed:.1f}s)")
            except Exception as e:
                print(f"   ❌ Embedding error for row {futures[future]}: {e}")

    embed_time = time.time() - t_start
    print(f"\n✅ All embeddings computed in {embed_time:.2f}s")

    # =========================================================
    # PHASE 3: Batch INSERT into DB (fast — single transaction)
    # Completely separate from Phase 2.
    # =========================================================
    print("\n💾 Inserting all records into DB in one batch...")
    t_insert = time.time()

    try:
        with psycopg.connect(conn_str, autocommit=False) as conn:
            with conn.cursor() as cur:
                insert_sql = """
                    INSERT INTO gifts
                        (title, description, price, category, audience,
                         relationship, url, image_url, embedding)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                """
                batch = [
                    (
                        r["title"], r["description"], r["price"], r["category"],
                        r["audience"], r["relationship"], r["url"], r["image_url"],
                        vec,
                    )
                    for r, vec in rows_with_embeddings
                    if r is not None
                ]
                cur.executemany(insert_sql, batch)
            conn.commit()

        insert_time = time.time() - t_insert
        print(f"✅ {len(batch)} records inserted in {insert_time:.2f}s")
        print(f"\n🎉 Total time: {time.time() - t_start:.2f}s")

    except Exception as e:
        print(f"❌ Insertion error: {e}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Ingest gifts CSV into PostgreSQL + pgvector")
    parser.add_argument("--mode", choices=["replace", "upsert"], default="replace",
                        help="'replace' drops & recreates table; 'upsert' adds only new products")
    parser.add_argument("--workers", type=int, default=20,
                        help="Number of parallel embedding threads")
    args = parser.parse_args()
    ingest_data(max_workers=args.workers, mode=args.mode)