import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import psycopg
from src.core.config import DB_NAME, DB_USER, DB_PASS, DB_HOST


def setup_database():
    print("🔄 Connecting to database to enable AI features...")
    try:
        conn_str = f"dbname={DB_NAME} user={DB_USER} password={DB_PASS} host={DB_HOST}"
        with psycopg.connect(conn_str, autocommit=True) as conn:
            with conn.cursor() as cur:
                print("🛠️  Attempting to enable 'vector' extension...")
                cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
                print("✅ Extension 'vector' enabled successfully!")

                cur.execute("SELECT * FROM pg_extension WHERE extname = 'vector';")
                if cur.fetchone():
                    print("🚀 SYSTEM READY: Database + AI Vector support are fully operational.")
                else:
                    print("❌ Error: Verification failed.")

    except Exception as e:
        print(f"❌ Error: {e}")
        print("Tip: If it says 'could not open extension control file', your Docker image might be wrong.")


if __name__ == "__main__":
    setup_database()