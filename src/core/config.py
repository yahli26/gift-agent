import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

load_dotenv()

# --- Database Configuration ---
DB_HOST = "localhost"
DB_NAME = os.getenv("POSTGRES_DB", "gifts_db")
DB_USER = os.getenv("POSTGRES_USER", "admin")
DB_PASS = os.getenv("POSTGRES_PASSWORD", "password123")

# --- LLM & Embeddings ---
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.3)
embeddings_model = OpenAIEmbeddings(model="text-embedding-3-small")