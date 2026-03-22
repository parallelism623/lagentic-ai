from langgraph.checkpoint.postgres import PostgresSaver
import os


DB_URI = os.getenv("POSTGRES_URL")

with PostgresSaver.from_conn_string(DB_URI) as checkpointer:
    checkpointer.setup()
