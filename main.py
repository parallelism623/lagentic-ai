import asyncio
from dotenv import load_dotenv
import os
import platform
from pathlib import Path
from langgraph.checkpoint.base import Checkpoint, CheckpointMetadata

if platform.system() == "Windows":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())


async def init():
    print("\nInitializing Multi-Agent AI System...")
    print("Loading environment variables...")

    env_path = (
        Path(__file__).parent / "config" / f".env.{os.getenv('ENV', 'development')}"
    )
    load_dotenv(dotenv_path=env_path)
    print("Environment variables loaded successfully.")


asyncio.run(init())
from agents.work_flows.graph import build_graph
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver


async def main():
    async with AsyncPostgresSaver.from_conn_string(
        os.getenv("POSTGRES_URL")
    ) as checkpointer:
        await checkpointer.setup()
        app = build_graph().compile()
        print("\n" + "=" * 60)
        print("   Multi-Agent AI System — Powered by LangGraph + Groq")
        print("=" * 60 + "\n")
        user_query = input("Enter your query: ").strip()
        if not user_query:
            print("No query entered. Exiting.")
            exit()
        print(f"\n🚀 Starting workflow for: '{user_query}'\n")
        initial_state = {
            "user_query": user_query,
            "plan": "",
            "draft_response": "",
            "review_reason": "",
            "review_decision": "",
            "worker_calls": 0,
            "reviewer_calls": 0,
            "revision_count": 0,
        }
        config = {"configurable": {"thread_id": "main_thread"}}
        result = await app.ainvoke(
            initial_state,
            config=config,
        )
        checkpoint = Checkpoint(data=result)

        metadata = CheckpointMetadata(
            thread_id="main-thread",
            checkpoint_ns="graph-init",
            checkpoint_id="checkpoint-0",
        )

        new_versions = {}
        await checkpointer.put(
            config=config,
            checkpoint=checkpoint,
            metadata=metadata,
            new_versions=new_versions,
        )
        final_output = result.get("draft_response", "")
        print("\n" + "=" * 60)
        print("   FINAL RESPONSE")
        print("=" * 60)
        print(final_output)
        print("=" * 60)
        print(f"   Worker calls:   {result.get('worker_calls', 0)}")
        print(f"   Reviewer calls: {result.get('reviewer_calls', 0)}")
        print(f"   Revisions made: {result.get('revision_count', 0)}")
        print(f"   Tool calls executed: {result.get('tool_calls_executed', 0)}")
        print(f"   Final decision: {result.get('review_decision', 'N/A')}")
        print("\n📁 All outputs saved to 'logs/'")


if __name__ == "__main__":
    asyncio.run(main())
