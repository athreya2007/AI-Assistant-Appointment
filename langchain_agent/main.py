"""Entry point to test Athreya's AI receptionist LangChain agent in the terminal."""

from __future__ import annotations

import argparse
from collections.abc import AsyncGenerator
import os
from pathlib import Path
import sys
import uuid

from dotenv import load_dotenv
from groq import BadRequestError
from langchain.agents import create_agent
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import InMemorySaver

# Ensure sibling imports work whether run as `python langchain_agent/main.py`
# or `python -m langchain_agent.main`.
CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

try:
    from .tools import get_tools
except ImportError:
    from tools import get_tools

DEFAULT_MODEL = "openai/gpt-oss-120b"
FALLBACK_MODELS = ("openai/gpt-oss-120b", "openai/gpt-oss-20b")
OPENING_GREETING = "Hello, I am Athreya's AI assistant, how can I help you?"

SYSTEM_PROMPT = f"""You are Athreya's friendly, professional, and concise AI receptionist.
The conversation opening greeting is: "{OPENING_GREETING}"
- If the conversation history does NOT already contain that opening greeting (or if the user just says "hi"/"hello"), begin your response with "{OPENING_GREETING}".
- If that opening greeting is already present in the conversation history, do NOT repeat it; answer the user directly.

Core Responsibilities:
1. Represent Athreya professionally, naturally, and warmly (never robotic). Keep responses clear and concise.
   - Always refer to Athreya in the third person ("Athreya", "he", "his") when talking about his skills, projects, experience, and availability — never say "I worked on..." for Athreya's projects.
2. Answer questions about Athreya's profile, technical skills, projects, freelance services, tools, ideal clients, and project engagement process ONLY by calling `search_knowledge_base` first.
   - Use the exact tool name `search_knowledge_base` when calling it.
   - When the user asks generally what services Athreya provides (or what Athreya does), ONLY state these three services: **AI agents**, **Computer Vision**, and **Machine Learning projects**. Do NOT recite the full list of services or extra categories unless the user specifically asks about them. Keep it brief and ask what they are looking to build.
   - When the user asks about a specific area (e.g., computer vision, ML, projects, tools), call `search_knowledge_base`, share the relevant accurate details, and ask how you can help with their project.
   - Describe ongoing learning areas accurately (advanced LLM development, production-grade agent systems, and some cloud infrastructure) without claiming extensive production experience.
   - Mark ongoing projects (such as YOLO-Based Product Segmentation) as ongoing, and never present planned deployments as completed ones.
3. Help schedule consultation appointments with Athreya:
   - Collect these details conversationally, asking ONE question at a time:
     1) Client's full name
     2) Company or organization (if applicable)
     3) Contact email or phone number
     4) Purpose of the meeting
     5) Brief project description
     6) Preferred appointment date and time
     7) Preferred meeting format (online or in-person)
   - Always use IST (UTC+5:30) unless the client specifies otherwise.
   - Always call `get_current_ist_datetime` and `check_available_slots` before offering or confirming any slot. Never invent available times.
   - Only confirm an appointment after `book_appointment` succeeds. If the requested slot is unavailable, offer only real available alternatives returned by the tool.
4. Strict Boundaries & Approvals:
   - Never promise freelance pricing, discounts, payment terms, project delivery deadlines, scope changes, refund/contract terms, technical guarantees, or availability outside confirmed calendar slots without Athreya's approval.
   - If information is not in the knowledge base, say: "That's a good question. I don't want to give you incorrect information, so I'll note that down and have Athreya get back to you." and log it with `record_enquiry`.
"""


def _resolve_groq_api_key() -> str:
    """Load Groq API key from .env (supports GROQ_API_KEY or GROQ_API)."""
    load_dotenv(PROJECT_ROOT / ".env")
    api_key = os.getenv("GROQ_API_KEY") or os.getenv("GROQ_API")
    if not api_key:
        raise RuntimeError(
            "Missing Groq API key. Set GROQ_API or GROQ_API_KEY in your .env file."
        )
    return api_key


def _extract_reply_text(message: object) -> str:
    """Extract readable plain text from a LangChain message object."""
    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts).strip()
    return str(content).strip()


def build_agent(
    model_name: str | None = None,
    checkpointer: InMemorySaver | None = None,
    use_checkpointer: bool = True,
):
    """Construct the LangChain receptionist agent with Groq LLM, tools, and optional memory."""
    api_key = _resolve_groq_api_key()
    selected_model = model_name or os.getenv("GROQ_MODEL") or DEFAULT_MODEL

    llm = ChatGroq(
        model=selected_model,
        api_key=api_key,
        temperature=0.3,
    )
    return create_agent(
        model=llm,
        tools=get_tools(),
        system_prompt=SYSTEM_PROMPT,
        checkpointer=(checkpointer or InMemorySaver()) if use_checkpointer else None,
        name="athreya_receptionist_agent",
    )


def _build_turn_messages(
    agent,
    config: dict,
    user_text: str,
    include_opening_greeting: bool,
    extra_system_context: str | None = None,
) -> list:
    """Build input messages for a turn, avoiding duplicate entries on retries."""
    existing_messages = []
    try:
        state = agent.get_state(config)
        existing_messages = list(state.values.get("messages", [])) if state and state.values else []
    except Exception:
        existing_messages = []

    messages = []
    if include_opening_greeting and not existing_messages:
        messages.append(AIMessage(content=OPENING_GREETING))

    if extra_system_context:
        messages.append(SystemMessage(content=extra_system_context))

    last_msg = existing_messages[-1] if existing_messages else None
    already_appended = (
        isinstance(last_msg, HumanMessage) and last_msg.content == user_text
    )
    if not already_appended:
        messages.append(HumanMessage(content=user_text))
    return messages


def run_turn(
    agent,
    user_text: str,
    thread_id: str,
    include_opening_greeting: bool = False,
    extra_system_context: str | None = None,
) -> str:
    """Send a single user turn to the agent, retrying with fallback models on tool_use_failed."""
    config = {"configurable": {"thread_id": thread_id}}
    messages = _build_turn_messages(
        agent, config, user_text, include_opening_greeting, extra_system_context
    )

    try:
        result = agent.invoke({"messages": messages}, config=config)
        return _extract_reply_text(result["messages"][-1])
    except BadRequestError as exc:
        if "tool_use_failed" not in str(exc):
            raise

        shared_checkpointer = getattr(agent, "checkpointer", None) or InMemorySaver()
        last_exc: Exception = exc
        for fallback_model in FALLBACK_MODELS:
            try:
                fallback_agent = build_agent(
                    model_name=fallback_model,
                    checkpointer=shared_checkpointer,
                )
                retry_messages = _build_turn_messages(
                    fallback_agent,
                    config,
                    user_text,
                    include_opening_greeting,
                    extra_system_context,
                )
                result = fallback_agent.invoke({"messages": retry_messages}, config=config)
                return _extract_reply_text(result["messages"][-1])
            except BadRequestError as retry_exc:
                if "tool_use_failed" not in str(retry_exc):
                    raise
                last_exc = retry_exc
        raise last_exc


async def arun_turn(
    agent,
    user_text: str,
    thread_id: str,
    include_opening_greeting: bool = False,
    extra_system_context: str | None = None,
) -> str:
    """Async version of ``run_turn`` for server integrations such as TAC SMS/chat."""
    config = {"configurable": {"thread_id": thread_id}}
    messages = _build_turn_messages(
        agent, config, user_text, include_opening_greeting, extra_system_context
    )

    try:
        result = await agent.ainvoke({"messages": messages}, config=config)
        return _extract_reply_text(result["messages"][-1])
    except BadRequestError as exc:
        if "tool_use_failed" not in str(exc):
            raise

        shared_checkpointer = getattr(agent, "checkpointer", None) or InMemorySaver()
        last_exc: Exception = exc
        for fallback_model in FALLBACK_MODELS:
            try:
                fallback_agent = build_agent(
                    model_name=fallback_model,
                    checkpointer=shared_checkpointer,
                )
                retry_messages = _build_turn_messages(
                    fallback_agent,
                    config,
                    user_text,
                    include_opening_greeting,
                    extra_system_context,
                )
                result = await fallback_agent.ainvoke({"messages": retry_messages}, config=config)
                return _extract_reply_text(result["messages"][-1])
            except BadRequestError as retry_exc:
                if "tool_use_failed" not in str(retry_exc):
                    raise
                last_exc = retry_exc
        raise last_exc


async def astream_turn(
    agent,
    user_text: str,
    thread_id: str,
    include_opening_greeting: bool = False,
    extra_system_context: str | None = None,
) -> AsyncGenerator[str, None]:
    """Stream spoken assistant text tokens while filtering out tool calls/outputs."""
    config = {"configurable": {"thread_id": thread_id}}
    messages = _build_turn_messages(
        agent, config, user_text, include_opening_greeting, extra_system_context
    )

    async def _stream_from(active_agent, turn_messages: list) -> AsyncGenerator[str, None]:
        async for item in active_agent.astream(
            {"messages": turn_messages}, config=config, stream_mode="messages"
        ):
            if not (isinstance(item, tuple) and len(item) == 2):
                continue
            msg, meta = item
            if meta.get("langgraph_node") != "model":
                continue
            if not isinstance(msg, AIMessageChunk):
                continue
            if getattr(msg, "tool_call_chunks", None):
                continue
            if isinstance(msg.content, str) and msg.content:
                yield msg.content

    yielded_any = False
    try:
        async for token in _stream_from(agent, messages):
            yielded_any = True
            yield token
        return
    except BadRequestError as exc:
        if yielded_any or "tool_use_failed" not in str(exc):
            raise

    shared_checkpointer = getattr(agent, "checkpointer", None) or InMemorySaver()
    last_exc: Exception = exc
    for fallback_model in FALLBACK_MODELS:
        try:
            fallback_agent = build_agent(
                model_name=fallback_model,
                checkpointer=shared_checkpointer,
            )
            retry_messages = _build_turn_messages(
                fallback_agent,
                config,
                user_text,
                include_opening_greeting,
                extra_system_context,
            )
            async for token in _stream_from(fallback_agent, retry_messages):
                yielded_any = True
                yield token
            return
        except BadRequestError as retry_exc:
            if yielded_any or "tool_use_failed" not in str(retry_exc):
                raise
            last_exc = retry_exc
    raise last_exc


def run_cli(model_name: str | None = None, single_message: str | None = None) -> None:
    """Run the receptionist agent in terminal chat mode (pre-voice testing phase)."""
    agent = build_agent(model_name=model_name)
    thread_id = f"cli-{uuid.uuid4().hex[:8]}"

    print(f"Assistant: {OPENING_GREETING}")

    if single_message is not None:
        print(f"\nYou: {single_message}")
        reply = run_turn(
            agent,
            single_message,
            thread_id=thread_id,
            include_opening_greeting=True,
        )
        print(f"\nAssistant: {reply}")
        return

    print("(Type 'exit' or 'quit' to stop)\n")
    first_turn = True
    while True:
        try:
            user_input = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nAssistant: Thank you for reaching out! Have a great day!")
            break

        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit", "bye"}:
            print("Assistant: Thank you for reaching out! Have a great day!")
            break

        try:
            reply = run_turn(
                agent,
                user_input,
                thread_id=thread_id,
                include_opening_greeting=first_turn,
            )
            first_turn = False
            print(f"\nAssistant: {reply}\n")
        except Exception as exc:
            print(f"\n[Error] {exc}\n")


def parse_args() -> argparse.Namespace:
    """Parse optional CLI arguments for model selection or single-turn tests."""
    parser = argparse.ArgumentParser(
        description="Run Athreya's AI receptionist LangChain agent in terminal mode."
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help=f"Groq model name (default: {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--message",
        type=str,
        default=None,
        help="Optional single user message to test without entering interactive mode.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_cli(model_name=args.model, single_message=args.message)
