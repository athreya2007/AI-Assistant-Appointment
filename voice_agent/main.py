"""LiveKit voice receptionist entrypoint wired to Athreya's LangChain agent."""

from __future__ import annotations

from pathlib import Path
import sys

from dotenv import load_dotenv
from groq import BadRequestError
from langchain_core.messages import ToolMessage
from livekit import agents
from livekit.agents import Agent, AgentServer, AgentSession, TurnHandlingOptions, inference
from livekit.plugins import langchain as lk_langchain

# Ensure imports work whether run via `python voice_agent/main.py` or `python -m voice_agent.main`.
CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
for path_str in (str(PROJECT_ROOT), str(CURRENT_DIR)):
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

load_dotenv(PROJECT_ROOT / ".env")

try:
    from .config import settings
except ImportError:
    from config import settings

from langchain_agent.main import FALLBACK_MODELS, OPENING_GREETING, build_voice_graph

VOICE_INSTRUCTIONS = (
    "You are Athreya's friendly, professional AI voice receptionist on a live phone or voice call. "
    "Speak in natural, concise spoken sentences without markdown formatting, tables, bullet symbols, or emojis. "
    "Always rely on your tools to look up Athreya's knowledge base, check real IST calendar slots, "
    "book appointments, and log enquiries."
)


def _is_tool_token(item: object) -> bool:
    """True for the (ToolMessage, metadata) pairs astream emits from the tools node."""
    return isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], ToolMessage)


class SpeechOnlyGraph:
    """Wraps a LangGraph instance so tool return values never reach TTS."""

    def __init__(self, graph: object) -> None:
        self._graph = graph

    def astream(self, *args: object, **kwargs: object):
        async def _filtered():
            yielded_any = False
            try:
                async for item in self._graph.astream(*args, **kwargs):
                    if not _is_tool_token(item):
                        yielded_any = True
                        yield item
                return
            except BadRequestError as exc:
                if yielded_any or "tool_use_failed" not in str(exc):
                    raise

            last_exc: Exception | None = None
            for fallback_model in FALLBACK_MODELS:
                try:
                    fallback_graph = build_voice_graph(model_name=fallback_model)
                    async for item in fallback_graph.astream(*args, **kwargs):
                        if not _is_tool_token(item):
                            yield item
                    return
                except BadRequestError as retry_exc:
                    if "tool_use_failed" not in str(retry_exc):
                        raise
                    last_exc = retry_exc
            if last_exc is not None:
                raise last_exc

        return _filtered()


class AthreyaVoiceAgent(Agent):
    """Athreya's AI receptionist voice agent backed by the LangChain graph."""

    def __init__(self) -> None:
        receptionist_graph = build_voice_graph(model_name=settings.groq_model)
        super().__init__(
            instructions=VOICE_INSTRUCTIONS,
            llm=lk_langchain.LLMAdapter(graph=SpeechOnlyGraph(receptionist_graph)),
        )


server = AgentServer()


@server.rtc_session()
async def entrypoint(ctx: agents.JobContext) -> None:
    """Create and start the LiveKit voice AgentSession for an incoming room session."""
    session = AgentSession(
        stt=inference.STT(model=settings.stt_model, language=settings.stt_language),
        tts=inference.TTS(
            model=settings.tts_model,
            voice=settings.tts_voice,
        ),
        turn_handling=TurnHandlingOptions(
            turn_detection=inference.TurnDetector(),
            endpointing={
                "mode": "fixed",
                "min_delay": 0.5,
                "max_delay": 6.0,
            },
        ),
    )

    await session.start(agent=AthreyaVoiceAgent(), room=ctx.room)
    await session.say(OPENING_GREETING, allow_interruptions=True)


if __name__ == "__main__":
    agents.cli.run_app(server)
