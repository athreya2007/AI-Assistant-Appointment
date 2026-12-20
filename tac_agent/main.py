"""Twilio Agent Connect (TAC) server wiring Voice and SMS channels to Athreya's LangChain agent."""

from __future__ import annotations

import argparse
from collections.abc import AsyncGenerator
import logging
import os
from pathlib import Path
import sys

from dotenv import load_dotenv
from tac import TAC, TACConfig
from tac.adapters.prompt_builder import MemoryPromptBuilder
from tac.channels.sms import SMSChannel, SMSChannelConfig
from tac.channels.voice import (
    ConversationRelayProviderConfig,
    VoiceChannel,
    VoiceTwiMLOptionsConversationRelay,
)
from tac.models.session import ConversationSession
from tac.models.tac import TACMemoryResponse
from tac.server import TACFastAPIServer, TACServerConfig

# Ensure imports work whether run via `python tac_agent/main.py` or `python -m tac_agent.main`.
CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
for path_str in (str(PROJECT_ROOT), str(CURRENT_DIR)):
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

load_dotenv(PROJECT_ROOT / ".env")

from langchain_agent.main import OPENING_GREETING, arun_turn, astream_turn, build_agent

logger = logging.getLogger("athreya.tac_agent")

REQUIRED_TAC_ENV_VARS = (
    "TWILIO_ACCOUNT_SID",
    "TWILIO_AUTH_TOKEN",
    "TWILIO_API_KEY",
    "TWILIO_API_SECRET",
)

VOICE_STYLE_NOTE = (
    "Channel is live VOICE via Twilio ConversationRelay. Reply in natural, concise spoken "
    "sentences without markdown formatting, asterisks, tables, bullet symbols, or emojis."
)


def _check_missing_env_vars() -> list[str]:
    """Return required TAC environment variables missing from .env / environment."""
    return [name for name in REQUIRED_TAC_ENV_VARS if not os.getenv(name)]


def _build_extra_context(
    context: ConversationSession,
    memory: TACMemoryResponse | None,
) -> str | None:
    """Combine Twilio Conversation Memory, caller info, and voice style guidance."""
    parts: list[str] = []

    memory_context = MemoryPromptBuilder.build(memory_response=memory, context=context)
    if memory_context:
        parts.append(memory_context)

    author_address = getattr(context.author_info, "address", None) if context.author_info else None
    if author_address:
        parts.append(
            f"Caller/sender phone or address: {author_address}. "
            "When booking an appointment, you may ask if they want to use this as their contact."
        )

    if context.channel == "voice":
        parts.append(VOICE_STYLE_NOTE)

    return "\n\n".join(parts) if parts else None


def create_tac_server(
    host: str = "0.0.0.0",
    port: int = 8000,
    model_name: str | None = None,
) -> TACFastAPIServer:
    """Build and wire the TAC server, channels, and LangChain receptionist agent."""
    missing = _check_missing_env_vars()
    if missing:
        raise RuntimeError(
            "Missing required Twilio Agent Connect credentials in .env: "
            + ", ".join(missing)
            + ". See .env.example for the required variables."
        )

    tac_config = TACConfig.from_env()
    tac = TAC(config=tac_config)
    receptionist_agent = build_agent(model_name=model_name)

    has_orchestrator = bool(tac_config.conversation_configuration_id)
    has_phone = bool(tac_config.phone_numbers)
    memory_mode = "always" if has_orchestrator else "never"

    voice_channel = VoiceChannel(
        tac,
        config=ConversationRelayProviderConfig(
            memory_mode=memory_mode,
            default_twiml_options=VoiceTwiMLOptionsConversationRelay(
                welcome_greeting=OPENING_GREETING,
                welcome_greeting_interruptible="any",
            ),
        ),
    )

    messaging_channels = []
    if has_orchestrator and has_phone:
        messaging_channels.append(
            SMSChannel(tac, config=SMSChannelConfig(memory_mode="always"))
        )
    elif not has_orchestrator:
        logger.warning(
            "TWILIO_CONVERSATION_CONFIGURATION_ID is not set — running Voice in ConversationRelay-only mode (SMS & Twilio Memory disabled)."
        )
    elif not has_phone:
        logger.warning(
            "TWILIO_PHONE_NUMBER is not set — SMSChannel disabled until a Twilio phone number is configured."
        )

    async def handle_message_ready(
        message: str,
        context: ConversationSession,
        memory: TACMemoryResponse | None,
    ) -> str | None:
        conv_id = context.conversation_id
        extra_context = _build_extra_context(context, memory)

        if context.channel == "voice":
            async def _stream_tokens() -> AsyncGenerator[str, None]:
                async for token in astream_turn(
                    receptionist_agent,
                    message,
                    thread_id=conv_id,
                    include_opening_greeting=True,
                    extra_system_context=extra_context,
                ):
                    yield token

            await voice_channel.send_response(conv_id, _stream_tokens())
            return None

        return await arun_turn(
            receptionist_agent,
            message,
            thread_id=conv_id,
            include_opening_greeting=False,
            extra_system_context=extra_context,
        )

    tac.on_message_ready(handle_message_ready)

    return TACFastAPIServer(
        tac=tac,
        voice_channel=voice_channel,
        messaging_channels=messaging_channels or None,
        config=TACServerConfig(host=host, port=port),
    )


def parse_args() -> argparse.Namespace:
    """Parse CLI options for starting or validating the TAC server."""
    parser = argparse.ArgumentParser(
        description="Run Athreya's Twilio Agent Connect (TAC) server for Voice and SMS."
    )
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=int(os.getenv("PORT", "8000")))
    parser.add_argument("--model", type=str, default=None, help="Override Groq model name.")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate .env credentials and print registered FastAPI routes without starting the server.",
    )
    return parser.parse_args()


def main() -> None:
    """Entry point to validate or run the TACFastAPIServer."""
    args = parse_args()
    server = create_tac_server(host=args.host, port=args.port, model_name=args.model)

    if args.check:
        routes = [getattr(r, "path", "") for r in server.app.routes]
        print("TAC server initialized successfully.")
        print("Registered routes:", [p for p in routes if p])
        return

    if not os.getenv("TWILIO_VOICE_PUBLIC_DOMAIN"):
        print(
            "Warning: TWILIO_VOICE_PUBLIC_DOMAIN is not set in .env "
            "(set it to your ngrok domain without https://, e.g. abc123.ngrok.app, before receiving calls)."
        )
    server.start()


if __name__ == "__main__":
    main()
