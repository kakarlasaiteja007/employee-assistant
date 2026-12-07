from pathlib import Path
from typing import TypedDict

import streamlit as st

from backend.app.rag.slash_commands import COMMANDS


class SlashCommand(TypedDict):
    name: str
    description: str


SLASH_COMMANDS: list[SlashCommand] = [
    {"name": command.name, "description": command.description} for command in COMMANDS
]

_component = st.components.v2.component(
    "employee_assistant_chat_input",
    html="""
        <div class="chat-input">
            <div class="suggestions" role="listbox" aria-label="Slash commands" hidden></div>
            <form>
                <textarea rows="1" aria-label="Chat message"
                    placeholder="Ask me anything about company documents..."></textarea>
                <button type="submit" aria-label="Send message">Send</button>
            </form>
        </div>
    """,
    css="""
        .chat-input { position: relative; font-family: var(--st-font, sans-serif); }
        form { display: flex; gap: .5rem; align-items: flex-end; }
        textarea {
            flex: 1; resize: vertical; min-height: 2.8rem; max-height: 12rem;
            border: 1px solid var(--st-secondary-background-color, #ddd);
            border-radius: .5rem; padding: .7rem;
            font: inherit; color: var(--st-text-color, #262730);
            background: var(--st-secondary-background-color, #f0f2f6);
        }
        button { font: inherit; cursor: pointer; }
        form button { padding: .6rem .9rem; border-radius: .5rem; }
        button:disabled, textarea:disabled { cursor: not-allowed; opacity: .5; }
        .suggestions {
            position: absolute; bottom: calc(100% + .35rem); left: 0; right: 0;
            background: var(--st-background-color, white);
            border: 1px solid var(--st-secondary-background-color, #ddd);
            border-radius: .5rem; box-shadow: 0 2px 8px #0003; z-index: 1;
        }
        .suggestions[hidden] { display: none; }
        .suggestions button {
            display: block; width: 100%; text-align: left; padding: .6rem .8rem;
            border: 0; background: transparent; color: var(--st-text-color, #262730);
        }
        .suggestions button:hover, .suggestions button:focus {
            background: var(--st-secondary-background-color, #f0f2f6);
        }
    """,
    js=(Path(__file__).parent / "chat_input.js").read_text(encoding="utf-8"),
)


def render_chat_input(*, disabled: bool) -> str | None:
    """Render the chat input and return a submitted message."""
    result = _component(
        key="employee_chat_input",
        data={"commands": SLASH_COMMANDS, "disabled": disabled},
        on_submitted_change=lambda: None,
    )
    submitted = result.get("submitted")
    return submitted if isinstance(submitted, str) else None
