"""
AI client — provider-agnostic wrapper.
Supports: anthropic | groq | gemini | ollama

Configure in .env:
    AI_PROVIDER=groq          # groq | gemini | anthropic | ollama
    GROQ_API_KEY=gsk_...      # free at console.groq.com
    GEMINI_API_KEY=AIza...    # free at aistudio.google.com
    ANTHROPIC_API_KEY=sk-ant- # paid, console.anthropic.com
    OLLAMA_BASE_URL=http://localhost:11434  # local, optional
    OLLAMA_MODEL=llama3.2     # local model name
"""
import json
import os
from typing import Generator

from config.settings import ANTHROPIC_API_KEY, CLAUDE_MODEL, CLAUDE_MAX_TOKENS

AI_PROVIDER   = os.getenv("AI_PROVIDER", "groq").lower().strip()
GROQ_API_KEY  = os.getenv("GROQ_API_KEY", "").strip()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").strip()
OLLAMA_MODEL  = os.getenv("OLLAMA_MODEL", "llama3.2").strip()

GROQ_MODEL   = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-1.5-flash")


def _anthropic_call(system_prompt: str, messages: list[dict], temperature: float, max_tokens: int) -> str:
    import anthropic
    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
    resp = client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=max_tokens,
        temperature=temperature,
        system=system_prompt,
        messages=messages,
    )
    return resp.content[0].text


def _anthropic_stream(system_prompt: str, messages: list[dict], temperature: float) -> Generator[str, None, None]:
    import anthropic
    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
    with client.messages.stream(
        model=CLAUDE_MODEL,
        max_tokens=CLAUDE_MAX_TOKENS,
        temperature=temperature,
        system=system_prompt,
        messages=messages,
    ) as stream:
        for text in stream.text_stream:
            yield text


def _groq_call(system_prompt: str, messages: list[dict], temperature: float, max_tokens: int) -> str:
    from groq import Groq
    client = Groq(api_key=GROQ_API_KEY)
    full_messages = [{"role": "system", "content": system_prompt}] + messages
    resp = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=full_messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return resp.choices[0].message.content


def _groq_stream(system_prompt: str, messages: list[dict], temperature: float) -> Generator[str, None, None]:
    from groq import Groq
    client = Groq(api_key=GROQ_API_KEY)
    full_messages = [{"role": "system", "content": system_prompt}] + messages
    stream = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=full_messages,
        temperature=temperature,
        max_tokens=CLAUDE_MAX_TOKENS,
        stream=True,
    )
    for chunk in stream:
        delta = chunk.choices[0].delta.content
        if delta:
            yield delta


def _gemini_call(system_prompt: str, messages: list[dict], temperature: float, max_tokens: int) -> str:
    import google.generativeai as genai
    genai.configure(api_key=GEMINI_API_KEY)
    model = genai.GenerativeModel(
        model_name=GEMINI_MODEL,
        system_instruction=system_prompt,
    )
    history = []
    for m in messages[:-1]:
        history.append({
            "role": "user" if m["role"] == "user" else "model",
            "parts": [m["content"]],
        })
    chat = model.start_chat(history=history)
    resp = chat.send_message(
        messages[-1]["content"],
        generation_config=genai.GenerationConfig(
            temperature=temperature,
            max_output_tokens=max_tokens,
        ),
    )
    return resp.text


def _gemini_stream(system_prompt: str, messages: list[dict], temperature: float) -> Generator[str, None, None]:
    import google.generativeai as genai
    genai.configure(api_key=GEMINI_API_KEY)
    model = genai.GenerativeModel(
        model_name=GEMINI_MODEL,
        system_instruction=system_prompt,
    )
    history = []
    for m in messages[:-1]:
        history.append({
            "role": "user" if m["role"] == "user" else "model",
            "parts": [m["content"]],
        })
    chat = model.start_chat(history=history)
    resp = chat.send_message(
        messages[-1]["content"],
        stream=True,
        generation_config=genai.GenerationConfig(
            temperature=temperature,
            max_output_tokens=CLAUDE_MAX_TOKENS,
        ),
    )
    for chunk in resp:
        if chunk.text:
            yield chunk.text


def _ollama_call(system_prompt: str, messages: list[dict], temperature: float, max_tokens: int) -> str:
    import requests
    full_messages = [{"role": "system", "content": system_prompt}] + messages
    resp = requests.post(
        f"{OLLAMA_BASE_URL}/api/chat",
        json={
            "model": OLLAMA_MODEL,
            "messages": full_messages,
            "stream": False,
            "options": {"temperature": temperature, "num_predict": max_tokens},
        },
        timeout=120,
    )
    resp.raise_for_status()
    return resp.json()["message"]["content"]


def _ollama_stream(system_prompt: str, messages: list[dict], temperature: float) -> Generator[str, None, None]:
    import requests
    full_messages = [{"role": "system", "content": system_prompt}] + messages
    with requests.post(
        f"{OLLAMA_BASE_URL}/api/chat",
        json={
            "model": OLLAMA_MODEL,
            "messages": full_messages,
            "stream": True,
            "options": {"temperature": temperature, "num_predict": CLAUDE_MAX_TOKENS},
        },
        stream=True,
        timeout=120,
    ) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines():
            if line:
                data = json.loads(line)
                token = data.get("message", {}).get("content", "")
                if token:
                    yield token


def _check_keys() -> None:
    """Raises ValueError with actionable message if the active provider has no key."""
    if AI_PROVIDER == "groq" and not GROQ_API_KEY:
        raise ValueError(
            "GROQ_API_KEY lipsește din .env.\n"
            "1. Mergi la https://console.groq.com → API Keys → Create Key\n"
            "2. Copiază cheia (gsk_...) în .env: GROQ_API_KEY=gsk_...\n"
            "3. Repornește Streamlit."
        )
    if AI_PROVIDER == "gemini" and not GEMINI_API_KEY:
        raise ValueError(
            "GEMINI_API_KEY lipsește din .env.\n"
            "1. Mergi la https://aistudio.google.com/app/apikey → Create API Key\n"
            "2. Copiază cheia (AIza...) în .env: GEMINI_API_KEY=AIza...\n"
            "3. Repornești Streamlit."
        )
    if AI_PROVIDER == "anthropic" and not ANTHROPIC_API_KEY:
        raise ValueError(
            "ANTHROPIC_API_KEY lipsește din .env.\n"
            "Setează AI_PROVIDER=groq și GROQ_API_KEY=gsk_... pentru varianta gratuită."
        )


def _dispatch_call(system_prompt: str, messages: list[dict], temperature: float, max_tokens: int) -> str:
    _check_keys()
    try:
        if AI_PROVIDER == "groq":
            return _groq_call(system_prompt, messages, temperature, max_tokens)
        elif AI_PROVIDER == "gemini":
            return _gemini_call(system_prompt, messages, temperature, max_tokens)
        elif AI_PROVIDER == "ollama":
            return _ollama_call(system_prompt, messages, temperature, max_tokens)
        else:
            return _anthropic_call(system_prompt, messages, temperature, max_tokens)
    except (ValueError, RuntimeError):
        raise
    except Exception as exc:
        raise RuntimeError(f"Eroare AI ({AI_PROVIDER}): {exc}") from exc


def _dispatch_stream(system_prompt: str, messages: list[dict], temperature: float) -> Generator[str, None, None]:
    _check_keys()
    try:
        if AI_PROVIDER == "groq":
            yield from _groq_stream(system_prompt, messages, temperature)
        elif AI_PROVIDER == "gemini":
            yield from _gemini_stream(system_prompt, messages, temperature)
        elif AI_PROVIDER == "ollama":
            yield from _ollama_stream(system_prompt, messages, temperature)
        else:
            yield from _anthropic_stream(system_prompt, messages, temperature)
    except (ValueError, RuntimeError):
        raise
    except Exception as exc:
        raise RuntimeError(f"Eroare AI ({AI_PROVIDER}): {exc}") from exc


def call_claude(
    system_prompt: str,
    user_message: str,
    temperature: float = 0.3,
    max_tokens: int = CLAUDE_MAX_TOKENS,
) -> str:
    """Single-turn call. Returns response text."""
    return _dispatch_call(system_prompt, [{"role": "user", "content": user_message}], temperature, max_tokens)


def call_claude_with_history(
    system_prompt: str,
    history: list[dict],
    user_message: str,
    temperature: float = 0.5,
    max_tokens: int = CLAUDE_MAX_TOKENS,
) -> str:
    """Multi-turn call with conversation history."""
    messages = list(history) + [{"role": "user", "content": user_message}]
    return _dispatch_call(system_prompt, messages, temperature, max_tokens)


def stream_claude(
    system_prompt: str,
    user_message: str,
    history: list[dict] | None = None,
    temperature: float = 0.5,
) -> Generator[str, None, None]:
    """Streaming call — yields text chunks. Use with st.write_stream()."""
    messages = list(history or []) + [{"role": "user", "content": user_message}]
    yield from _dispatch_stream(system_prompt, messages, temperature)


def call_claude_json(
    system_prompt: str,
    user_message: str,
    temperature: float = 0.1,
) -> list | dict:
    """Calls AI expecting JSON response. Parses and returns it."""
    raw = call_claude(system_prompt, user_message, temperature=temperature)
    text = raw.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        text = "\n".join(lines[1:])
        if text.endswith("```"):
            text = text[:-3].strip()
    return json.loads(text)
