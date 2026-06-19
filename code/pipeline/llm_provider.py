from __future__ import annotations

import base64
import hashlib
import json
import os
import time
from pathlib import Path
import httpx
from dotenv import load_dotenv

# Load env variables
load_dotenv()

CACHE_DIR = Path(".cache")
TEXT_CACHE_PATH = CACHE_DIR / "text_cache.json"
VISION_CACHE_PATH = CACHE_DIR / "vision_cache.json"

_text_cache: dict[str, str] = {}
_vision_cache: dict[str, str] = {}
_loaded_caches = False

# Operational statistics
STATS = {
    "model_calls": {"cheap": 0, "strong": 0},
    "token_usage": {"input": 0, "output": 0},
    "escalations": 0,
    "images_processed": 0,
    "cache_hits": 0,
}

def load_caches() -> None:
    global _loaded_caches, _text_cache, _vision_cache
    if _loaded_caches:
        return
    CACHE_DIR.mkdir(exist_ok=True)
    if TEXT_CACHE_PATH.is_file():
        try:
            with TEXT_CACHE_PATH.open("r", encoding="utf-8") as f:
                _text_cache = json.load(f)
        except Exception:
            _text_cache = {}
    if VISION_CACHE_PATH.is_file():
        try:
            with VISION_CACHE_PATH.open("r", encoding="utf-8") as f:
                _vision_cache = json.load(f)
        except Exception:
            _vision_cache = {}
    _loaded_caches = True

def save_caches() -> None:
    CACHE_DIR.mkdir(exist_ok=True)
    try:
        with TEXT_CACHE_PATH.open("w", encoding="utf-8") as f:
            json.dump(_text_cache, f, indent=2, ensure_ascii=False)
    except Exception:
        pass
    try:
        with VISION_CACHE_PATH.open("w", encoding="utf-8") as f:
            json.dump(_vision_cache, f, indent=2, ensure_ascii=False)
    except Exception:
        pass

def get_image_hash(image_path: Path) -> str:
    if not image_path.is_file():
        return ""
    h = hashlib.sha256()
    with image_path.open("rb") as f:
        while chunk := f.read(8192):
            h.update(chunk)
    return h.hexdigest()

def _get_api_key() -> tuple[str, str]:
    """Returns (provider, key). Provider is either 'gemini', 'openrouter', or 'openai'."""
    gemini_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_AI_STUDIO_KEY")
    if gemini_key:
        return "gemini", gemini_key

    openrouter_key = os.getenv("OPENROUTER_KEY")
    if openrouter_key:
        return "openrouter", openrouter_key

    openai_key = os.getenv("OPENAI_API_KEY")
    if openai_key:
        return "openai", openai_key

    raise RuntimeError("No API key found in environment (GEMINI_API_KEY, OPENROUTER_KEY, or OPENAI_API_KEY).")

def call_text_llm(
    prompt: str,
    system_instruction: str | None = None,
    model_tier: str = "cheap",
    response_schema: dict | None = None,
) -> str:
    """Call a text-only LLM. Uses caching by default."""
    load_caches()
    cache_key_source = f"{system_instruction or ''}||{prompt}"
    if response_schema:
        cache_key_source += f"||{json.dumps(response_schema)}"
    cache_key = hashlib.sha256(cache_key_source.encode("utf-8")).hexdigest()

    if cache_key in _text_cache:
        STATS["cache_hits"] += 1
        return _text_cache[cache_key]

    provider, api_key = _get_api_key()
    response_text = ""

    if provider == "gemini":
        model = "gemini-2.5-flash" if model_tier == "cheap" else "gemini-1.5-pro"
        response_text = _call_gemini_api(prompt, system_instruction, model, api_key, response_schema)
    elif provider in ("openrouter", "openai"):
        if provider == "openrouter":
            model = "google/gemini-2.5-flash" if model_tier == "cheap" else "google/gemini-1.5-pro"
            url = "https://openrouter.ai/api/v1/chat/completions"
        else:
            model = "gpt-4o-mini" if model_tier == "cheap" else "gpt-4o"
            url = "https://api.openai.com/v1/chat/completions"
        response_text = _call_openai_compatible_api(url, prompt, system_instruction, model, api_key, response_schema)

    # Cache and save
    if response_text:
        _text_cache[cache_key] = response_text
        save_caches()
        STATS["model_calls"][model_tier] += 1
        if model_tier == "strong":
            STATS["escalations"] += 1

    return response_text

def call_multimodal_vlm(
    prompt: str,
    image_path: Path,
    system_instruction: str | None = None,
    model_tier: str = "cheap",
    response_schema: dict | None = None,
) -> str:
    """Call a multimodal VLM with an image. Uses caching by default."""
    load_caches()
    if not image_path.is_file():
        raise FileNotFoundError(f"Image file not found: {image_path}")

    img_hash = get_image_hash(image_path)
    cache_key_source = f"{img_hash}||{system_instruction or ''}||{prompt}"
    if response_schema:
        cache_key_source += f"||{json.dumps(response_schema)}"
    cache_key = hashlib.sha256(cache_key_source.encode("utf-8")).hexdigest()

    if cache_key in _vision_cache:
        STATS["cache_hits"] += 1
        return _vision_cache[cache_key]

    provider, api_key = _get_api_key()
    response_text = ""
    STATS["images_processed"] += 1

    if provider == "gemini":
        model = "gemini-2.5-flash" if model_tier == "cheap" else "gemini-1.5-pro"
        response_text = _call_gemini_multimodal_api(prompt, image_path, system_instruction, model, api_key, response_schema)
    elif provider in ("openrouter", "openai"):
        if provider == "openrouter":
            model = "google/gemini-2.5-flash" if model_tier == "cheap" else "google/gemini-1.5-pro"
            url = "https://openrouter.ai/api/v1/chat/completions"
        else:
            model = "gpt-4o-mini" if model_tier == "cheap" else "gpt-4o"
            url = "https://api.openai.com/v1/chat/completions"
        response_text = _call_openai_multimodal_api(url, prompt, image_path, system_instruction, model, api_key, response_schema)

    if response_text:
        _vision_cache[cache_key] = response_text
        save_caches()
        STATS["model_calls"][model_tier] += 1
        if model_tier == "strong":
            STATS["escalations"] += 1

    return response_text

def _call_gemini_api(
    prompt: str,
    system_instruction: str | None,
    model: str,
    api_key: str,
    response_schema: dict | None = None,
) -> str:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    contents = {
        "parts": [{"text": prompt}]
    }
    
    config = {"temperature": 0}
    if response_schema:
        config["responseMimeType"] = "application/json"
        config["responseSchema"] = response_schema

    payload = {
        "contents": [contents],
        "generationConfig": config,
    }
    if system_instruction:
        payload["systemInstruction"] = {
            "parts": [{"text": system_instruction}]
        }

    for attempt in range(6):
        try:
            res = httpx.post(url, json=payload, timeout=45.0)
            if res.status_code == 200:
                data = res.json()
                text = data["candidates"][0]["content"]["parts"][0]["text"]
                # Stats tracking
                # Estimate token counts
                prompt_tokens = len(prompt) // 4 + (len(system_instruction or "") // 4)
                output_tokens = len(text) // 4
                STATS["token_usage"]["input"] += prompt_tokens
                STATS["token_usage"]["output"] += output_tokens
                return text
            elif res.status_code == 429:
                sleep_time = 5 * (2 ** attempt)
                print(f"Gemini text API rate limited (429). Retrying in {sleep_time}s... (attempt {attempt+1}/6)")
                time.sleep(sleep_time)
            else:
                raise RuntimeError(f"Gemini API returned status {res.status_code}: {res.text}")
        except httpx.RequestError as e:
            if attempt == 5:
                raise
            time.sleep(2 ** attempt)
    return ""

def _call_gemini_multimodal_api(
    prompt: str,
    image_path: Path,
    system_instruction: str | None,
    model: str,
    api_key: str,
    response_schema: dict | None = None,
) -> str:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    
    # Read and encode image
    with image_path.open("rb") as f:
        image_data = f.read()
    image_b64 = base64.b64encode(image_data).decode("utf-8")
    mime_type = "image/jpeg" if image_path.suffix.lower() in (".jpg", ".jpeg") else "image/png"

    contents = {
        "parts": [
            {
                "inlineData": {
                    "mimeType": mime_type,
                    "data": image_b64
                }
            },
            {"text": prompt}
        ]
    }
    
    config = {"temperature": 0}
    if response_schema:
        config["responseMimeType"] = "application/json"
        config["responseSchema"] = response_schema

    payload = {
        "contents": [contents],
        "generationConfig": config,
    }
    if system_instruction:
        payload["systemInstruction"] = {
            "parts": [{"text": system_instruction}]
        }

    for attempt in range(6):
        try:
            res = httpx.post(url, json=payload, timeout=60.0)
            if res.status_code == 200:
                data = res.json()
                text = data["candidates"][0]["content"]["parts"][0]["text"]
                # Count roughly
                prompt_tokens = 258 + len(prompt) // 4 + (len(system_instruction or "") // 4)
                output_tokens = len(text) // 4
                STATS["token_usage"]["input"] += prompt_tokens
                STATS["token_usage"]["output"] += output_tokens
                return text
            elif res.status_code == 429:
                sleep_time = 5 * (2 ** attempt)
                print(f"Gemini VLM API rate limited (429). Retrying in {sleep_time}s... (attempt {attempt+1}/6)")
                time.sleep(sleep_time)
            else:
                raise RuntimeError(f"Gemini VLM API returned status {res.status_code}: {res.text}")
        except httpx.RequestError as e:
            if attempt == 5:
                raise
            time.sleep(2 ** attempt)
    return ""

def _call_openai_compatible_api(
    url: str,
    prompt: str,
    system_instruction: str | None,
    model: str,
    api_key: str,
    response_schema: dict | None = None,
) -> str:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    
    messages = []
    if system_instruction:
        messages.append({"role": "system", "content": system_instruction})
    messages.append({"role": "user", "content": prompt})

    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0.0,
    }
    
    if response_schema:
        # standard JSON mode or structured outputs
        payload["response_format"] = {"type": "json_object"}
        # For strict schema support, some OpenAI models support response_format with json_schema,
        # but standard json_object is generally safe.
    
    for attempt in range(6):
        try:
            # We must specify low max_tokens to avoid OpenRouter credit check issue on free/low balance accounts.
            # But we need enough tokens for output. Let's set max_tokens to 2000.
            payload["max_tokens"] = 2000
            res = httpx.post(url, headers=headers, json=payload, timeout=45.0)
            if res.status_code == 200:
                data = res.json()
                text = data["choices"][0]["message"]["content"]
                # Parse usage if returned
                usage = data.get("usage", {})
                STATS["token_usage"]["input"] += usage.get("prompt_tokens", len(prompt) // 4)
                STATS["token_usage"]["output"] += usage.get("completion_tokens", len(text) // 4)
                return text
            elif res.status_code == 429:
                sleep_time = 5 * (2 ** attempt)
                print(f"OpenAI compatible text API rate limited (429). Retrying in {sleep_time}s... (attempt {attempt+1}/6)")
                time.sleep(sleep_time)
            else:
                raise RuntimeError(f"OpenAI compatible API returned status {res.status_code}: {res.text}")
        except httpx.RequestError as e:
            if attempt == 5:
                raise
            time.sleep(2 ** attempt)
    return ""

def _call_openai_multimodal_api(
    url: str,
    prompt: str,
    image_path: Path,
    system_instruction: str | None,
    model: str,
    api_key: str,
    response_schema: dict | None = None,
) -> str:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    
    # Read and encode image
    with image_path.open("rb") as f:
        image_data = f.read()
    image_b64 = base64.b64encode(image_data).decode("utf-8")
    mime_type = "image/jpeg" if image_path.suffix.lower() in (".jpg", ".jpeg") else "image/png"
    image_data_url = f"data:{mime_type};base64,{image_b64}"

    messages = []
    if system_instruction:
        messages.append({"role": "system", "content": system_instruction})
        
    messages.append({
        "role": "user",
        "content": [
            {"type": "text", "text": prompt},
            {
                "type": "image_url",
                "image_url": {
                    "url": image_data_url
                }
            }
        ]
    })

    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": 2000,
    }
    
    if response_schema:
        payload["response_format"] = {"type": "json_object"}

    for attempt in range(6):
        try:
            res = httpx.post(url, headers=headers, json=payload, timeout=60.0)
            if res.status_code == 200:
                data = res.json()
                text = data["choices"][0]["message"]["content"]
                usage = data.get("usage", {})
                STATS["token_usage"]["input"] += usage.get("prompt_tokens", 500)
                STATS["token_usage"]["output"] += usage.get("completion_tokens", len(text) // 4)
                return text
            elif res.status_code == 429:
                sleep_time = 5 * (2 ** attempt)
                print(f"OpenAI compatible VLM API rate limited (429). Retrying in {sleep_time}s... (attempt {attempt+1}/6)")
                time.sleep(sleep_time)
            else:
                raise RuntimeError(f"OpenAI compatible Multimodal API returned status {res.status_code}: {res.text}")
        except httpx.RequestError as e:
            if attempt == 5:
                raise
            time.sleep(2 ** attempt)
    return ""
