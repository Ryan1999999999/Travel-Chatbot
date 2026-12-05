"""List the chat models each LLM provider makes available to YOUR keys (read from .env, never printed).

Usage:
    python scripts/list_llm_models.py
.env (project root, never committed):
    GEMINI_API_KEY=...
    NVIDIA_API_KEY=...
    GROQ_API_KEY=...
"""
import json
import urllib.request
from pathlib import Path

PROVIDERS = {
    "groq": ("GROQ_API_KEY", "https://api.groq.com/openai/v1/models"),
    "nvidia": ("NVIDIA_API_KEY", "https://integrate.api.nvidia.com/v1/models"),
    "gemini": ("GEMINI_API_KEY", "https://generativelanguage.googleapis.com/v1beta/models?pageSize=200"),
}
SKIP = ("whisper", "embed", "guard", "tts", "rerank", "vision", "image", "safety", "pii", "parse", "ocr",
        "aqa", "imagen", "veo", "audio", "speech", "retriever", "clip", "reward")


def load_env(path=Path(".env")) -> dict:
    env = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip().strip('"').strip("'")
    return env


def fetch(url: str, key: str, provider: str) -> dict:
    headers = {"User-Agent": "travel-chatbot-student-project"}
    if provider == "gemini":
        headers["x-goog-api-key"] = key
    else:
        headers["Authorization"] = f"Bearer {key}"
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=15) as r:
        return json.loads(r.read().decode("utf-8"))


def main() -> None:
    env = load_env()
    for provider, (var, url) in PROVIDERS.items():
        print(f"\n===== {provider} =====")
        key = env.get(var, "")
        if not key:
            print(f"  no {var} in .env, skipped")
            continue
        try:
            data = fetch(url, key, provider)
        except Exception as e:
            print(f"  request failed: {e}  (check the key and that the line in .env is exactly {var}=...)")
            continue
        if provider == "gemini":
            names = [m["name"].removeprefix("models/") for m in data.get("models", [])
                     if "generateContent" in m.get("supportedGenerationMethods", [])]
        else:
            names = [m["id"] for m in data.get("data", [])]
        names = sorted(n for n in names if not any(s in n.lower() for s in SKIP))
        for n in names:
            print("  ", n)
        print(f"  ({len(names)} chat models)")


if __name__ == "__main__":
    main()
