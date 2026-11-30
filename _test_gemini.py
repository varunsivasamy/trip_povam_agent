import asyncio
import httpx

import os
KEY = os.environ.get("GEMINI_API_KEY", "")
MODELS = [
    "gemini-3.5-flash",
    "gemini-3.6-flash",
    "gemini-3.7-flash",
    "gemini-3.8-flash",
    "gemini-flash-lite-latest",
    "gemini-pro-latest",
    "gemini-3.1-flash-lite",
    "gemini-3.5-flash-lite",
]


async def main():
    async with httpx.AsyncClient(timeout=20) as http:
        for model in MODELS:
            url = (
                "https://generativelanguage.googleapis.com/v1beta/models/"
                f"{model}:generateContent?key={KEY}"
            )
            payload = {
                "system_instruction": {"parts": [{"text": "You are helpful."}]},
                "contents": [{"role": "user", "parts": [{"text": "Say OK only."}]}],
                "generationConfig": {"temperature": 0, "maxOutputTokens": 10},
            }
            try:
                r = await http.post(url, json=payload)
                if r.status_code == 200:
                    text = r.json()["candidates"][0]["content"]["parts"][0]["text"]
                    print(f"OK   {model:25s} -> {text.strip()}")
                else:
                    msg = r.json().get("error", {}).get("message", "")[:60]
                    print(f"FAIL {model:25s} -> {r.status_code} {msg}")
            except Exception as e:
                print(f"ERR  {model:25s} -> {str(e)[:60]}")


asyncio.run(main())
