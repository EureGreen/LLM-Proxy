from fastapi import FastAPI, Request
from pydantic import BaseModel
from workers import asgi, fetch
import json
import os

app = FastAPI()

HELI_BASE_URL = "https://openrouter.ai/api/v1"
HELI_MODEL = "nvidia/nemotron-3-ultra-550b-a55b:free"


class AskRequest(BaseModel):
    queryText: str = ""
    question: str = ""


class AskResponse(BaseModel):
    answer: str
    source: str


SYSTEM_PROMPT = (
    "Ты — школьный помощник по настроению. Отвечай коротко и тепло. "
    "Не ставь диагнозы и не давай медицинских советов. "
    "Если пользователь упоминает травлю, самоповреждение или сильную тревогу — "
    "направь его к классному руководителю, школьному психологу или родителям."
)


@app.get("/")
def health():
    return {"status": "ok", "service": "llm-proxy"}


@app.post("/ask", response_model=AskResponse)
async def ask(req: AskRequest, request: Request):
    env = request.scope.get("env")
    heli_api_key = getattr(env, "HELI_API_KEY", "") if env else ""

    question = req.queryText or req.question
    if not question:
        return AskResponse(answer="Не получил вопрос.", source="error")
    if not heli_api_key:
        return AskResponse(answer="API key not configured.", source="error")

    body = json.dumps({
        "model": HELI_MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ],
    })

    resp = await fetch(
        f"{HELI_BASE_URL}/chat/completions",
        method="POST",
        headers={
            "Authorization": f"Bearer {heli_api_key}",
            "Content-Type": "application/json",
        },
        body=body,
    )

    if resp.status == 200:
        data = await resp.json()
        answer = data["choices"][0]["message"]["content"]
        return AskResponse(answer=answer, source="heli")

    if resp.status == 429:
        return AskResponse(
            answer="Сейчас слишком много запросов. Попробуй через минуту.",
            source="error",
        )

    return AskResponse(
        answer="Извини, я сейчас не могу ответить. Попробуй позже.",
        source="error",
    )


Default = asgi.entrypoint(app)
