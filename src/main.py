from fastapi import FastAPI
from pydantic import BaseModel
from workers import asgi
import os
import httpx

app = FastAPI()


HELI_API_KEY = os.environ.get("HELI_API_KEY", "")
HELI_BASE_URL = "https://getheli.ru/v1"
HELI_MODEL = os.environ.get("HELI_MODEL", "thinkingmachines/inkling-2-mini")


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
async def ask(req: AskRequest):
    question = req.queryText or req.question

    if not question:
        return AskResponse(answer="Не получил вопрос.", source="error")

    if not HELI_API_KEY:
        return AskResponse(answer="API key not configured.", source="error")

    async with httpx.AsyncClient() as client:
        resp = await client.post(
            f"{HELI_BASE_URL}/chat/completions",
            headers={
                "Authorization": f"Bearer {HELI_API_KEY}",
                "Content-Type": "application/json",
            },
            json={
                "model": HELI_MODEL,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": question},
                ],
            },
        )

        if resp.status_code == 200:
            data = resp.json()
            answer = data["choices"][0]["message"]["content"]
            return AskResponse(answer=answer, source="heli")

        if resp.status_code == 429:
            return AskResponse(
                answer="Сейчас слишком много запросов. Попробуй через минуту.",
                source="error",
            )

        return AskResponse(
            answer="Извини, я сейчас не могу ответить. Попробуй позже.",
            source="error",
        )


Default = asgi.entrypoint(app)