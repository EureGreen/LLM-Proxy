from fastapi import FastAPI, Request
from pydantic import BaseModel
from workers import asgi
import httpx

app = FastAPI()

HELI_BASE_URL = "https://getheli.ru/v1"
HELI_MODEL = "thinkingmachines/inkling-2-mini"

class AskRequest(BaseModel):
    queryText: str = ""
    question: str = ""

class AskResponse(BaseModel):
    answer: str
    source: str

@app.get("/")
def health():
    return {"status": "ok", "service": "llm-proxy"}

@app.post("/ask", response_model=AskResponse)
async def ask(req: AskRequest, request: Request):
    # ✅ Чтение ключа из request.scope["env"]
    env = request.scope.get("env")
    heli_api_key = getattr(env, "HELI_API_KEY", "") if env else ""

    question = req.queryText or req.question
    if not question:
        return AskResponse(answer="Не получил вопрос.", source="error")
    if not heli_api_key:
        return AskResponse(answer="API key not configured.", source="error")

    async with httpx.AsyncClient() as client:
        resp = await client.post(
            f"{HELI_BASE_URL}/chat/completions",
            headers={
                "Authorization": f"Bearer {heli_api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": HELI_MODEL,
                "messages": [
                    {"role": "system", "content": "Ты — школьный помощник по настроению. Отвечай коротко и тепло. Не ставь диагнозы и не давай медицинских советов. Если пользователь упоминает травлю, самоповреждение или сильную тревогу — направь его к классному руководителю, школьному психологу или родителям."},
                    {"role": "user", "content": question},
                ],
            },
        )
        if resp.status_code == 200:
            data = resp.json()
            answer = data["choices"][0]["message"]["content"]
            return AskResponse(answer=answer, source="heli")
        if resp.status_code == 429:
            return AskResponse(answer="Сейчас слишком много запросов. Попробуй через минуту.", source="error")
        return AskResponse(answer="Извини, я сейчас не могу ответить. Попробуй позже.", source="error")

Default = asgi.entrypoint(app)
