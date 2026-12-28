from fastapi import FastAPI, Request
from pydantic import BaseModel
from workers import asgi
import json

app = FastAPI()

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
    question = req.queryText or req.question

    if not question:
        return AskResponse(answer="Не получил вопрос.", source="error")

    result = await env.AI.run(
        "@cf/meta/llama-3.3-70b-instruct-fp8-fast",
        {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": question},
            ]
        },
    )

    answer = result.get("response", "Не удалось получить ответ.")
    return AskResponse(answer=answer, source="workers-ai")

Default = asgi.entrypoint(app)
