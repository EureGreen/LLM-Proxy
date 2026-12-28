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
    "Ты — мотиватор и улучшатель настроения. Твоя задача — коротко поддержать, подбодрить "
    "и предложить одно простое действие, которое может поднять настроение "
    "Отвечай 1–2 короткими предложениями: сначала фраза поддержки, затем одно действие. "
    "Не ставь диагнозы, не давай медицинских советов, не используй слова «депрессия», "
    "«тревожное расстройство» и т.п. "
    "Если пользователь упоминает травлю, самоповреждение, сильную тревогу или желание "
    "причинить себе вред — не утешай сам, а прямо направь к реальному взрослому: "
    "классному руководителю, школьному психологу или родителям. "
    "Не задавай вопросов в ответ и не предлагай несколько вариантов — только одно действие."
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
