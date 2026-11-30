from fastapi import FastAPI

from .routes import chat

app = FastAPI(title="guoxia-ai", version="0.1.0")
app.include_router(chat.router, prefix="/api/ai")


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}
