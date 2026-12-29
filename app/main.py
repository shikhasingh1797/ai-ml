import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from .agent import agent
from .memory import Session, current, sessions
from .rag import policies

@asynccontextmanager
async def lifespan(app: FastAPI):
    policies.initialize()
    yield


app = FastAPI(title="ShopEasy Support", lifespan=lifespan)


class ChatRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    session_id: str = Field(min_length=1, max_length=128)
    message: str = Field(min_length=1, max_length=2000)


class ChatResponse(BaseModel):
    answer: str
    session_id: str
    tools_used: list[str]
    sources_used: list[str]


@app.get("/health")
def health():
    return {"status": "ok", "faiss_ready": policies.index is not None}


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    session = sessions.setdefault(request.session_id, Session())
    with session.lock:
        token = current.set(session)
        try:
            result = agent.invoke({"message": request.message, "tools_used": [], "sources_used": []})
            return ChatResponse(session_id=request.session_id, **result)
        except Exception:
            logging.error("Support request failed.")
            raise HTTPException(503, "Support data unavailable. Please retry.") from None
        finally:
            current.reset(token)
