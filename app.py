from typing import Any, Dict

from fastapi import FastAPI
from pydantic import BaseModel

from rp_handler import handler as rp_handler


class TranslateIn(BaseModel):
    text: str  # base64-encoded UTF-8
    src: str = "auto"
    tgt: str = "en"
    max_new_tokens: int = 512
    temperature: float = 0.0


app = FastAPI()


@app.post("/translate")
def translate(inp: TranslateIn) -> Dict[str, Any]:
    event = {"input": inp.dict()}
    return rp_handler(event)


