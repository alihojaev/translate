import base64
import io
import os
from typing import Any, Dict, Optional, Tuple

import runpod
import torch


MODEL_ID = "facebook/nllb-200-3.3B"
HF_CACHE_DIR = os.getenv("HF_HOME")

_pipe = None


def _get_device_and_dtype() -> Tuple[str, torch.dtype]:
    if torch.cuda.is_available():
        return "cuda", torch.float16
    return "cpu", torch.float32


device, dtype = _get_device_and_dtype()


def get_pipeline():
    global _pipe
    if _pipe is None:
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, cache_dir=HF_CACHE_DIR)
        model = AutoModelForSeq2SeqLM.from_pretrained(
            MODEL_ID,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
            cache_dir=HF_CACHE_DIR,
        )
        model = model.to(device)
        _pipe = (tokenizer, model)
    return _pipe


def _strip_data_url(b64: str) -> str:
    if isinstance(b64, str) and b64.startswith("data:") and ";base64," in b64:
        return b64.split(",", 1)[1]
    return b64


def _b64_to_text(data_b64: str) -> str:
    b64_clean = _strip_data_url(data_b64).strip()
    padding = len(b64_clean) % 4
    if padding:
        b64_clean += "=" * (4 - padding)
    return base64.b64decode(b64_clean).decode("utf-8", errors="ignore")


def _text_to_b64(text: str) -> str:
    return base64.b64encode(text.encode("utf-8")).decode("utf-8")


LANG_TAGS = {
    # Examples: language codes must match NLLB language tags
    # Full list is in HF model card; include common ones
    "en": "eng_Latn",
    "ru": "rus_Cyrl",
    "kk": "kaz_Cyrl",
    "uk": "ukr_Cyrl",
    "de": "deu_Latn",
    "fr": "fra_Latn",
    "es": "spa_Latn",
    "tr": "tur_Latn",
    "zh": "zho_Hans",
    "zh-Hans": "zho_Hans",
    "zh-Hant": "zho_Hant",
    "ar": "arb_Arab",
}


def handler(event: Dict[str, Any]) -> Dict[str, Any]:
    try:
        payload = (event or {}).get("input", {})
        text_b64: Optional[str] = payload.get("text")
        src: str = payload.get("src", "auto")
        tgt: str = payload.get("tgt", "en")
        max_new_tokens: int = int(payload.get("max_new_tokens", 512))
        temperature: float = float(payload.get("temperature", 0.0))

        if not text_b64:
            return {"error": "Missing 'text' (base64)"}

        text = _b64_to_text(text_b64)

        tokenizer, model = get_pipeline()

        # Map simple codes to NLLB tags
        src_lang = LANG_TAGS.get(src, src if src in LANG_TAGS.values() else None)
        tgt_lang = LANG_TAGS.get(tgt, tgt if tgt in LANG_TAGS.values() else None)

        if tgt_lang is None:
            return {"error": f"Unsupported target language: {tgt}"}

        inputs = tokenizer(
            text,
            return_tensors="pt",
            padding=False,
        ).to(device)

        gen_kwargs = dict(
            max_new_tokens=max_new_tokens,
            do_sample=temperature > 0.0,
            temperature=max(0.0, min(1.5, temperature)),
        )

        if src_lang:
            tokenizer.src_lang = src_lang
        forced_bos_token_id = tokenizer.convert_tokens_to_ids(tgt_lang)

        with torch.inference_mode():
            outputs = model.generate(
                **inputs,
                forced_bos_token_id=forced_bos_token_id,
                **gen_kwargs,
            )
        translated = tokenizer.batch_decode(outputs, skip_special_tokens=True)[0]

        return {"text": _text_to_b64(translated), "tgt": tgt_lang}
    except Exception as e:
        return {"error": f"Translation failed: {e}"}


if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})


