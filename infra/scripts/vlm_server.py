#!/usr/bin/env python3
"""VLM HTTP server: OpenAI-compatible /v1/chat/completions backed by moondream2."""

from __future__ import annotations

import base64
import io
import os
import time
import uuid
from threading import Lock

import torch
from flask import Flask, jsonify, request
from PIL import Image
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "vikhyatk/moondream2"
REVISION = os.environ.get("VLM_REVISION", "2024-05-20")
PORT = int(os.environ.get("VLM_PORT", 8899))

app = Flask(__name__)
_model: AutoModelForCausalLM | None = None
_tokenizer: AutoTokenizer | None = None
_lock = Lock()


def _load_model() -> tuple[AutoModelForCausalLM, AutoTokenizer]:
    global _model, _tokenizer
    if _model is not None:
        return _model, _tokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        revision=REVISION,
        trust_remote_code=True,
        torch_dtype=torch.float16,
    ).to("cuda").eval()
    _tokenizer = tokenizer
    _model = model
    return _model, _tokenizer


def _decode_image(data_uri: str) -> Image.Image:
    _, b64 = data_uri.split(",", 1)
    return Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")


def _extract(messages: list) -> tuple[str, Image.Image | None]:
    prompt = ""
    image = None
    for msg in messages:
        content = msg.get("content", "")
        if isinstance(content, str):
            prompt = content
        elif isinstance(content, list):
            for part in content:
                if part.get("type") == "text":
                    prompt = part["text"]
                elif part.get("type") == "image_url":
                    url = part["image_url"]["url"]
                    if url.startswith("data:image"):
                        image = _decode_image(url)
    return prompt, image


@app.route("/v1/chat/completions", methods=["POST"])
def chat_completions():
    data = request.get_json(force=True)
    max_tokens = int(data.get("max_tokens", 100))
    prompt, image = _extract(data.get("messages", []))

    if image is None:
        return jsonify({"error": "no image provided"}), 400

    model, tokenizer = _load_model()

    with _lock:
        enc = model.encode_image(image)
        q = prompt or "Describe this image in one concise sentence."
        text = model.answer_question(enc, q, tokenizer, max_new_tokens=max_tokens)

    return jsonify({
        "id": f"chatcmpl-{uuid.uuid4().hex[:8]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": "moondream2",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": text},
            "finish_reason": "stop",
        }],
    })


@app.route("/health")
def health():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    print(f"loading {MODEL_ID} @ {REVISION} on cuda (fp16) …")
    _load_model()
    print(f"VLM server ready on :{PORT}")
    app.run(host="0.0.0.0", port=PORT, threaded=False)
