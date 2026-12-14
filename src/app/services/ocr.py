"""Explicitly authorized PDF OCR, with a separate durable page allowance."""
from contextlib import closing
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import sqlite3

import httpx

from app.services.document_text import DocumentError, IncompletePDF
from app.services.materials import TEXT_LIMIT, preview_text

_ENDPOINT = "https://api.deepseek.com/v1/tools/ocr"
_RESPONSE_LIMIT = 2 * 1024 * 1024


def _reserve(path: Path, key: str, count: int, limit: int) -> None:
    # The remote side may charge even after a timeout. Never replay that request.
    today = datetime.now(timezone(timedelta(hours=8))).date().isoformat()
    digest = sha256(key.encode()).hexdigest()
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("CREATE TABLE IF NOT EXISTS requests (id TEXT PRIMARY KEY, day TEXT, pages INTEGER)")
        if db.execute("SELECT 1 FROM requests WHERE id=?", (digest,)).fetchone():
            raise DocumentError("OCR_DUPLICATE", "此请求已提交。请勿重复付费，必要时可重新选择文件。")
        used = db.execute("SELECT coalesce(sum(pages),0) FROM requests WHERE day=?", (today,)).fetchone()[0]
        if used + count > limit:
            raise DocumentError("OCR_LIMIT", "本地今日 OCR 剩余页数不足，请粘贴文本。")
        db.execute("INSERT INTO requests VALUES (?,?,?)", (digest, today, count))


def _request(content: bytes, token: str) -> dict:
    with httpx.stream("POST", _ENDPOINT, headers={"Authorization": "Bearer " + token},
                      data={"purpose": "text_recognition"}, files={"file": ("resume.pdf", content, "application/pdf")},
                      timeout=60, trust_env=False, follow_redirects=False) as response:
        if response.status_code != 200:
            raise DocumentError("OCR_UNAVAILABLE", "OCR 服务未完成识别，请检查配置、额度或粘贴文本。")
        raw = bytearray()
        for part in response.iter_bytes(chunk_size=65536):
            if len(raw) + len(part) > _RESPONSE_LIMIT:
                raise DocumentError("OCR_LIMIT", "识别结果过大，请分段粘贴。")
            raw.extend(part)
    return json.loads(raw)


def _merge(result: object, pages: list[tuple[int, str]]) -> str:
    invalid = DocumentError("OCR_INCOMPLETE", "识别结果缺页、为空或被截断，请核对原件并粘贴文本。")
    if (not isinstance(result, dict) or type(result.get("page_count")) is not int
            or result["page_count"] != len(pages) or not isinstance(result.get("pages"), list)
            or len(result["pages"]) != len(pages)):
        raise invalid
    recognized = {}
    for page in result["pages"]:
        if not isinstance(page, dict):
            raise invalid
        index = page.get("index")
        if (type(index) is not int or not 0 <= index < len(pages) or index in recognized
                or page.get("finish_reason") != "stop" or not isinstance(page.get("text"), str)):
            raise invalid
        recognized[index] = page["text"].strip()
    merged = [(number, text or recognized[number - 1]) for number, text in pages]
    if any(not any(ch.isalnum() for ch in text) for _, text in merged):
        raise invalid
    raw = "\n".join(text for _, text in merged)
    if len(raw) > TEXT_LIMIT or len(text := preview_text(raw)) > TEXT_LIMIT:
        raise DocumentError("DOCUMENT_LIMIT", f"提取文本最多 {TEXT_LIMIT} 字符，请分段上传。")
    return text


class PDFRecognizer:
    def __init__(self, directory: Path, token: str, daily_pages: int):
        self._ledger = directory / "ocr.db"
        self._token = token
        self._limit = daily_pages

    def recognize(self, key: str, content: bytes, pdf: IncompletePDF) -> str:
        try:
            _reserve(self._ledger, key, pdf.page_count, self._limit)
            return _merge(_request(content, self._token), pdf.pages)
        except DocumentError:
            raise
        except (httpx.HTTPError, OSError, sqlite3.Error, ValueError, RecursionError):
            raise DocumentError("OCR_UNAVAILABLE", "OCR 未完成，未自动重试。请核对用量或改用粘贴文本。") from None
