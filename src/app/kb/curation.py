"""Local curation. A PDF supplies leads only. Promotion requires a separate source review."""
from datetime import date
from difflib import SequenceMatcher
from hashlib import sha256
import re

from pydantic import StrictBool

from app.kb.seed import Question, SeedBank, SeedRecord, Source, Text, prompt_key
from app.services.document_text import extract_pdf_pages

_PRIVATE = re.compile(r"\*{5,}|\*{3}@|[\w.+-]+@[\w-]+\.[\w.]+|1[3-9]\d{9}|简历|求职意向|联系方式|个人经历|身份证|sk-[a-z0-9]{8,}|api[_ -]?key", re.I)
_UNSTABLE = re.compile(r"目前|最新|永远|一定|所有版本|过时|已废弃|最新版|\blatest\b|\balways\b", re.I)
REVIEW_DAYS = 180


def _key(text):
    return "".join(ch for ch in prompt_key(text) if ch.isalnum())


def screen(text: str, bank: SeedBank, *, exclude=None) -> list[str]:
    key = _key(text)
    warnings = []
    if _PRIVATE.search(text):
        warnings.append("sensitive")
    if _UNSTABLE.search(text):
        warnings.append("version_or_absolute_claim")
    if len(key) < 8 or len(text) > 600 or len(re.findall("[?？]", text)) > 2:
        warnings.append("scope")
    for q in bank.questions:
        if q.id == exclude:
            continue
        previous = _key(q.content)
        if key == previous:
            warnings.append("duplicate:" + q.id)
        elif SequenceMatcher(None, key, previous, autojunk=False).ratio() >= 0.84:
            warnings.append("similar:" + q.id)
    return warnings


def leads(content: bytes, bank: SeedBank) -> dict:
    items, blocked, seen = [], [], set()
    for page, text in extract_pdf_pages(content):
        if _PRIVATE.search(text):
            blocked.append(page)
            continue
        for line in text.splitlines():
            for match in re.finditer(r"[^?？。！!]{1,600}[?？]", line):
                question = re.sub(r"^(?:Q\s*)?\d+[.、:：)]\s*", "", match.group().strip())
                key = _key(question)
                flags = screen(question, bank)
                if key in seen:
                    flags.append("duplicate_in_pdf")
                seen.add(key)
                items.append({"page": page, "content": question, "status": "draft", "flags": flags})
    return {"pdf_sha256": sha256(content).hexdigest(), "blocked_pages": blocked, "items": items}


def audit(q: Question, bank: SeedBank, today: date) -> list[str]:
    flags = screen(q.content, bank, exclude=q.id)
    evidence = [s for s in bank.sources if s.id in q.source_refs]
    if any(not 0 <= (today - item.checked_at).days <= REVIEW_DAYS for item in [q, *evidence]):
        flags.append("check_date")
    if any(not source.source_version for source in evidence):
        flags.append("version_unspecified")
    if _PRIVATE.search(q.model_dump_json()) or any(_PRIVATE.search(s.model_dump_json()) for s in evidence):
        flags.append("sensitive")
    if any(_key(point) in _key(q.content) for point in q.answer_points):
        flags.append("answer_in_question")
    if set(map(_key, q.answer_points)) & set(map(_key, q.common_errors)):
        flags.append("conflicting_rubric")
    return sorted(set(flags))


class Review(SeedRecord):
    draft: Question
    sources: list[Source]
    reviewer: Text
    rationale: Text
    source_checked: StrictBool
    rubric_checked: StrictBool
    privacy_checked: StrictBool


def promote(bank: SeedBank, review: Review, today: date) -> SeedBank:
    q = review.draft
    if q.status != "draft" or not all((review.source_checked, review.rubric_checked, review.privacy_checked)):
        raise ValueError("review_required")
    if any(source.id not in q.source_refs for source in review.sources):
        raise ValueError("unused_source")
    proposal = SeedBank(sources=[*bank.sources, *review.sources], questions=[*bank.questions, q])
    flags = audit(q, proposal, today)
    if flags:
        raise ValueError(",".join(flags))
    return SeedBank(sources=proposal.sources, questions=[*bank.questions, q.model_copy(update={"status": "verified"})])


def retire(bank: SeedBank, question_id: str) -> SeedBank:
    if not any(q.id == question_id and q.status == "verified" for q in bank.questions):
        raise ValueError("unknown_active_question")
    return SeedBank(sources=bank.sources, questions=[
        q.model_copy(update={"status": "retired", "revision": q.revision + 1}) if q.id == question_id else q
        for q in bank.questions])
