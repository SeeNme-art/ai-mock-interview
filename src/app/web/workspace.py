"""Local Web adapter for the existing interview workflow."""
from __future__ import annotations

from contextlib import closing
from datetime import UTC, datetime
import json
import logging
import re
from pathlib import Path
import sqlite3
from threading import Lock
from typing import Literal

from app.config import Settings
from app.services.ocr import PDFRecognizer
from app.core.logging_setup import log_event
from app.core.telemetry import error_code
from app.core.tracing import active_span, operation_trace
from app.db.business import OWNER_ID, SessionError, check_business_schema, find_session
from app.db.sqlite import canonical_json, connect, sha256
from app.kb.seed import read_seed
from app.kb.store import import_seed
from app.schemas.materials import MaterialInput, ProjectInput
from app.schemas.scoring import DIMENSIONS
from app.services.evaluation import accept_evaluation
from app.services.budget import CloudLimits, PriceSnapshot, configure_budget
from app.services.first_question import read_state
from app.services.materials import MaterialDraft, preview_text, start_draft
from app.services.model_gateway import DeepSeekGateway
from app.services.model_steps import InterviewModel
from app.services.reports import generate_report

EXAMPLE = MaterialInput(
    jd_text="实现面向业务文档的检索问答工具，并能说明召回与故障处理。",
    skills=["Python", "FAISS", "SQLite", "检索评测"],
    projects=[ProjectInput(name="课程检索练习", action="实现文档分块并保存段落出处", result="用固定查询比较两种分块大小")],
)
LABELS = {"岗位描述": "jd_text", "技能": "skills", "技术栈": "skills", "项目名称": "name",
          "项目做法": "action", "个人职责": "action", "项目结果": "result", "验证结果": "result"}
MaterialSource = Literal["example", "text", "form", "pdf", "docx"]


def _candidate(text: str) -> MaterialInput:
    values = {}
    project_fields = ("name", "action", "result")
    ambiguous_project = False
    conflicts = set()
    expect_title = False
    seen_section = False
    for line in preview_text(text).splitlines():
        line = re.sub(r"^(?:#{1,6}|[-*•])\s+", "", line.strip()).replace("**", "").strip()
        if not line:
            continue
        if line.rstrip(":") in {"项目实践", "项目经历"}:
            ambiguous_project |= seen_section
            expect_title = seen_section = True
            continue
        tag, separator, value = line.partition(":")
        if expect_title and not separator and len(line) <= 48 and not re.search(r"[。!?！？]|^[-_]+$", line):
            tag, separator, value = "项目名称", ":", line
        expect_title = False
        if separator and tag.strip() in LABELS and value.strip():
            field = LABELS[tag.strip()]
            if field in project_fields and field in values:
                ambiguous_project = True
            if field in values and values[field] != value.strip():
                conflicts.add(field)
            values[field] = value.strip()
    for field in conflicts:
        values.pop(field, None)
    skills = values.get("skills", "").replace("、", ",").replace("，", ",").split(",")
    project = {name: values[name] for name in project_fields if name in values} if not ambiguous_project else {}
    return MaterialInput(jd_text=values.get("jd_text"), skills=[skill.strip() for skill in skills if skill.strip()],
                         projects=[ProjectInput(**project)] if "action" in project else [])


def _example_assessment(context):
    rubric = json.loads(context.rubric_snapshot)
    dimensions = set(rubric["applicable_dimensions"])
    exchange = context.exchanges[-1]
    return {"task_type": context.task_type, "rubric_version": rubric["rubric_version"], "dimensions": {
        name: {"applicable": name in dimensions, "value": 3 if name in dimensions else None, "reason": "示例固定反馈",
               "evidence": [{"exchange_id": exchange.id, "quote": exchange.answer}] if name in dimensions else []}
        for name in DIMENSIONS[context.task_type]
    }}


def _local_follow_up(context, example: bool) -> dict:
    if example and len(context.asked_questions) == 1:
        exchange = context.exchanges[-1]
        return {"should_probe": True, "reason": "示例追问", "purpose": "deepen",
                "probe_question": "能举一个具体例子说明你会怎样验证这个判断吗？",
                "evidence_refs": [{"exchange_id": exchange.id, "quote": exchange.answer}]}
    return {"should_probe": False, "reason": "本地模式进入评估"}


def _unavailable(_):
    raise OSError("local review mode has no evaluator")


class Workspace:
    def __init__(self, directory: Path, seed: Path, *, settings: Settings | None = None):
        self.db = directory / "interviews.db"
        self.bank = directory / "question_bank.db"
        self._seed = seed
        self._bank_ready = False
        self.cloud_enabled = settings is not None and settings.llm_web_enabled
        self.ocr = (PDFRecognizer(directory, settings.deepseek_api_key, settings.ocr_daily_pages)
                    if self.cloud_enabled and settings.ocr_daily_pages else None)
        self._cloud_limits = None
        self._cloud_model = None
        self._active_jobs: set[str] = set()
        if self.cloud_enabled:
            self._cloud_limits = CloudLimits(settings.llm_web_total_nanos, settings.llm_web_turn_nanos)
            self._session_limit = settings.llm_web_session_nanos
            price = PriceSnapshot("deepseek-flash", "deepseek-peak-2026-11-22", 300, 1200)
            gateway = DeepSeekGateway(self.db, settings, price, max_input_tokens=12_000, cloud_limits=self._cloud_limits)
            self._cloud_model = InterviewModel(gateway, max_output_tokens=1200, retries=settings.llm_max_retries)
        self._drafts: dict[str, tuple[str, MaterialDraft]] = {}
        self._lock = Lock()

    def preview(self, key: str, source: MaterialSource, text: str = "", *, file_digest: str | None = None) -> MaterialDraft:
        digest = sha256(canonical_json([source, file_digest if file_digest is not None else text]))
        with self._lock:
            self._purge_drafts()
            saved = self._drafts.get(key)
            if saved is not None:
                if saved[0] != digest:
                    raise SessionError("IDEMPOTENCY_CONFLICT", "材料预览已使用该请求标识")
                return saved[1]
            material = EXAMPLE if source == "example" else _candidate(text)
            draft = start_draft(material, "form" if source in {"example", "form"} else "text", web_source=source)
            if len(self._drafts) >= 64:
                raise SessionError("OPERATION_IN_PROGRESS", "暂存预览已满，请稍后再试")
            self._drafts[key] = (digest, draft)
            return draft

    def _purge_drafts(self) -> None:
        now = datetime.now(UTC)
        self._drafts = {key: value for key, value in self._drafts.items() if value[1].expires_at > now}

    def draft(self, draft_id: str) -> MaterialDraft | None:
        with self._lock:
            self._purge_drafts()
            return next((item for _, item in self._drafts.values() if item.id == draft_id), None)

    def forget(self, draft_id: str) -> None:
        with self._lock:
            self._drafts = {key: value for key, value in self._drafts.items() if value[1].id != draft_id}

    def prepare_bank(self) -> None:
        with self._lock:
            if self._bank_ready and self.bank.is_file():
                return
            try:
                import_seed(self.bank, read_seed(self._seed))
            except (OSError, ValueError):
                raise SessionError("CONFIGURATION_ERROR", "题库版本暂不兼容，请检查题库导入记录。") from None
            self._bank_ready = True

    def preferences(self, session_id: str) -> dict:
        with closing(connect(self.db, readonly=True)) as db, db:
            db.execute("BEGIN")
            version = check_business_schema(db)
            row = find_session(db, session_id)
            policy = json.loads(row["policy_snapshot_json"])
            return {"source": policy.get("web_source"), "cloud_assistance": policy.get("cloud_assistance", False),
                    "settings": {"directions": json.loads(row["selected_dimensions_json"]),
                                 "difficulty": row["difficulty"] if version >= 2 else "basic",
                                 "question_count": row["question_count"]}}

    def prepare_cloud(self, session_id: str) -> None:
        if not self.preferences(session_id)["cloud_assistance"] or not self.cloud_enabled:
            return
        configure_budget(self.db, session_id, hard_limit_nanos=self._session_limit,
                         closing_reserve_nanos=min(self._cloud_limits.turn_limit_nanos, self._session_limit // 4),
                         cloud_limits=self._cloud_limits)

    def state(self, session_id: str) -> dict:
        state = read_state(self.db, session_id)
        operation = state["operation"] or {}
        turn = state["current"] or {}
        if state["resume"] is None and turn.get("state") == "processing" and operation.get("decision") == "score_pending":
            state["resume"] = {"operation_id": operation["operation_id"], "kind": "answer", "reason": "score_pending"}
        return {**state, **self.preferences(session_id)}

    def _fail_queued_operation(self, session_id: str, operation_id: str) -> bool:
        """Publish the failure only if the accepted operation is still current and queued."""
        now = datetime.now(UTC).isoformat()
        with closing(connect(self.db)) as db, db:
            updated = db.execute("""UPDATE operation SET status='failed',error_code='UNEXPECTED_ERROR',updated_at=?
                                    WHERE id=? AND session_id=? AND owner_id=? AND status='queued'
                                    AND EXISTS (
                                        SELECT 1 FROM interview_session s
                                        WHERE s.id=operation.session_id AND s.owner_id=operation.owner_id
                                        AND s.delete_state='none' AND s.control_epoch=operation.expected_epoch
                                    )""", (now, operation_id, session_id, OWNER_ID))
            if updated.rowcount == 0:
                return False
            db.execute("UPDATE interview_session SET revision=revision+1 WHERE id=?", (session_id,))
        return True

    def process(self, session_id: str, operation_id: str) -> None:
        """Run an accepted job to its next saved boundary. A restart can resume it explicitly."""
        with self._lock:
            if operation_id in self._active_jobs:
                return
            self._active_jobs.add(operation_id)
        try:
            from app.workflow.interview import resume_interview

            current = self.state(session_id)
            pending = current["resume"]
            if pending and pending["reason"] == "recovery_required":
                return
            if not pending or pending["operation_id"] != operation_id:
                # Preserve the workflow's checks on replays without recording a new run.
                resume_interview(self.db, self.bank, session_id, operation_id=operation_id)
                return
            kind = pending["kind"]
            steps = {"retry_evaluation": "evaluation.retry", "start": "question.first", "answer": "decide_follow_up", "evaluate_answer": "evaluate_answer",
                     "advance": "question.advance", "skip": "question.skip", "finalize": "interview.finalize"}
            with operation_trace("web." + kind, session_id, operation_id) as trace:
                source = current["source"]
                evaluator = _example_assessment if source == "example" else _unavailable
                model = self._cloud_model if current["cloud_assistance"] else None
                handlers = {"model": model} if model is not None else {
                    "proposer": lambda context: _local_follow_up(context, source == "example"), "evaluator": evaluator,
                }
                with active_span(steps[kind]) as step:
                    state = resume_interview(self.db, self.bank, session_id, operation_id=operation_id, **handlers)
                    operation = state["operation"]
                    if operation and operation["operation_id"] == operation_id and operation["error_code"] and step:
                        if model is not None or source == "example":
                            step.error = operation["error_code"]
                            trace.error = step.error
                        elif kind == "evaluate_answer":
                            step.name = "review.unscored"
                if (operation is not None and operation["operation_id"] == operation_id
                        and operation["kind"] == "answer" and operation.get("decision") == "score_pending"):
                    score, _ = accept_evaluation(self.db, session_id, operation_id, state["revision"], f"web-score-{operation_id}")
                    self.process(session_id, score)
                    return
                if state["phase"] == "FINISHED":
                    generate_report(self.db, session_id)
        except Exception as exc:
            try:
                status = "failed" if self._fail_queued_operation(session_id, operation_id) else "unchanged"
            except sqlite3.Error:
                status = "write_failed"
            log_event("web.operation.exception", level=logging.WARNING, operation_id=operation_id,
                      status=status, error_code=error_code(exc))
        finally:
            with self._lock:
                self._active_jobs.remove(operation_id)
