from pathlib import Path
from contextlib import closing
from functools import partial
from io import BytesIO
from importlib.util import find_spec
import json
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from fastapi.testclient import TestClient
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from app.config import Settings
from app.core.logging_setup import ConsoleFormatter, JsonFormatter
from app.db.business import MIGRATIONS, SessionError
from app.db.sqlite import connect
from app.kb.seed import read_seed
from app.kb.store import import_seed, list_questions
from app.main import create_app
from app.services.answers import accept_answer
from app.services.budget import CloudLimits, PriceSnapshot, Usage, configure_budget, invoke_budgeted
from app.services.document_text import MAX_DOCUMENT_BYTES
from app.services.model_gateway import DeepSeekGateway
from app.web.workspace import Workspace


def synthetic_docx(paragraphs, *, preamble=""):
    from xml.sax.saxutils import escape

    xml = "".join(f"<w:p><w:r><w:t>{escape(line)}</w:t></w:r></w:p>" for line in paragraphs)
    output = BytesIO()
    with ZipFile(output, "w") as package:
        package.writestr("[Content_Types].xml", '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"/>')
        package.writestr("word/document.xml", preamble + '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                         f"<w:body>{xml}</w:body></w:document>")
    return output.getvalue()


def synthetic_pdf(*, text=None, pages=1, encrypted=False):
    output = BytesIO()
    writer = PdfWriter()
    for _ in range(pages):
        page = writer.add_blank_page(width=595, height=842)
        if text and _ == 0:
            page[NameObject("/Resources")] = DictionaryObject({
                NameObject("/Font"): DictionaryObject({
                    NameObject("/F1"): DictionaryObject({
                        NameObject("/Type"): NameObject("/Font"), NameObject("/Subtype"): NameObject("/Type1"),
                        NameObject("/BaseFont"): NameObject("/Helvetica"),
                    }),
                }),
            })
            stream = DecodedStreamObject()
            stream.set_data(f"BT /F1 12 Tf 40 780 Td ({text}) Tj ET".encode("ascii"))
            page.replace_contents(stream)
    if encrypted:
        writer.encrypt("fixture-password")
    writer.write(output)
    return output.getvalue()


class WebInterviewTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.settings = Settings(_env_file=None, env="test", data_dir=self.root, log_dir=self.root / "logs",
                                 observe_db=self.root / "observe.db", observe_ui=False)
        self.client = self.new_client()

    def new_client(self):
        with patch("app.main.get_settings", return_value=self.settings):
            return TestClient(create_app(), base_url="http://127.0.0.1", client=("127.0.0.1", 37100))

    def request(self, method, path, *, key=None, body=None, status=200):
        headers = {"Idempotency-Key": key} if key else {}
        response = self.client.request(method, "/api/v1" + path, headers=headers, json=body)
        self.assertEqual(response.status_code, status, response.text)
        return response.json()["data"] if status < 300 else response.json()["error"]

    def upload(self, content, format="docx", *, key="upload"):
        return self.client.post("/api/v1/drafts/document", params={"format": format}, content=content,
                                headers={"Idempotency-Key": key, "Content-Type": "application/octet-stream"})

    def test_docx_preview_confirmation_keeps_only_selected_fields(self):
        document = synthetic_docx(["岗位描述：维护检索", "技能：Python、SQLite", "项目做法：比较索引性能",
                                   "项目结果：覆盖 37 条样本", "未确认句 RAW_PRIVATE_MARKER contact@example.test"])
        response = self.upload(document)
        self.assertEqual(response.status_code, 200, response.text)
        preview = response.json()["data"]
        self.assertEqual(self.upload(document).json()["data"], preview)
        self.assertEqual(self.upload(synthetic_docx(["其他材料"])).status_code, 409)
        self.assertIn("RAW_PRIVATE_MARKER", preview["source_text"])
        self.assertNotIn("contact@example.test", response.text)
        material = preview["material"]
        self.assertEqual(material["projects"][0]["result"], "覆盖 37 条样本")
        material["projects"][0]["result"] = "人工核对后确认覆盖 37 条样本"
        session = self.request("POST", "/sessions", key="confirm", status=201,
                               body={"draft_id": preview["draft_id"], "material": material, "mode": "mixed"})
        state = self.request("GET", f"/sessions/{session['session_id']}/state")
        self.assertEqual(state["source"], "docx")
        self.assertNotIn(b"RAW_PRIVATE_MARKER", (self.root / "interviews.db").read_bytes())
        ambiguous = self.upload(synthetic_docx(["项目名称：A", "项目做法：搭索引", "项目名称：B", "项目结果：50 次"]),
                                key="ambiguous")
        self.assertEqual(ambiguous.json()["data"]["material"]["projects"], [])

    @patch("app.services.ocr._request")
    def test_pdf_ocr_requires_consent_and_reserves_every_page_once(self, request):
        pdf = synthetic_pdf(text="First page", pages=2)

        def submit(key, consent=True, data=pdf):
            headers = {"Idempotency-Key": key, "Content-Type": "application/octet-stream"}
            if consent:
                headers["OCR-Consent"] = "send-pdf"
            return self.client.post("/api/v1/drafts/document?format=pdf", headers=headers, content=data).json()

        self.assertFalse(submit("preview")["data"]["ocr_available"])
        self.settings = self.settings.model_copy(update={
            "deepseek_api_key": "fake-credential", "llm_web_enabled": True, "ocr_daily_pages": 2,
            "llm_web_total_nanos": 50_000_000, "llm_web_session_nanos": 20_000_000, "llm_web_turn_nanos": 5_000_000})
        self.client = self.new_client()
        self.assertEqual(submit("scan", False)["data"], {"missing_pages": [2], "page_count": 2, "ocr_available": True})
        self.assertTrue(submit("text", data=synthetic_pdf(text="Local"))["ok"])
        request.assert_not_called()
        request.return_value = {"page_count": 2, "pages": [
            {"index": 1, "text": "### 项目实践\n#### 工单分派\n个人职责：回放\n验证结果：通过\n"
                                 "**技术栈：Python、Redis**\ncontact@example.test", "finish_reason": "stop"},
            {"index": 0, "text": "ignored", "finish_reason": "stop"}]}
        draft = submit("scan")["data"]
        self.assertTrue(draft["source_text"].startswith("First page\n"))
        self.assertNotIn("contact@example.test", draft["source_text"])
        self.assertEqual(draft["ocr_pages"], [2])
        self.assertEqual(draft["material"]["skills"], ["Python", "Redis"])
        self.assertEqual(draft["material"]["projects"][0]["name"], "工单分派")
        self.assertEqual(submit("scan")["error"]["code"], "OCR_DUPLICATE")
        self.assertEqual(submit("again")["error"]["code"], "OCR_LIMIT")
        request.assert_called_once()
        self.assertNotIn(b"contact@example.test", (self.root / "ocr.db").read_bytes())

    def test_markdown_heading_and_ambiguous_projects(self):
        for i, tag in enumerate(("**项目名称：测试**", "#### 项目名称：测试", "- **项目名称：** 测试")):
            data = self.request("POST", "/drafts/preview", key=f"tag-{i}", body={
                "source": "text", "text": tag + "\n项目做法：回放\n项目结果：通过"})
            self.assertEqual(data["material"]["projects"][0]["name"], "测试")
        data = self.request("POST", "/drafts/preview", key="two", body={
            "source": "text", "text": "技能：Python\n项目实践\n测试\n个人职责：回放\n技术栈：Redis\n项目经历\n其他\n验证结果：通过"})
        self.assertEqual(data["material"]["projects"], [])
        self.assertEqual(data["material"]["skills"], [])

    def test_pdf_text_and_manual_entry(self):
        response = self.upload(synthetic_pdf(text="Checked 37 rows."), "pdf")
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["data"]["source_text"], "Checked 37 rows.")
        start = self.request("POST", "/drafts/preview", key="manual", body={"source": "form"})
        self.assertEqual(start["material"]["skills"], [])
        self.request("POST", "/sessions", key="confirm", status=201, body={
            "draft_id": start["draft_id"], "material": {"skills": ["SQLite"]}, "mode": "knowledge_only"})

    def test_document_failures_are_safe_and_stream_size_is_bounded(self):
        cases = [
            (b"RAW_PRIVATE_MARKER", "pdf", 422, "DOCUMENT_INVALID"),
            (b"RAW_PRIVATE_MARKER", "docx", 422, "DOCUMENT_INVALID"),
            (synthetic_pdf(text="RAW_PRIVATE_MARKER", pages=2), "pdf", 422, "DOCUMENT_PARTIAL"),
            (synthetic_pdf(), "pdf", 422, "DOCUMENT_NO_TEXT"),
            (synthetic_pdf(encrypted=True), "pdf", 422, "DOCUMENT_ENCRYPTED"),
            (synthetic_pdf(pages=21), "pdf", 422, "DOCUMENT_LIMIT"),
            (synthetic_docx(["A" * 16001]), "docx", 422, "DOCUMENT_LIMIT"),
            (synthetic_docx(["A"], preamble="<!DOCTYPE document>"), "docx", 422, "DOCUMENT_INVALID"),
            (b"A" * (MAX_DOCUMENT_BYTES + 1), "docx", 413, "DOCUMENT_TOO_LARGE"),
            (iter([b"A" * MAX_DOCUMENT_BYTES, b"A"]), "docx", 413, "DOCUMENT_TOO_LARGE"),
        ]
        for content, format, status, code in cases:
            with self.subTest(format=format, code=code):
                response = self.upload(content, format)
                self.assertEqual(response.status_code, status, response.text)
                self.assertEqual(response.json()["error"]["code"], code)
                self.assertNotIn("RAW_PRIVATE_MARKER", response.text)

    def configured(self, *, source="example"):
        preview = self.request("POST", "/drafts/preview", key="preview", body={"source": source})
        confirmed = {"draft_id": preview["draft_id"], "material": preview["material"],
                     "mode": "mixed" if source == "example" else "knowledge_only"}
        new = self.request("POST", "/sessions", key="confirm", body=confirmed, status=201)
        session = new["session_id"]
        plan = self.request("PATCH", f"/sessions/{session}/config", key="plan",
                            body={"expected_revision": new["revision"], "choices": {}}, status=202)
        return session, plan["revision"], confirmed

    def test_restart_waits_for_explicit_resume_even_when_start_is_replayed(self):
        from app.services.recovery import scan_interrupted
        session, revision, _ = self.configured()
        base = f"/sessions/{session}"
        body = {"expected_revision": revision}
        with patch("app.web.workspace.Workspace.process"):
            self.request("POST", base + "/start", key="interrupted", status=202, body=body)
        self.assertEqual(scan_interrupted(self.root / "interviews.db"), 1)
        self.request("POST", base + "/start", key="interrupted", status=202, body=body)
        state = self.request("GET", base + "/state")
        self.assertEqual(state["resume"]["reason"], "recovery_required")
        self.assertIsNone(state["current"])
        self.request("POST", base + "/resume", key="resume", status=202, body={
            "operation_id": state["resume"]["operation_id"], "expected_revision": state["revision"]})
        self.assertEqual(self.request("GET", base + "/state")["current"]["seq"], 1)

    def test_existing_bank_upgrades_and_respects_five_and_eight_question_capacity(self):
        path = self.root / "question_bank.db"
        bank = read_seed(ROOT / "data/seeds/knowledge_questions.json")
        original_ids = {101, 102, 103, 104, 201, 202, 203, 301, 302, 303}
        legacy = [question for question in bank.questions if question.stable_faiss_id in original_ids]
        source_ids = {reference for question in legacy for reference in question.source_refs}
        legacy_sources = [source for source in bank.sources if source.id in source_ids]
        self.assertEqual(len(legacy), 10)
        import_seed(path, bank.model_copy(update={"questions": legacy, "sources": legacy_sources}))
        session, revision, _ = self.configured(source="form")
        self.assertEqual(len(list_questions(path)), 60)
        route = f"/sessions/{session}/config"
        plan = self.request("PATCH", route, key="single-five", status=202,
                            body={"expected_revision": revision, "choices": {"directions": ["rag"], "difficulty": "applied"}})
        self.assertEqual((plan["counts"]["knowledge"], plan["question_count"]), (5, 5))
        single = self.request("PATCH", route, key="single-eight", status=202, body={
            "expected_revision": plan["revision"], "choices": {"directions": ["rag"], "question_count": 8}})
        self.assertEqual((single["counts"]["knowledge"], len(single["items"])), (8, 8))
        wider = self.request("PATCH", route, key="two-eight", status=202, body={
            "expected_revision": single["revision"], "choices": {"directions": ["rag", "agent"], "question_count": 8}})
        self.assertEqual((wider["counts"]["knowledge"], len(wider["items"])), (8, 8))

    @unittest.skipUnless(find_spec("faiss") and find_spec("fastembed"), "requires optional vector dependencies")
    def test_vector_plan_uses_workspace_index_and_preserves_fallback_reason_on_reload(self):
        from app.kb.retrieval import rebuild_index

        class FixtureEmbedder:
            dimension = 2
            model_id = "web-regression"

            def embed(self, texts):
                return [(1, 0) for _ in texts]

        session, revision, _ = self.configured()
        base = f"/sessions/{session}"
        index = self.root / "index/questions"
        bank = self.root / "question_bank.db"
        embedder = FixtureEmbedder()

        def plan(key, vector):
            nonlocal revision
            result = self.request("PATCH", base + "/config", key=key, status=202,
                                  body={"expected_revision": revision, "choices": {}, "vector": vector})
            revision = result["revision"]
            self.assertEqual(self.request("GET", base + "/plan"), result)
            self.assertEqual(len(result["items"]), 5)
            return result

        with patch("app.kb.embedding.LocalChineseEmbedder", return_value=embedder) as model:
            self.assertEqual(plan("missing", True)["retrieval"], {"method": "sqlite", "reason": "INDEX_MISSING"})
            model.assert_called_with(self.root / "index/bge-small-zh-v1.5")

            seed = read_seed(ROOT / "data/seeds/knowledge_questions.json")
            partial = self.root / "partial.db"
            import_seed(partial, seed.model_copy(update={"questions": seed.questions[:10]}))
            rebuild_index(partial, index, embedder)
            self.assertEqual(plan("stale", True)["retrieval"], {"method": "sqlite", "reason": "INDEX_STALE"})

            manifest = rebuild_index(bank, index, embedder)
            self.assertEqual(len(manifest["questions"]), 60)
            ranked = plan("aligned", True)["retrieval"]
            self.assertEqual(ranked["method"], "faiss")
            self.assertEqual({v["index_version"] for v in ranked["versions"].values()}, {manifest["index_version"]})
            self.assertNotIn("retrieval", plan("disable-vector", False))

    @unittest.skipUnless(find_spec("faiss") and find_spec("fastembed"), "requires optional vector dependencies")
    def test_opt_in_rag_generation_bills_first_turn_and_falls_back_on_failed_check(self):
        from app.kb.retrieval import rebuild_index

        class Embedder:
            dimension, model_id = 2, "pilot"

            def embed(self, texts):
                return [(1, 0) for _ in texts]

        calls = []
        candidate = "知识库按段落创建索引时，怎样减少切断上下文的风险？"

        def transport(body, *_):
            request = json.loads(body)
            context = json.loads(request["messages"][1]["content"])
            calls.append(context)
            result = ({"grounded": approved, "same_rubric": True, "single_focus": True, "no_hint": True}
                      if "candidate" in context else {"question": candidate, "source_id": context["sources"][0]})
            payload = {"model": request["model"], "usage": {"prompt_tokens": 180, "completion_tokens": 20, "total_tokens": 200},
                       "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": json.dumps(result)}}]}
            return 200, json.dumps(payload).encode()

        self.settings = self.settings.model_copy(update={"deepseek_api_key": "fake-credential", "llm_web_enabled": True,
                                                         "llm_web_total_nanos": 50_000_000,
                                                         "llm_web_session_nanos": 20_000_000, "llm_web_turn_nanos": 5_000_000})
        with patch("app.web.workspace.DeepSeekGateway", partial(DeepSeekGateway, transport=transport)):
            self.client = self.new_client()
        bank = self.root / "question_bank.db"
        import_seed(bank, read_seed(ROOT / "data/seeds/knowledge_questions.json"))
        rebuild_index(bank, self.root / "index/questions", Embedder())
        for i, approved in enumerate((False, True, False)):
            if i == 2:
                candidate = "切分文档必须控制在 4739 字符以内时如何处理？"
            preview = self.request("POST", "/drafts/preview", key=f"preview-{i}", body={"source": "text", "text": "PRIVATE_TEST"})
            new = self.request("POST", "/sessions", key=f"confirm-{i}", status=201, body={
                "draft_id": preview["draft_id"], "material": preview["material"],
                "mode": "knowledge_only", "cloud_assistance": True})
            base = f"/sessions/{new['session_id']}"
            with patch("app.kb.embedding.LocalChineseEmbedder", return_value=Embedder()):
                plan = self.request("PATCH", base + "/config", key=f"plan-{i}", status=202,
                                    body={"expected_revision": new["revision"], "choices": {"directions": ["rag"]}, "vector": True})
            for _ in range(2):
                self.request("POST", base + "/start", key=f"start-{i}", status=202,
                             body={"expected_revision": plan["revision"], "rag_pilot": True})
            state = self.request("GET", base + "/state")
            self.assertIsNotNone(state["current"], state["operation"])
            turn = state["current"]
            self.assertEqual(turn["generation_method"], "generated" if approved else "original")
            self.assertEqual(turn["question"], candidate if approved else calls[-1]["content"])
            self.assertEqual(turn["fallback_reason"], ("pilot_rejected", None, "pilot_new_constraint")[i])
            with closing(connect(self.root / "interviews.db", readonly=True)) as db:
                self.assertEqual(db.execute("SELECT count(*) FROM call_attempt WHERE turn_id=?",
                                            (turn["turn_id"],)).fetchone()[0], 1 if i == 2 else 2)
        self.assertEqual(len(calls), 5)
        self.assertNotIn("PRIVATE_TEST", json.dumps(calls))

    def test_cloud_mode_is_explicit_and_uses_validated_feedback(self):
        from app.core.tracing import init_tracing, shutdown_tracing

        contexts = []
        scoring_prompts = {}
        probe_prompts = []

        def transport(body, _key, _timeout):
            request = json.loads(body)
            context = json.loads(request["messages"][1]["content"])
            contexts.append(context)
            exchanges = context["exchanges"]
            if exchanges[-1]["answer"] == "合成供应商拒绝":
                return 401, b"ignored provider error"
            ref = {"exchange_id": exchanges[-1]["id"], "quote": exchanges[-1]["answer"]}
            if "rubric" in context:
                active = context["rubric"]["applicable_dimensions"]
                prompts = scoring_prompts.setdefault(exchanges[-1]["answer"], [])
                prompts.append(request["messages"][0]["content"])
                result = {"dimensions": {
                    name: {"value": 3, "reason": "有具体核对步骤", "evidence": [ref]}
                    for name in active
                }}
                if exchanges[-1]["answer"] == "记录命中的题目和修订号" and len(prompts) == 1:
                    del result["dimensions"]["correctness"]
                if exchanges[-1]["answer"] == "合成引用校验" and len(prompts) <= 2:
                    ref["quote"] = "REJECTED_PRIVATE_MARKER"
            elif exchanges[-1]["answer"] == "合成引用校验":
                result = {"answer_state": "complete", "should_probe": False, "reason": "直接进入评分"}
                probe_prompts.append(request["messages"][0]["content"])
                if len(probe_prompts) == 1:
                    result["evidence_refs"] = [{**ref, "quote": "PRIVATE_PROBE_QUOTE"}]
            elif len(exchanges) == 1:
                result = {"answer_state": "partial", "should_probe": True, "purpose": "deepen", "reason": "核对具体步骤",
                          "evidence_refs": [ref], "probe_question": "你会记录哪两项检查结果？"}
            else:
                result = {"answer_state": "complete", "should_probe": False, "reason": "已给出检查步骤"}
            payload = {"model": request["model"], "usage": {"prompt_tokens": 180, "completion_tokens": 20, "total_tokens": 200},
                       "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": json.dumps(result)}}]}
            return 200, json.dumps(payload).encode()

        self.settings = self.settings.model_copy(update={"deepseek_api_key": "fake-credential", "llm_web_enabled": True,
                                                         "observe_ui": True,
                                                         "llm_web_total_nanos": 50_000_000,
                                                         "llm_web_session_nanos": 20_000_000, "llm_web_turn_nanos": 5_000_000})
        with patch("app.web.workspace.DeepSeekGateway", partial(DeepSeekGateway, transport=transport)):
            self.client = self.new_client()
        store = init_tracing(self.settings)
        self.addCleanup(shutdown_tracing)
        self.assertIn("我同意本场使用 DeepSeek", self.client.get("/new").text)
        example = self.request("POST", "/drafts/preview", key="preview-example", body={"source": "example"})
        self.request("POST", "/sessions", key="refuse-example", status=503, body={
            "draft_id": example["draft_id"], "material": example["material"], "mode": "mixed", "cloud_assistance": True})
        preview = self.request("POST", "/drafts/preview", key="preview", body={"source": "text",
                               "text": "未确认原文 RAW_PRIVATE_MARKER"})
        new = self.request("POST", "/sessions", key="cloud-confirm", status=201, body={
            "draft_id": preview["draft_id"], "material": preview["material"],
            "mode": "knowledge_only", "cloud_assistance": True})
        base = f"/sessions/{new['session_id']}"
        plan = self.request("PATCH", base + "/config", key="plan", status=202,
                            body={"expected_revision": new["revision"], "choices": {}})
        self.request("POST", base + "/start", key="start", status=202, body={"expected_revision": plan["revision"]})
        self.assertEqual(contexts, [])
        for index, answer in enumerate(("先核对审核题版本", "记录命中的题目和修订号")):
            state = self.request("GET", base + "/state")
            self.assertTrue(state["cloud_assistance"])
            self.assertEqual(state["current"]["round_no"], index)
            turn = state["current"]
            body = {"exchange_id": turn["exchange_id"], "expected_revision": state["revision"], "answer": answer}
            route = f"/turns/{turn['turn_id']}/answer"
            receipt = self.request("POST", route, key=f"cloud-answer-{index}", body=body, status=202)
            self.assertEqual(receipt, self.request("POST", route, key=f"cloud-answer-{index}", body=body, status=202))
        state = self.request("GET", base + "/state")
        self.assertEqual(state["progress"]["scored"], 1)
        self.assertEqual(len(contexts), 4)
        self.assertTrue(store.flush())
        traces = self.request("GET", "/observe/traces?session_id=" + new["session_id"])["items"]
        answers = [row for row in traces if row["name"] == "web.answer"]
        self.assertEqual(len(answers), 2)
        self.assertEqual(sum(row["total_tokens"] for row in answers), 800)
        detail = self.request("GET", "/observe/traces/t_" + receipt["operation_id"])
        steps = {s["name"]: s for s in detail["spans"]}
        self.assertEqual(steps["deepseek.probe.1"]["parent_id"], steps["decide_follow_up"]["id"])
        for attempt in (1, 2):
            node = steps[f"deepseek.evaluate.{attempt}"]
            self.assertEqual(node["parent_id"], steps["evaluate_answer"]["id"])
            self.assertEqual((node["tokens_in"], node["tokens_out"]), (180, 20))
        self.assertIn("输入 180 · 输出 20 token", self.client.get("/observe/traces/t_" + receipt["operation_id"]).text)
        self.assertNotIn(answer, str(detail))
        self.assertEqual(self.request("GET", "/observe/traces?session_id=other")["items"], [])
        prompts = scoring_prompts["记录命中的题目和修订号"]
        self.assertEqual(len(prompts), 2)
        self.assertIn("dimensions.correctness", prompts[1])
        self.assertNotIn("RAW_PRIVATE_MARKER", str(contexts))
        self.request("POST", base + "/advance", key="next-cloud", status=202,
                     body={"expected_revision": state["revision"]})
        state = self.request("GET", base + "/state")
        turn = state["current"]
        self.request("POST", f"/turns/{turn['turn_id']}/answer", key="provider-rejection", status=202, body={
            "exchange_id": turn["exchange_id"], "expected_revision": state["revision"], "answer": "合成供应商拒绝"})
        state = self.request("GET", base + "/state")
        self.assertEqual((state["progress"]["answered"], state["progress"]["scored"]), (2, 1))
        self.assertIsNone(state["resume"])
        self.request("POST", base + "/advance", key="next-validation", status=202,
                     body={"expected_revision": state["revision"]})
        state = self.request("GET", base + "/state")
        turn = state["current"]
        receipt = self.request("POST", f"/turns/{turn['turn_id']}/answer", key="invalid-evidence", status=202, body={
            "exchange_id": turn["exchange_id"], "expected_revision": state["revision"], "answer": "合成引用校验"})
        self.assertEqual(len(probe_prompts), 2)
        self.assertNotIn("PRIVATE_PROBE_QUOTE", probe_prompts[1])
        self.assertTrue(store.flush())
        trace_path = "/observe/traces/t_" + receipt["operation_id"]
        trace = self.request("GET", trace_path)
        steps = {s["name"]: s for s in trace["spans"]}
        rejection = steps["probe.reject.1.evidence_refs.quote"]
        self.assertEqual(rejection["parent_id"], steps["decide_follow_up"]["id"])
        self.assertEqual(rejection["error"], "PROBE_EVIDENCE_NOT_FOUND")
        self.assertEqual(steps["decide_follow_up"]["status"], "ok")
        self.assertEqual(steps["deepseek.probe.2"]["status"], "ok")
        self.assertEqual(trace["trace"]["total_tokens"], 800)
        page = self.client.get(trace_path).text
        self.assertIn("PROBE_EVIDENCE_NOT_FOUND", page)
        self.assertNotIn("PRIVATE_PROBE_QUOTE", page + str(trace))
        state = self.request("GET", base + "/state")
        self.assertEqual((state["progress"]["answered"], state["progress"]["scored"]), (3, 1))
        prompts = scoring_prompts["合成引用校验"]
        self.assertEqual(len(prompts), 2)
        self.assertIn("dimensions.correctness.evidence", prompts[1])
        self.assertNotIn("REJECTED_PRIVATE_MARKER", prompts[1])
        self.request("POST", base + "/abort", key="abort", status=202,
                     body={"expected_revision": state["revision"], "reason": "user_cancel"})
        report = self.request("GET", base + "/report")
        self.assertTrue(report["cloud_assistance"])
        self.assertEqual(report["knowledge_score"], 75.0)
        first = report["items"][0]["evaluation"]["assessment"]
        self.assertEqual((first["task_type"], first["rubric_version"]), ("knowledge", "knowledge-v1"))
        self.assertIs(first["dimensions"]["relevance"]["applicable"], False)
        self.assertIsNone(first["dimensions"]["relevance"]["value"])
        self.assertEqual(report["items"][1]["evaluation"]["error_code"], "MODEL_REQUEST_REJECTED")
        failed = report["items"][2]["evaluation"]
        self.assertEqual((failed["error_code"], failed["item_score"]), ("OUTPUT_INVALID", None))
        self.assertEqual(failed["model_context"]["validation_failure"]["reason"], "EVIDENCE_NOT_FOUND")
        markdown = self.client.get(f"/api/v1/reports/{report['id']}/export").text
        self.assertIn("本场启用了实验性 DeepSeek 点评", markdown)
        self.assertIn("dimensions.correctness.evidence", markdown)
        self.assertNotIn("REJECTED_PRIVATE_MARKER", markdown)
        self.assertTrue(store.flush())
        self.assertTrue(store.list_traces(status="error", session_id=new["session_id"]))
        route = "/turns/" + report["items"][2]["turn_id"] + "/evaluation/retry"
        body = {"expected_revision": self.request("GET", base + "/state")["revision"]}
        receipt = self.request("POST", route, key="manual-retry", body=body, status=202)
        current = self.request("GET", base + "/state")
        self.assertEqual(current["operation"]["status"], "succeeded", current["operation"])
        self.assertEqual(self.request("POST", route, key="manual-retry", body=body, status=202), receipt)
        self.assertEqual(len(prompts), 3)
        latest = self.request("GET", base + "/report")
        self.assertEqual(latest["revision_no"], 2)
        self.assertEqual(latest["items"][2]["evaluation"]["status"], "ready")
        self.assertEqual(latest["items"][0], report["items"][0])
        self.assertEqual(self.request("GET", base + "/report?revision=1"), report)
        self.request("POST", route, key="repeat-success", body={"expected_revision": current["revision"]}, status=409)
        self.assertEqual(len(prompts), 3)
        rejected = "/turns/" + report["items"][1]["turn_id"] + "/evaluation/retry"
        self.request("POST", rejected, key="still-failing", body={"expected_revision": current["revision"]}, status=202)
        self.assertEqual(self.request("GET", base + "/state")["operation"]["status"], "failed")
        self.assertEqual(self.request("GET", base + "/report"), latest)
        with closing(connect(self.settings.observe_db, readonly=True)) as db:
            dumped = "\n".join(db.iterdump())
            for marker in ("RAW_PRIVATE_MARKER", "REJECTED_PRIVATE_MARKER", "PRIVATE_PROBE_QUOTE",
                           "fake-credential", "合成供应商拒绝", answer):
                self.assertNotIn(marker, dumped)
        clone = self.request("POST", base + "/clone", key="clone", status=201)
        self.assertFalse(self.request("GET", f"/sessions/{clone['session_id']}/state")["cloud_assistance"])

    def test_cloud_budget_spans_sessions_and_turn_limits(self):
        path = self.root / "interviews.db"
        limits = CloudLimits(100, 60)

        def ready(index):
            preview = self.request("POST", "/drafts/preview", key=f"draft-{index}", body={"source": "form", "text": str(index)})
            new = self.request("POST", "/sessions", key=f"new-{index}", status=201, body={
                "draft_id": preview["draft_id"], "material": preview["material"], "mode": "knowledge_only"})
            session_id = new["session_id"]
            base = f"/sessions/{session_id}"
            configure_budget(path, session_id, hard_limit_nanos=100, cloud_limits=limits)
            plan = self.request("PATCH", base + "/config", key=f"plan-{index}", status=202,
                                body={"expected_revision": new["revision"], "choices": {}})
            self.request("POST", base + "/start", key=f"start-{index}", status=202, body={"expected_revision": plan["revision"]})
            state = self.request("GET", base + "/state")
            turn = state["current"]
            accepted = accept_answer(path, session_id, turn["turn_id"], turn["exchange_id"], state["revision"],
                                     f"saved-{index}", "合成回答")
            return session_id, accepted["operation_id"], turn["turn_id"]

        price = PriceSnapshot("deepseek-flash", "synthetic", 1, 1)

        def bill(context, step):
            session_id, operation, turn = context
            return invoke_budgeted(path, session_id, operation, step, role="probe", attempt_no=1, price=price,
                                   estimated_input_tokens=20, max_output_tokens=25, send_once=lambda _: ("sent", Usage(20, 25)),
                                   cloud_limits=limits, turn_id=turn)

        first, second, third = (ready(index) for index in range(3))
        self.assertEqual(bill(first, "first"), "sent")
        with self.assertRaises(SessionError) as blocked:
            bill(first, "same-turn")
        self.assertEqual(blocked.exception.code, "TURN_BUDGET_EXHAUSTED")
        self.assertEqual(bill(second, "second"), "sent")
        with self.assertRaises(SessionError) as exhausted:
            bill(third, "third")
        self.assertEqual(exhausted.exception.code, "BUDGET_EXHAUSTED")
        base = f"/sessions/{first[0]}"
        state = self.request("GET", base + "/state")
        self.request("POST", base + "/abort", key="abort-budget", status=202,
                     body={"expected_revision": state["revision"], "reason": "user_cancel"})
        state = self.request("GET", base + "/state")
        headers = {"Idempotency-Key": "remove-budget"}
        response = self.client.request("DELETE", "/api/v1" + base, headers=headers,
                                       json={"expected_revision": state["revision"]})
        self.assertIn(response.status_code, (202, 204), response.text)
        with closing(connect(path, readonly=True)) as db:
            self.assertEqual(tuple(db.execute("SELECT spent_nanos,reserved_nanos FROM cloud_budget WHERE id=1").fetchone()), (90, 0))
            self.assertIsNone(db.execute("SELECT 1 FROM call_attempt WHERE session_id=?", (first[0],)).fetchone())

    def test_complete_mixed_http_flow_replay_and_report_after_app_restart(self):
        session, revision, confirmed = self.configured()
        base = f"/sessions/{session}"
        self.assertEqual(self.request("POST", "/sessions", key="confirm", body=confirmed, status=201)["session_id"], session)
        self.assertEqual(self.request("GET", base + "/report", status=409)["code"], "ILLEGAL_ACTION")
        self.request("POST", base + "/start", key="start", body={"expected_revision": revision}, status=202)
        for number in range(1, 6):
            state = self.request("GET", base + "/state")
            turn = state["current"]
            self.assertEqual(turn["seq"], number)
            body = {"exchange_id": turn["exchange_id"], "expected_revision": state["revision"], "answer": "本机合成答复"}
            route = f"/turns/{turn['turn_id']}/answer"
            receipt = self.request("POST", route, key=f"answer-{number}", body=body, status=202)
            self.assertEqual(self.request("POST", route, key=f"answer-{number}", body=body, status=202), receipt)
            state = self.request("GET", base + "/state")
            if number == 1:
                self.assertEqual(state["current"]["round_no"], 1)
                self.request("POST", route, key="follow-up",
                             body={"exchange_id": state["current"]["exchange_id"], "expected_revision": state["revision"],
                                   "answer": "固定对照输入"}, status=202)
                state = self.request("GET", base + "/state")
            if state["phase"] != "FINISHED":
                self.request("POST", base + "/advance", key=f"advance-{number}",
                             body={"expected_revision": state["revision"]}, status=202)
        self.client = self.new_client()
        report = self.request("GET", base + "/report")
        self.assertEqual(report["category_counts"], {"knowledge": 3, "project": 2})
        self.assertEqual(report["source"], "example")
        self.assertEqual(report["counts"]["answered"], 5)

    def test_background_answer_exception_fails_queued_operation_and_keeps_saved_answer(self):
        session, revision, _ = self.configured()
        base = f"/sessions/{session}"
        self.request("POST", base + "/start", key="start", body={"expected_revision": revision}, status=202)
        before = self.request("GET", base + "/state")
        turn = before["current"]
        answer = "SAVED_ANSWER_PRIVATE"
        secret = "BACKGROUND_EXCEPTION_PRIVATE"
        route = f"/turns/{turn['turn_id']}/answer"
        body = {"exchange_id": turn["exchange_id"], "expected_revision": before["revision"], "answer": answer}
        with self.assertLogs("app", level="INFO") as logs, patch(
            "app.workflow.interview.resume_interview", side_effect=RuntimeError(secret),
        ):
            receipt = self.request("POST", route, key="answer", status=202, body=body)

        operation = receipt["operation_id"]
        saved = self.request("GET", f"/operations/{operation}")
        self.assertEqual((saved["status"], saved["error_code"]), ("failed", "UNEXPECTED_ERROR"))
        state = self.request("GET", base + "/state")
        self.assertEqual((state["operation"]["status"], state["revision"]), ("failed", before["revision"] + 2))
        self.assertEqual(state["current"]["answer"], answer)
        self.assertEqual(state["progress"]["answered"], 1)
        self.assertIsNone(state["resume"])
        self.assertNotIn(secret, json.dumps(saved))
        self.assertNotIn(secret, json.dumps(state))

        record, = logs.records
        formatted = JsonFormatter().format(record)
        event = json.loads(formatted)
        self.assertEqual((event["level"], event["event"]), ("WARNING", "web.operation.exception"))
        self.assertEqual(event["fields"], {"operation_id": operation, "status": "failed", "error_code": "RUNTIME_ERROR"})
        console = ConsoleFormatter().format(record)
        self.assertIn(operation, console)
        for output in (formatted, console, *logs.output):
            for private in (secret, answer, "Traceback"):
                self.assertNotIn(private, output)

        self.assertEqual(self.request("POST", route, key="answer", status=202, body=body), receipt)
        self.assertEqual(self.request("GET", base + "/state"), state)

    def test_background_exception_does_not_overwrite_a_nonqueued_operation(self):
        session, revision, _ = self.configured()
        base = f"/sessions/{session}"
        with patch.object(Workspace, "process"):
            receipt = self.request("POST", base + "/start", key="start", status=202,
                                   body={"expected_revision": revision})
        operation = receipt["operation_id"]
        before = self.request("GET", base + "/state")
        path = self.root / "interviews.db"
        for status in ("running", "recovery_required", "succeeded", "failed", "cancelled"):
            with self.subTest(status=status):
                # Each case starts queued. An explicit recovery now advances the revision.
                with closing(connect(path)) as db, db:
                    db.execute("UPDATE operation SET status='queued' WHERE id=?", (operation,))
                def transition_then_fail(*args, **kwargs):
                    with closing(connect(path)) as db, db:
                        db.execute("UPDATE operation SET status=?,error_code=?,updated_at=? WHERE id=?",
                                   (status, "EXISTING_CODE", "2026-12-05T00:00:00+00:00", operation))
                    raise RuntimeError("synthetic late failure")

                with self.assertLogs("app", level="WARNING") as logs, patch(
                    "app.workflow.interview.resume_interview", side_effect=transition_then_fail,
                ):
                    self.request("POST", base + "/resume", key="resume", status=202,
                                 body={"operation_id": operation, "expected_revision": before["revision"]})
                with closing(connect(path, readonly=True)) as db:
                    saved = db.execute("SELECT status,error_code,updated_at FROM operation WHERE id=?",
                                       (operation,)).fetchone()
                self.assertEqual(tuple(saved), (status, "EXISTING_CODE", "2026-12-05T00:00:00+00:00"))
                self.assertEqual(self.request("GET", base + "/state")["revision"], before["revision"])
                self.assertEqual(logs.records[0].fields["status"], "unchanged")

    def test_failure_write_rolls_back_and_allows_explicit_resume(self):
        session, revision, _ = self.configured()
        base = f"/sessions/{session}"
        with patch.object(Workspace, "process"):
            receipt = self.request("POST", base + "/start", key="start", status=202,
                                   body={"expected_revision": revision})
        operation = receipt["operation_id"]
        before = self.request("GET", base + "/state")
        path = self.root / "interviews.db"
        with closing(connect(path)) as db, db:
            db.execute("""CREATE TRIGGER fail_revision BEFORE UPDATE OF revision ON interview_session
                          BEGIN SELECT RAISE(ABORT,'STORAGE_EXCEPTION_PRIVATE'); END""")
        body = {"operation_id": operation, "expected_revision": before["revision"]}
        with self.assertLogs("app", level="WARNING") as logs, patch(
            "app.workflow.interview.resume_interview", side_effect=RuntimeError("WORKER_EXCEPTION_PRIVATE"),
        ):
            self.request("POST", base + "/resume", key="resume", status=202, body=body)
        self.assertEqual(self.request("GET", base + "/state"), before)
        record, = logs.records
        self.assertEqual(record.fields["status"], "write_failed")
        self.assertEqual(record.fields["operation_id"], operation)
        self.assertNotIn("EXCEPTION_PRIVATE", JsonFormatter().format(record))

        with closing(connect(path)) as db, db:
            db.execute("DROP TRIGGER fail_revision")
        self.request("POST", base + "/resume", key="resume-again", status=202, body=body)
        recovered = self.request("GET", base + "/state")
        self.assertEqual(recovered["operation"]["status"], "succeeded")
        self.assertIsNotNone(recovered["current"]["question"])

    def test_saved_answer_survives_process_restart_and_text_mode_has_no_score(self):
        session, revision, _ = self.configured(source="text")
        base = f"/sessions/{session}"
        self.request("POST", base + "/start", key="start", body={"expected_revision": revision}, status=202)
        state = self.request("GET", base + "/state")
        turn = state["current"]
        with patch.object(Workspace, "process"):
            saved = self.request("POST", f"/turns/{turn['turn_id']}/answer", key="answer",
                                 body={"exchange_id": turn["exchange_id"], "expected_revision": state["revision"],
                                       "answer": "只有一份持久化回答"}, status=202)
        self.client = self.new_client()
        state = self.request("GET", base + "/state")
        self.assertEqual(state["current"]["answer"], "只有一份持久化回答")
        self.request("POST", base + "/resume", key="resume", body={"expected_revision": state["revision"],
                     "operation_id": saved["operation_id"]}, status=202)
        state = self.request("GET", base + "/state")
        self.request("POST", base + "/abort", key="abort", body={"expected_revision": state["revision"],
                     "reason": "user_cancel"}, status=202)
        report = self.request("GET", base + "/report")
        self.assertEqual((report["kind"], report["knowledge_score"], report["counts"]["answered"]), ("summary", None, 1))

    def test_error_responses_hide_invalid_body_and_reject_other_origins(self):
        response = self.client.post("/api/v1/drafts/preview", json={"source": "PRIVATE_MARKER"},
                                    headers={"Idempotency-Key": "key"})
        self.assertEqual(response.status_code, 422)
        self.assertNotIn("PRIVATE_MARKER", response.text)
        response = self.client.post("/api/v1/drafts/preview", json={"source": "example"},
                                    headers={"Idempotency-Key": "key", "Origin": "https://other.invalid"})
        self.assertEqual(response.status_code, 403)

    def test_page_guards_history_clone_and_markdown(self):
        self.assertIn("练习记录", self.client.get("/").text)
        self.assertIn("准备材料", self.client.get("/new").text)
        session, revision, _ = self.configured()
        base = f"/sessions/{session}"
        guard = self.client.get("/interview", params={"s": session}, follow_redirects=False)
        self.assertEqual((guard.status_code, guard.headers["location"]), (303, f"/planning?s={session}"))
        self.request("POST", base + "/start", key="start", body={"expected_revision": revision}, status=202)
        state = self.request("GET", base + "/state")
        turn = state["current"]
        self.request("POST", f"/turns/{turn['turn_id']}/answer", key="answer",
                     body={"exchange_id": turn["exchange_id"], "expected_revision": state["revision"], "answer": "<b>记录证据</b>"},
                     status=202)
        state = self.request("GET", base + "/state")
        self.request("POST", base + "/abort", key="abort", body={"expected_revision": state["revision"],
                     "reason": "user_cancel"}, status=202)
        saved = self.request("GET", base + "/report")
        exported = self.client.get(f"/api/v1/reports/{saved['id']}/export")
        self.assertEqual(exported.status_code, 200)
        self.assertIn("attachment", exported.headers["content-disposition"])
        self.assertNotIn("<b>记录证据</b>", exported.text)
        self.assertIn("记录证据", exported.text)
        first = self.request("POST", base + "/clone", key="clone", status=201)
        same = self.request("POST", base + "/clone", key="clone", status=201)
        self.assertEqual(first, same)
        self.assertNotEqual(first["session_id"], session)
        clone = self.request("GET", f"/sessions/{first['session_id']}/state")
        self.assertEqual((clone["phase"], clone["plan_version"], clone["progress"]["answered"]), ("PLANNING", 0, 0))
        first_page = self.request("GET", "/sessions?limit=1")
        older = self.request("GET", f"/sessions?limit=1&cursor={first_page['next_cursor']}")
        self.assertNotEqual(first_page["sessions"][0]["id"], older["sessions"][0]["id"])
        self.assertNotIn("记录证据", str(first_page) + str(older))

    def test_failed_deletion_can_resume_across_app_restart_and_purges_backups(self):
        with patch("app.db.business.MIGRATIONS", MIGRATIONS[:6]):
            session, revision, _ = self.configured()
        base = f"/sessions/{session}"
        self.assertEqual(self.request("DELETE", base, key="premature", body={"expected_revision": revision},
                                      status=409)["code"], "ILLEGAL_ACTION")
        self.request("POST", base + "/abort", key="abort", body={"expected_revision": revision, "reason": "user_cancel"}, status=202)
        state = self.request("GET", base + "/state")
        report = self.request("GET", base + "/report")
        with closing(connect(self.settings.observe_db)) as store, store:
            store.execute("CREATE TABLE trace (id TEXT, session_id TEXT)")
            store.execute("CREATE TABLE span (trace_id TEXT)")
            store.executemany("INSERT INTO trace VALUES (?,?)", [("ours", session), ("other", "other-session")])
            store.executemany("INSERT INTO span VALUES (?)", [("ours",), ("other",)])
        with patch("app.web.library._purge_backups", side_effect=PermissionError("synthetic failure")):
            job = self.request("DELETE", base, key="delete", body={"expected_revision": state["revision"]}, status=202)
        self.assertEqual(self.request("GET", f"/deletions/{job['job_id']}")["status"], "failed")
        self.assertEqual(self.request("GET", base + "/state", status=404)["code"], "RESOURCE_NOT_FOUND")
        self.assertEqual(self.request("GET", f"/reports/{report['id']}/export", status=404)["code"], "RESOURCE_NOT_FOUND")
        self.assertTrue(list(self.root.glob("interviews.before-007-*.db")))
        self.client = self.new_client()
        self.request("POST", f"/deletions/{job['job_id']}/retry", key="retry", status=202)
        self.assertEqual(self.request("GET", f"/deletions/{job['job_id']}")["status"], "completed")
        self.assertFalse(list(self.root.glob("interviews.before-*.db")))
        with closing(connect(self.root / "interviews.checkpoints.db", readonly=True)) as store:
            for table in ("checkpoints", "writes"):
                self.assertEqual(store.execute(f"SELECT count(*) FROM {table}").fetchone()[0], 0)
            self.assertEqual(store.execute("SELECT count(*) FROM deleted_thread").fetchone()[0], 1)
        with closing(connect(self.settings.observe_db, readonly=True)) as store:
            self.assertEqual([row[0] for row in store.execute("SELECT id FROM trace")], ["other"])
        with closing(connect(self.root / "interviews.db", readonly=True)) as store:
            self.assertEqual(store.execute("SELECT count(*) FROM interview_session").fetchone()[0], 0)
            self.assertEqual(store.execute("SELECT count(*) FROM operation").fetchone()[0], 0)
        self.assertEqual(self.client.delete("/api/v1" + base, headers={"Idempotency-Key": "repeat"}).status_code, 204)
