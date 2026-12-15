# AI 模拟面试系统

面向 AI 应用 / Agent 初级岗位求职者的模拟面试项目，目标是根据岗位与个人材料提问、针对回答追问，并生成有证据的分类反馈。首版采用本地浏览器文字界面。
这是个人学习与求职展示项目。本机浏览器工作台可上传文本型 PDF/DOCX、粘贴或填写材料，再配置计划、答题、查历史和下载报告。示例使用固定评分，个人材料模式保存问答供复盘。完整首版进度见[当前交接](docs/项目设计/记录/交接文档.md)。

M5 已交付本机演示和验收证据。真实 DeepSeek 的追问和评分未通过冻结质量门槛，实验接线默认关闭。[五分钟演示与面试讲解](docs/项目设计/记录/阶段审阅-M5验收与演示.md)

> 当前设计：[设计总入口](docs/项目设计/README.md) · [当前交接](docs/项目设计/记录/交接文档.md)
> 过程证据：[开发日志](docs/项目设计/记录/开发日志.md) · [问题记录](docs/项目设计/记录/问题记录.md) · [实验记录](docs/项目设计/记录/实验记录.md)
> 后续方向：[演进路线](docs/项目设计/06-后续演进路线.md)；历史问题：[旧问题记录](docs/问题记录.md)
> 原型：`demo/overview.html` 与 `demo/index.html`，含模拟数据与旧业务规则，不能当作当前功能已实现的证明。

---

## 当前进度

| 阶段 | 内容 | 状态 |
|---|---|---|
| P0 基础 | 配置 / 元数据日志 / 链路采集 / TraceLab Viewer | 本机合成回归已验证，本批版本记录见 Git 历史 |
| M0 / X02 | LangGraph 暂停、跨进程恢复与业务写入去重 | [独立实验](docs/项目设计/记录/阶段审阅-LangGraph恢复实验.md)已完成并获审阅通过；版本记录见 Git 历史，未接入正式业务 |
| M0 / X03–X04 试测 | DeepSeek Flash 合成样本、响应校验与预算账本 | [真实试测](docs/项目设计/记录/阶段审阅-模型试测.md)六项一次通过，已获用户审批 |
| M1 第一批 | 10 道可溯源种子题、SQLite 导入和候选筛选 | [首批题库](docs/项目设计/记录/阶段审阅-M1题库基础.md)已获审批并启用 |
| M1 第二批 | SQLite 筛选后用 FAISS 排序、索引版本校验 | [本地检索](docs/项目设计/记录/阶段审阅-M1向量检索.md)已完成命令行验证并通过审阅 |
| M1 第三批 | 纯文本预览、人工确认画像、会话材料快照 | [材料确认](docs/项目设计/记录/阶段审阅-M1材料确认.md)已完成本地验证并通过审阅 |
| M1 第四批 | 维度与证据校验、确定性评分聚合 | [评分汇总](docs/项目设计/记录/阶段审阅-M1评分聚合.md)已通过合成样本验收和作者审阅 |
| M2 第一批 | 会话计划生成、查看和开始前重建 | [会话规划](docs/项目设计/记录/阶段审阅-M2会话规划.md)已完成本地验证并通过审阅 |
| M2 第二批 | 开始面试、保存首题和评分依据、按 ID 读取进度 | [首题准备](docs/项目设计/记录/阶段审阅-M2首题准备.md)已完成本地验证并通过审阅 |
| M2 第三批 | 保存首答、同轮防重、跨进程读取 | [首答保存](docs/项目设计/记录/阶段审阅-M2首答保存.md)已完成本地验证并通过审阅 |
| M2 第四批 | 校验追问建议、发布追问、最多两轮后留待评分 | [追问决策](docs/项目设计/记录/阶段审阅-M2追问决策.md)已用本地样例验证并通过审阅 |
| M2 第五批 | 校验单题评分、保存分数与证据、收尾本题 | [单题评分](docs/项目设计/记录/阶段审阅-M2单题评分.md)已用本地样例验证并通过审阅 |
| M2 第六批 | 按冻结计划推进下一题、结场与进度计数 | [会话推进](docs/项目设计/记录/阶段审阅-M2会话推进.md)已完成本地验证并通过审阅 |
| M2 第七批 | 结场模板报告、分类均分、证据复盘和版本读取 | [整场报告](docs/项目设计/记录/阶段审阅-M2整场报告.md)已完成合成本地验证并通过审阅 |
| M2 第八批 | 主动结束、保留提交、阻止迟到操作与部分报告 | [主动结束](docs/项目设计/记录/阶段审阅-M2主动结束.md)已完成本地验证并通过审阅 |
| M2 第九批 | 跳过当前题、保留已交答案、按原计划继续 | [跳过当前题](docs/项目设计/记录/阶段审阅-M2跳过当前题.md)已完成本地验证并通过审阅 |
| M2 第十批 | 统一继续入口，按已保存步骤恢复 | [继续面试](docs/项目设计/记录/阶段审阅-M2继续面试.md)已完成本地验证并通过审阅 |
| M2 第十一批 | 会话预算预留、调用拦截与用量结算 | [会话预算](docs/项目设计/记录/阶段审阅-M2会话预算.md)已完成本地验证并通过审阅 |
| M2 第十二批 | DeepSeek 结构化请求、输出上限与用量解析 | [模型适配](docs/项目设计/记录/阶段审阅-M2模型适配.md)离线验证并通过审阅 |
| M2 第十三批 | 本地向量检索接入正式知识题规划 | [交接](docs/项目设计/记录/交接文档.md)记录 FAISS 路径和 SQLite 回退 |
| M2 第十四批 | 知识专项与混合面试、项目题依据、预算收尾 | [M2 闭环验收](docs/项目设计/记录/阶段审阅-M2闭环验收.md)提供离线命令行演示 |
| M3 | 五页浏览器工作台、刷新继续、历史、导出与删除 | [M3 闭环验收](docs/项目设计/记录/阶段审阅-M3浏览器闭环.md)提供 Edge 实测及复现说明 |
| v2.0 设计 | 五批决策、业务与接口规范、评测计划、记录体系 | 文档已整合；不是产品发布 |
| M0–M5 | 现状核对 → 小型 CLI 闭环 → 本地 Web → 材料与题库 → 验收交付 | 本机版已交付，真实模型未达发布门槛 |
| M5 后续 | TraceLab、校准、独立验收、题库工具、RAG 首题试点、恢复与补评 | [本次开发报告](docs/项目设计/记录/阶段汇报-M5后续开发.md) |

阶段顺序和验收条件见[评测与交付计划](docs/项目设计/05-评测与交付计划.md)。实验工作台已有真实模型历史试测。[追问与个人贡献评分对照](docs/项目设计/记录/阶段汇报-追问与评分校准.md)已使用合成问答进行真实付费复验。完整发布仍需独立验收。

## 环境

- 本轮实际环境：Windows x64、Python **3.12.14**；虚拟环境目录 `.venv/`。
- P0 版本快照：[requirements-p0.lock.txt](requirements-p0.lock.txt)。M1 第二批在全新环境中与检索依赖一起安装并通过回归。

```powershell
# 新电脑：先安装 Python 3.12，在项目根目录创建环境。
# 已有 .venv 时直接使用，不重复创建。
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-p0.lock.txt -r requirements-langgraph-experiment.lock.txt -r requirements-web.txt
```

仓库依赖按用途选择：

| 文件 | 用途 | 何时需要 |
|---|---|---|
| `requirements.txt` | fastapi / uvicorn / pydantic / Web 依赖 | 基础 Web 环境 |
| `requirements-web.txt` | Jinja2 / MarkupSafe / pypdf / defusedxml 固定版本 | 浏览器模板与文档解析 |
| `requirements-langgraph-experiment.lock.txt` | LangGraph 等锁定版本 | 运行正式面试步骤 |
| `requirements-llm.txt` | LangChain 等前期候选依赖 | 模型实验按对应阶段文档安装 |
| `requirements-embed.txt` | FAISS / FastEmbed / ONNX Runtime | 运行本地题库检索，与 P0 依赖一同安装 |
| `requirements-voice.txt` | edge-tts / faster-whisper | 后续语音方向，非首版必需 |

## 跑起来

本机面试用以下命令，从首页选择「使用示例」可以直接体验完整流程。本地向量排序需要另行准备已有 M1 模型和索引。

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

[打开本机面试工作台](http://127.0.0.1:8000/) · [打开本机观测台](http://127.0.0.1:8000/observe)

### 扫描及混合 PDF

安装 requirements-web.txt 后，在工作台选择上传文件。文件上限 5 MiB，PDF 最多 20 页，提取文本最多 16000 字。先在本地读取，每页至少有一个字母、数字或汉字才算有文字层。只有页码或少量文字的图片页可能仍需人工核对。缺字页也可能是真空白页，可先删页或改为粘贴文本。

启用下方云端配置后，缺字时可以单独同意 [DeepSeek OCR](https://api-docs.deepseek.com/guides/ocr/)。这会把**整份原始 PDF，包括个人信息**发送给服务商，按整份页数付费。取消后不发送。识别结果只补缺字页。请核对姓名、数字、版本、项目归属，确认后才进入规划。面试追问与点评仍需另外勾选。

OCR_DAILY_PAGES 默认 20，设置 0 可关闭。额度按数据目录、北京时间自然日单独管理，不消耗工作台对话额度，两项都从同一服务商账户扣款。ocr.db 只存请求键摘要、日期与预占页数。请求异常不会自动退回页数或重发，重新选择文件可能再次计费。题库资料筛选不会调用 OCR。

### 实验、恢复与补评

- 使用已配置 DeepSeek 的开发服务时，需要同时启用 LLM_WEB_ENABLED，并设置单题、会话、总额三层预算。密钥和额度只保留在本机。新建非示例会话，在材料确认时选择是否同意云端调用。未经同意的场次不会调模型。
- 首题试点还需选择 RAG 方向、勾选本地向量检索并生成计划。首题符合条件时可额外勾选生成和复核，最多增加两次调用。不可用时继续使用审核题。
- 服务中断后，同一数据目录下的工作台都退出再重新启动，未完成任务会等待确认。若上一次调用的用量未知，预占不会自动返还。独立核实后可用 `scripts/reconcile_usage.py` 核销。
- 已结束云端会话的报告中，可以对评分失败的题目单独补评。旧版按 `/api/v1/sessions/{id}/report?revision=1` 读取。补评成功后刷新会显示最新修订。
- 默认每小时及启动时检查 7 天留存周期。RETENTION_DAYS 可调为 1–365，范围限于诊断、已轮转日志和登记的迁移备份。业务历史可在工作台手动删除。

下列命令可生成独立的 P0 观测示例。

```powershell
# 在项目根目录执行；使用独立演示库，避免混入旧观测数据。
$env:PYTHONPATH = "src"
$env:OBSERVE_DB = "$PWD/data/p0-demo/observe.db"
$env:LOG_DIR = "$PWD/logs/p0-demo"
$env:OBSERVE_STORE_IO = "false"

# 生成三条模拟链路（不调用模型；重复运行会追加三条）
.\.venv\Scripts\python.exe scripts/demo_trace.py

# 在同一终端启动本机服务，Ctrl+C 停止。
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000

# 3) 打开观测台
#    http://127.0.0.1:8000/observe
```

全量回归先安装 `requirements-embed.txt`。从项目根目录运行 `.\.venv\Scripts\python.exe -X utf8 -m unittest discover -s tests -v`。测试使用临时数据库、合成内容和本机端口。

本地题库的模型下载、索引重建、查询和检索测试见[检索复现步骤](docs/项目设计/记录/阶段审阅-M1向量检索.md#怎样复现)。

### 题库筛选与扩充

在仓库根目录用项目 Python 执行 `scripts/curate_bank.py audit`。输出按题号提示复核风险。默认以 180 天作为复核提醒，可在 `kb/curation.py` 调整。缺版本不会自动淘汰旧题。

1. 仅选可使用的公开技术资料。运行 `scripts/curate_bank.py extract 资料.pdf data/index/leads.json`，提取文本页里以问号结束的片段，保留页码与文件指纹。私人简历、岗位材料不进此流程。隐私过滤只覆盖常见格式，仍需检查。扫描件、跨行或没有问号的内容需人工整理。
2. 对照官方文档或论文确认版本和答案。用现有种子的单题格式填写本地审核 JSON 的 `draft`（status 为 draft，分配新题号和向量编号）。`sources` 仅填新增来源，标明 source_version 和 checked_at。另填 reviewer、rationale（保留原资料指纹及页码）、source_checked、rubric_checked、privacy_checked，后三个是独立的布尔确认。
3. 运行 `scripts/curate_bank.py promote 审核.json data/index/new-bank.json`。撤题用 `scripts/curate_bank.py retire 题号 data/index/new-bank.json`。输出文件必须不存在。检查差异后再更新种子并重建索引。审核原件保留在本地。脚本检查重复、日期、版本、矛盾要点和必填字段，技术结论由审核人核实。

默认题库共 60 题，Agent、RAG 和 Python 后端各 20 题，每个方向分基础、应用各 10 题。知识专项支持单方向选 8 题。首次规划会同步内置题库。已有向量索引请按下方步骤重新导入并重建，否则会回退到 SQLite。见[题库审核和新旧排序对比](docs/项目设计/记录/阶段汇报-题库60与检索优化.md)。

可选扩展包含 [LangGraph 子图](https://docs.langchain.com/oss/python/langgraph/use-subgraphs)、[FAISS 自定义编号](https://github.com/facebookresearch/faiss/wiki/Pre--and-post-processing) 和 [SQLite 外键](https://www.sqlite.org/foreignkeys.html) 各一题。停止工作台，在完成默认种子导入后运行 `python scripts/question_bank.py --db data/question_bank.db import --seed data/seeds/knowledge_extension.json`，再重建向量索引。含扩展的 63 题和默认 60 题的检索实验需分开统计。复现实验可以另选空目录。

普通和实验工作台都从各自的 `DATA_DIR` 读取题库及索引。默认目录是仓库的 `data`。模型已准备好时，先停止使用目标目录的工作台，使用装有 `requirements-embed.txt` 的 Python 执行以下两条命令。自定义过 `DATA_DIR` 的实例请将第一行改成该实例的实际路径。

```powershell
$workbenchData = Resolve-Path '.\data'
.\.venv\Scripts\python.exe -X utf8 scripts/question_bank.py --db "$workbenchData/question_bank.db" import
.\.venv\Scripts\python.exe -X utf8 scripts/question_search.py --db "$workbenchData/question_bank.db" --model-dir "$workbenchData/index/bge-small-zh-v1.5" --index-dir "$workbenchData/index/questions" rebuild
```

重新启动后，在面试规划页勾选「用本地向量检索排序」并生成计划。成功时显示「已使用本地向量检索排序」。索引缺失或与题库修订不匹配时，页面说明原因并使用审核题库顺序；刷新后可以查看本次计划实际使用的方式。

材料和检索调试集见 [M4 验收说明](docs/项目设计/记录/阶段审阅-M4首版补齐.md)。真实问答试测及保留结果见 [M5 验收](docs/项目设计/记录/阶段审阅-M5验收与演示.md)。

已准备本地模型和索引时，可给 `scripts/interview_plan.py build` 增加 `--vector`，使用确认后的 JD 和技能排序同方向、同难度的审核候选。索引或模型不可用时保留 SQLite 规划与回退原因。

材料确认可使用 `scripts/material_profile.py`，从本地表单或 UTF-8 文本进入预览，确认后可重新读取会话快照。操作示例和合成验证见[材料确认复现步骤](docs/项目设计/记录/阶段审阅-M1材料确认.md#怎样复现)。

已确认材料的会话可用 `scripts/interview_plan.py` 生成和查看计划。复现方法见[会话规划审阅单](docs/项目设计/记录/阶段审阅-M2会话规划.md#怎样复现)。

计划生成后可用 `scripts/interview.py start` 准备首道审核原题，用 `state` 读取已保存进度。环境和命令见[首题准备复现步骤](docs/项目设计/记录/阶段审阅-M2首题准备.md#怎样复现)。

拿到正式题面后，可用 `scripts/interview.py answer` 提交 UTF-8 文本，再用 `state` 读回已提交答案和待处理操作。[首答复现步骤](docs/项目设计/记录/阶段审阅-M2首答保存.md#怎样复现)

已保存的回答可用 `scripts/interview.py process-answer` 加本地样例验收追问分支和两轮上限。[追问复现步骤](docs/项目设计/记录/阶段审阅-M2追问决策.md#怎样复现)

待评分的题可用 `scripts/interview.py score-answer` 验证评分样例与结果落库。面试中 `state` 展示评分状态。[单题评分复现步骤](docs/项目设计/记录/阶段审阅-M2单题评分.md#怎样复现)

已答题收尾后可用 `scripts/interview.py advance` 按原计划准备下一题，用 `state` 查看题号与整场进度。[会话推进复现步骤](docs/项目设计/记录/阶段审阅-M2会话推进.md#怎样复现)

会话结束后用 `scripts/interview.py generate-report <session_id>` 保存整场模板报告，再用 `report <session_id> --revision 1` 读回同一版本。[整场报告复现步骤](docs/项目设计/记录/阶段审阅-M2整场报告.md#怎样复现)

提前结束用 `scripts/interview.py abort` 保存结束状态并收尾。中断后可凭 `state` 里的操作 ID 执行 `resume-finalize`，继续评分或保存部分报告。[主动结束复现步骤](docs/项目设计/记录/阶段审阅-M2主动结束.md#怎样复现)

跳过整题用 `scripts/interview.py skip <session_id> <turn_id>`，会保留已提交的答案，并准备下一道题。若下一题准备中断，用 `resume-skip` 继续原操作。[跳过当前题复现步骤](docs/项目设计/记录/阶段审阅-M2跳过当前题.md#怎样复现)

程序重新打开后，用 `scripts/interview.py state <session_id>` 查看是否有待继续的步骤，再用 `resume <session_id>` 明确继续。若题面已经保存，`resume` 直接返回原题与进度。[继续面试复现步骤](docs/项目设计/记录/阶段审阅-M2继续面试.md#怎样复现)

用 `configure-budget` 为合成会话配置费用上限和收尾预留，用 `budget-status` 查看账本。模型调用入口本批以合成传输验证。[会话预算复现步骤](docs/项目设计/记录/阶段审阅-M2会话预算.md#怎样复现)

用 `scripts/m2_demo.py` 一次运行四种离线场景。演示会走业务节点和预算网关，打印知识专项、混合面试、预算拦截与供应商故障的合成验收结果。[M2 演示步骤](docs/项目设计/记录/阶段审阅-M2闭环验收.md#怎样复现)

## 目录

```
src/app/
├── main.py                     # FastAPI 入口（配置→日志→采集→路由）
├── config.py                   # pydantic-settings 读 .env
├── core/
│   ├── context.py              # trace_id / span_id / session_id 上下文变量
│   ├── logging_setup.py        # JSON 日志 + 控制台彩色 + PII 打码
│   └── tracing.py              # start_trace() / span() 上下文管理器
└── observability/
    ├── store.py                # SQLite 两表 + 后台线程批量写盘
    └── viewer/routes.py        # /observe 列表页与详情页
scripts/demo_trace.py           # 生成模拟链路
```

## TraceLab 是什么

自建的本地链路观测台，用于查看 trace 和 span。它只描述本地观测存储；业务使用云端模型时，仍可能外发材料并产生调用费用。

- 每条工作台链路对应一次后台操作，编号是 t_ 加操作 ID。在 /observe 按会话编号筛选，回答链路可展开追问决策、顺接评分和每次 DeepSeek 请求。请求节点记录传输结果，父步骤反映业务校验结果。重试仍计入总 token，未知用量以预算账本为准。
- 排查追问时，在 `web.answer` 下展开 `decide_follow_up`。例如 `probe.reject.1.evidence_refs.quote` 和 `PROBE_EVIDENCE_NOT_FOUND` 表示第一次返回的引文无法在指定回答中定位。这个节点只标记校验失败，不产生模型调用。若第二次通过，父步骤仍可成功。[诊断字段与边界](docs/项目设计/04-数据与接口契约.md#追问失败诊断)
- 页面提供 span 树 + 瀑布图，横向位置是相对时间，长度是耗时
- 当前只写入元数据，输入输出为空，原始异常转为安全错误码；`OBSERVE_STORE_IO=true` 会拒绝启动。字段白名单见 `src/app/core/telemetry.py`，调用方不得把用户内容填入事件名或元数据标签。
- 单次模型请求详情展示已知的输入和输出 token。旧 span 缺用量时不反推。历史正文在读取时隐藏，默认留存期内的历史内容可随会话删除。
- 工作流将 ID 和控制代次等引用存入独立的 SQLite 检查点。恢复优先核对已提交的业务步骤，删除时清理对应检查点。

## 日志

- 控制台：`21:19:04 INFO [facd9402] trace.end duration_ms=761`
- 落盘：`logs/app.jsonl`，单行 JSON，可 grep、可入库
- 普通日志只接受白名单元数据；原始异常消息和 traceback 不落盘。外部日志消息被替换为 `external.log`，调试信息减少是当前最小化策略的代价。
