# Changelog

格式基于 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)，本项目遵循 [Semantic Versioning](https://semver.org/lang/zh-CN/)。

## [Unreleased]

### 新增

- **评测闭环 `morainet/eval/`** —— 一个测「运行时」而不是测「模型」的闭环：15 个任务覆盖工具派发 / 多调用 / 未知工具 / 异常根因 / 缓存复用 / 审批拦截 / max_steps / token 预算 / 连续失败 / 记忆注入 / RAG 召回 / 流式 / 断点恢复 / DAG 分层 / 子 Agent 委托。
  - `EvalTask` + 声明式 `Check`（`answer_contains` / `tool_sequence` / `step_count` / `prompt_contains` / `cached_steps` …），判断依据是**结果、步骤与真实提示词**，不靠模型自评。
  - `EvalRunner` 支持 `repeat` / 按时间封顶（`deadline`）/ 单任务超时 / 每任务新建 provider；`RecordingProvider` 捕获每一轮提示词，用于断言记忆注入顺序。
  - `EvalReport` 输出 JSON + Markdown（每任务通过率、p50/p95、标签维度、flaky 列表、失败聚合），并追加 `history.jsonl` 作为趋势序列。
  - CLI：`morainet eval run|list`，支持 `--repeat` / `--minutes` / `--tag` / `--task` / `--provider` / `--checkpoint-every`（整夜跑时每 N 轮落盘，进程被杀也不丢证据）。
  - `--provider` 可从 `scripted` 切到 `ollama:` / `openai:` / `claude:` / `gemini:` 等，同一套任务即变能力探针。
  - **scripted-only 语义**：`limits/max-steps` / `limits/consecutive-errors` 要求模型无限循环，真模型做不到，接真模型时标为 `scripted_only` 并**跳过**而不是判红。报告把跳过项单列，并从通过率分母中剔除。
  - **`ScriptedPrefixProvider`（确定性脚手架 + 真模型）**：多数场景需要模型先「发出某个特定调用」（危险工具、未注册工具、一轮双调用）才能测到框架路径——全脚本会把真模型排除在外，全靠模型又会让断言漂移。该 provider 只钉住必须确定的那几轮，其余交给真模型。于是 13 个可执行任务里有 11 个真会打到后端（原先只有 5 个）。
  - **断言改为不变量**：`failed_steps_at_least` / `tool_sequence_prefix` / `cache_saves_repeats`。首次真模型跑暴露了「精确计数」的脆弱性——模型重试失败工具会产生 2 个失败步骤，而脚本只有 1 个；框架是对的，断言是错的。
  - 新增 `tests/test_eval.py`（17 项），其中 5 项是**反向对照**：故意写错断言、让构建抛错、让任务超时，验证闭环真的会红。
  - `scripts/overnight_eval.sh` + `examples/eval_quickstart.py` + `docs/eval-harness.md`。
- **`@tool` 装饰器补重载** —— 之前返回 `Any`，`mypy --strict` 会把每个被装饰函数判为 untyped；补 `@overload` 后 `@tool` 与 `@tool(dangerous=True)` 都有确切类型。
- **`CheckpointStore.list_trace_ids()`** —— 把「列举已存轨迹」提升为存储层的正式能力：`InMemory` / `File` / `SQLite` 均已实现，`Redis` / `PostgreSQL` 补齐 `limit` / `offset` 分页。基类默认实现抛 `NotImplementedError`，不支持列举的第三方存储可以显式拒绝而不是静默返回空列表。
- **`RunTrace.from_checkpoint()`** —— 从持久化 Checkpoint 还原出 `RunTrace`（工具步骤转 span，答案取最后一条 assistant 消息），使「断点数据」可直接进轨迹查看器 / 合并器。
- **顶层补导出核心模型** —— `Context` / `Role` / `Step` / `StepStatus` / `ToolCall` 之前只能从 `morainet.core` 拿到，而 `AgentResult.steps` 返回的正是 `Step`，用户写类型注解时被迫下钻子包；现与 `Agent` / `Message` / `Usage` 一起从顶层导出。
- **CLI `morainet trace export --from-store`** 真正可用 —— 原先是 `FIXME` 占位，现支持 `sqlite` / `file` / `redis` / `postgres` 四种存储，新增 `--limit`（`0` 表示全部），导出格式与 `trace merge` 兼容。

### 修复

- **文档分块与解析（覆盖率 76% → 99%）**：
  - **死循环**：`chunk_overlap >= chunk_size` 时固定切分的游标不再前进，`split()` 永不返回。默认重叠 200，所以 `DocumentLoader(chunk_size=150)` 这种「我要更小的块」的配置会**永久挂住**——没有报错、没有输出，只像任务卡死。现在构造期校验（`chunk_size > 0`、`0 <= overlap < chunk_size`、`mode` 白名单），并且 `_split_fixed` 内部兜底 `step = max(1, ...)`，即使有人事后改字段也不会挂。
  - **块超出上限**：递归模式会把重叠硬塞进已经填满的块，`chunk_size=1000` 时最多超出 200；`_recursive_split` 里还有一处把上一整块贴到新块前面（`len(last) < overlap` 时取到的是整块）。现在尺寸上限优先，装不下就放弃重叠。
  - **`.tsv` 用逗号分隔**：所有制表符分隔的文件被解析成一列，且不会报错。注册表改为存工厂函数，`.tsv` 用制表符。
  - **大写 `.PDF` / `.DOCX` 被拒**：`load_file` 用未小写的后缀判断「是否需要就地注册」，于是 `.PDF` 走到「没有注册解析器」。现在 `.pdf`/`.docx` 直接登记在注册表里（内部 import 仍是惰性的，缺依赖时报安装提示），后缀统一小写，删除那段无效的 try/except。
  - **CSV 静默丢列**：列宽按表头算，导出文件常见的「标题行 1 列 + 数据 3 列」会让后两列被 `[:len(header)]` 截掉。改为按最宽行计算，并补 `utf-8-sig` 处理 BOM。
- `tests/test_document_parser.py` 扩充到 52 个用例：参数校验、不挂死、尺寸上限、内容不丢失（逐词核对）、CJK、BOM、CSV 参差行/标题行/截断、`.tsv`、大小写扩展名、注册工厂、**真实 PDF 文本提取**（手工构造带 xref 的最小 PDF）、**真实 docx 往返**、目录加载与知识库入库计数。

### 修复

- **`AgentCluster` 四个缺陷（覆盖率 70% → 98%）**，集群成员关系此前基本不成立：
  - **节点不把自己算作成员**：环里始终包含自己，但 `_members` 里没有自己，于是「哈希到自己」的会话 `route_session()` 返回 `None`、`acquire_session()` 永远拿不到槽位。开箱即用的分布式会话路由，有 1/N 的会话在本地不可用。
  - **心跳只 publish、不落库**：`_rebuild_from_redis()` 读 `morainet:cluster:member:*`，但**没有任何代码写这些 key**。结果新加入的节点只能看到它之后加入的节点 —— 先启动的节点对它是不可见的，两个节点算出不同的环，同一个 trace 路由到不同机器（脑裂）。现在心跳同时 `SETEX` 成员 key（TTL 15s），新节点从 Redis 重建成员表；顺带把 `KEYS` 换成 `SCAN`。
  - **`MEMBER_TTL` 定义了却从没用**：没有失效检测，崩溃的节点永远停在 ONLINE、永远占着环里的位置，路由到它的会话无声失败。补上 `_reap_dead_members()`，由心跳循环定期清理并重建环、发出 `member_left` 事件。
  - **`leave()` 不等待被取消的任务**，且离开后仍留在自己的环里（`_rebuild_ring` 无条件塞入自己）。现在会 `await` 收尾、把自己从成员表和环里移除；`join()` 也会把状态恢复成 ONLINE，支持「离开—重新加入」。
  - 心跳循环原先 `except Exception: pass`，broker 挂掉时节点会静默停止心跳却仍自称在线；改为记日志。客户端也显式请求 `protocol=2`。
- 新增 `tests/test_cluster.py`（22 个用例）：用 `fakeredis` 让两个节点共享一个 broker，真实跑通加入、成员传播、环一致性、会话路由、容量限制、离开/重新加入、失效清理与重连。

### 修复

- **Mermaid 导出（76% → 98%）**，五处修正：
  - **执行状态着色从未生效**：`_trace_to_status_map` 按 `Span.name`（工具描述）归因，而正确字段是 `Span.node_id`；同时把所有 tool span 一律记成 `success`，忽略 `detail` 里记录的真实状态。现在按 `node_id` 归因、按状态着色、同一节点多个 span 取最差状态。
  - **缺 `mmdc` 时抛 `FileNotFoundError` 回溯**，而不是「装 mermaid-cli」的提示；`CalledProcessError` 也把 stderr 吞了。现在统一转成带安装提示 / stderr 尾部的 `MorainetError`，且无论成功失败都清理 `.mmd` 临时文件。
  - **输出目录不存在则直接失败**：三个导出器都补 `mkdir(parents=True)`。
  - **节点名带空格 / 点 / 连字符会生成非法 Mermaid**（`fetch data --> next` 解析直接报错）。新增 `morainet/workflow/mermaid.py` 负责 id 映射：安全名保持原样，不安全名生成 `id["原始名字"]`，并处理名字归一化后撞 id 的情况。`Workflow.to_mermaid()` 与交互式 HTML 共用同一套规则。
  - **导出 HTML 可被注入**：`title` 未转义直接进 `<title>`/`<h2>`；mermaid 源码未转义；内嵌 JSON 未处理 `</script`。现在分别做 HTML 转义与 `</` 转义。（原先对 mermaid 做的「反斜杠加倍」是在错误的层级转义，只会破坏含反斜杠的标签。）
  - 主题改为白名单校验，非法主题在写文件之前就报错。
- 更新两个旧测试：它们断言的是**错误行为**（按 `span.name` 归因），因此一直「通过」—— 测试与 bug 意见一致，bug 就活了下来。

### 修复

- **`RedisCheckpointStore` 真正跑过一遍**（此前只用「随实现而写」的假对象测过）：
  - `list_trace_ids` 用 `KEYS` 遍历键空间 —— 它会**阻塞整个 Redis 实例**，共享实例上会让其他客户端停顿。改用 `SCAN` 增量遍历；分页仍对全量 id 排序后切片（先按 `limit` 截断再排序会导致翻页错乱）。
  - 显式请求 `protocol=2`：redis-py 5+ 默认 RESP3，对不支持 `HELLO` 的服务端（Redis 6 及更早，典型是 Windows 构建）**每条命令都打印一条弃用警告**。RESP2 到处都支持，直接指定而不是回退。
- **四个「缺依赖」测试改写成确定性模拟**：其中两个（`RedisBackend` / `HeartbeatCheckpointStore`）根本没有 monkeypatch，只因为当时没装 `redis` 才通过 —— 一旦把 `redis` 装进 dev extras 立刻变红；另两个是「装了就直接 skip」，恰好在最该验证的时候消失。统一改成 `monkeypatch.setitem(sys.modules, "redis", None)`，安装与否都验证安装提示。
- 新增 `tests/test_redis_checkpoint_semantics.py`（13 个用例 + 1 个 live）：用 `fakeredis` 跑真实命令语义（SCAN 游标、TTL、glob 匹配），并断言构造时请求了 RESP2。CI 新增 `live-redis` 任务，起一个真实 `redis:7` 容器跑 `-m live`。

### 修复

- **`scripts/` 运维脚本补测试与加固**（此前只有 lint，逻辑无断言）：
  - `overnight_eval.sh`：小时数原先直接插进 awk 程序 —— `1; system(...)` 是可执行的，`abc` 会静默变成 0 分钟的「成功」运行。现在先校验 `^[0-9]+([.][0-9]+)?$`，再用 `awk -v` 传值，0 分钟直接报错退出（退出码 2，且在任何副作用之前）。
  - `sync_wiki.sh`：`cp "$SRC"/*.md` 在没有页面时会把通配符原样传给 `cp`，报一个看不懂的错；现在先检查再复制。`git push` 改为 `-u origin HEAD`，克隆空 wiki 时没有追踪分支也推得上去。**修掉一个会骗人的行为**：`trap 'rm -rf "$TMP"'` 的清理失败会覆盖退出码 —— 同步成功、删除失败时调用方看到的是失败。
  - `soak_probe.py`：把增长率计算从打印里抽成 `growth()`，并明确「从第二次采样开始算」（第一次是预热，从它算会把启动成本报成泄漏）。
- 新增 `tests/test_scripts.py`（21 个用例）。shell 脚本是真跑的：`sync_wiki.sh` 对着本地裸仓库验证「页面落地 / 二次运行无变更 / 缺目录 / 无页面」；`overnight_eval.sh` 用一个假解释器记录 argv，验证小时→分钟换算、provider 透传与非法入参。

### 修复

- **示例与 `deployment/` 从「没人扫」到「进 CI」**：这些目录不在 lint / bandit / 测试范围内，于是最容易被读者照抄的代码成了唯一没人检查的代码。本次把它们纳入 `ruff`、`bandit`，并在 CI 加了一步「逐个跑一遍示例」（24 个示例共 36 秒）。清理后立刻暴露出 5 个真问题：
  - `enterprise_code_assistant` / `enterprise_cross_dept_pipeline` / `enterprise_ops_agent` 都在 `async def main()` 里调用同步包装 `pipe.run()` / `agent.resume()` / `wf.run()`，运行时抛 `asyncio.run() cannot be called from a running event loop` —— 三个示例此前**根本跑不起来**。
  - `enterprise_ops_agent` 读取 `ops.agent._steps`，该私有属性早已不存在（`AttributeError`）。
  - `plugins_mcp_retry` 的自定义 provider 少写 `response_format` 参数，套上 `RetryProvider` 即崩。
  - `examples/debug_panel_demo.py` 的 calculator 工具直接 `eval(expression)`，而参数来自模型 —— 这就是把 RCE 包装成工具；改为 `ast` 白名单求值（只允许数字常量与算术运算符）。
  - `deployment/*` 默认绑定 `0.0.0.0` 暴露到局域网，改为默认 `127.0.0.1`，需要时用 `HOST` 环境变量打开。
  - `examples/distributed_cluster.py` 的 `websockets.serve` 未持有 server 引用，可能被 GC 后静默停止服务。
- **新增 `Workflow.arun()`**：`Workflow.run()` 内部走 `asyncio.run`，在协程里调用必然报错，而此前只有同步入口。现补齐异步入口，并让示例使用它。
- **新增 `morainet/sync_bridge.run_sync()`**：`Agent.run` / `Agent.resume` / 各多智能体拓扑的 `.run()` / `Workflow.run` 全部改走它。误在事件循环内调用时，从「asyncio 的通用 RuntimeError + 一条『协程未 await』的警告」变成一句话：`Agent.run() was called from a running event loop; use 'await agent.arun(...)' instead`。该函数接收工厂而非协程，避免被拒绝时创建出无人 await 的对象。

### 安全

- **队列载荷的反序列化收口**：分散式 DAG 通过 `cloudpickle` 把节点函数发给 worker，`pickle.loads` 直接还原等于「谁能写队列谁就能执行代码」。新增 `morainet/distributed/serialization.py`：
  - 受限 `Unpickler` 拒绝 `subprocess` / `ctypes` / `pty` / `runpy` / `multiprocessing` 等模块与 `os.system` / `builtins.eval` / `builtins.exec` / `builtins.open` 等全局量；
  - `MORAINET_DISTRIBUTED_STRICT=1` 可完全关闭代码载荷，只允许 worker 上已存在的可导入函数；
  - 模块文档写明剩余风险与部署要求（broker 访问等同于 worker 的 shell 权限），不做「沙箱」的虚假承诺。
- **SQL 标识符校验**：表名 / schema 名无法参数化，只能拼进语句。新增 `morainet/identifiers.py`，`PgVectorStore` 与 `PostgresCheckpointStore` 在构造时校验（并允许 `schema.table` 形式），所有 SQL 拼接统一走 `sql_with_identifier()`——非法名（`users; DROP TABLE ...`）直接拒绝。
- **MD5 标注非安全用途**：一致性哈希 / 特征哈希 / 文档 id 用 MD5 是合理的，补 `usedforsecurity=False` 让扫描器与读者都不必再猜。
- **`bandit` 接入 CI**（`bandit -r morainet -ll`），并加入 `dev` extras，防止这类问题回潮。
- 新增 `tests/test_security_guards.py`：注入型标识符被拒、合法标识符通过、`pickle.dumps(eval)` / `subprocess.Popen` 载荷被拒、strict 模式生效、lambda 仍可正常往返。

### 修复

- **Gemini 多模态适配器三处错误**：
  - `functionResponse.name` 填的是 **tool_call_id** 而不是函数名 —— Gemini 按名字匹配工具结果，填 id 等于把工具返回值挂空；
  - `fileData` 缺 `mimeType`，Gemini 要求二者成对出现；
  - 音频 / 附件在没有二进制载荷时被发成 `inlineData: {"data": ""}`（API 直接拒绝），同时 **音频转写文本被丢弃**。现改为降级成文本。
- **`_extract_text` 静默丢弃内容**：未知 part 类型与 `image_base64` 都不留痕迹，导致 Ollama / 通用适配器把「图存在」这件事整个丢掉。现在未知类型留 `[unsupported content part: …]`，base64 图片留 `[Image]`。
- **Ollama 适配器重复表达同一张图**：新增的占位符让「已原生携带的图」在正文里又多一个 `[Image]`，模型会看到两遍。改为每个图像要么进 `images`、要么留占位符，互斥。
- **调试面板路由三处**：
  - 静态文件用 `str.startswith` 做包含判断 —— `…/static` 是 `…/static_evil` 的字符串前缀，**兄弟目录可被读取**；改用 `Path.is_relative_to`；
  - 非 `GET` 请求落到读接口会返回 200 数据（POST /api/summary 正常返回统计），改为 405 + `Allow`；
  - `/api/events` 用无边界 `startswith`，`/api/eventsfoo` 也能命中，改为精确前缀。
- **评测捕获中止前的步骤**：`EvalOutcome.steps` 改为由 `_StepRecorder` hook 实时记录，而不是从 `AgentResult` 反推。真模型对失败工具会一直重试直到 `MaxStepsExceededError`，此时没有 `AgentResult`，旧实现看到空步骤列表就把正确的中止判成框架缺陷（长跑里 9 次假红）。
- **`FaissStore` 实际从未可用**（四个独立缺陷，全部由新的一致性测试暴露）：
  - `upsert` 用关键字参数调用 `index.add(embeddings=...)`，而 FAISS 只接受位置参数 → 每次写入都抛 `TypeError`；
  - `delete` 只在 meta 上打 `_deleted` 标记，`search` 不过滤 → 已删除文档仍然被检索出来；
  - 重索引后 `_ids` 与索引位置错位 → 搜索结果把文本配错（静默数据错乱）；
  - 持久化只写了索引、没存 id/文本映射 → 重新加载后搜索永远返回空。现改为保存 JSON sidecar 并在加载时重建索引。
  - 另：`faiss.write_index` 走 C++ `fopen`，**打不开含非 ASCII 字符的路径**（中文用户名即中招），改用 `serialize_index` + Python 写文件。
- **`QdrantStore.search` 无法工作**：`client.search()` 在 qdrant-client 1.10 已被移除，改为 `query_points()` 并保留旧客户端回退；`delete` 对不存在的 id 会返回 `True`（Qdrant 无论是否匹配都报 completed），改为先 `retrieve` 校验；补 `__len__` 与 `FaissStore` 对齐。
- 新增 `tests/test_vector_store_conformance.py`：同一份契约（写入 / 排序 / top_k / 空库 / 删除幂等 / 元数据 / 删除后索引对齐 / 持久化往返）跑遍 InMemory / FAISS / Qdrant(local) / Chroma，缺依赖的 pgvector 与 Milvus 则断言安装提示。`faiss-cpu` / `qdrant-client` 加入 `dev` extras，让 CI 真正执行而不是跳过。该模块覆盖率 30% → 62%（未覆盖部分是必须有真实 Postgres / Milvus 的路径）。
- **覆盖率门禁形同虚设**：`fail_under` 长期停在 `44`，而实测覆盖率已达 **87.9%**（v1.4 新模块补测后早已追平）。门禁上调到 `80`，真正起到拦截作用 —— 这是「44 → 55 → 70 阶梯回升」路线图的实际落点。
- **`mypy morainet` 报错**：`multimodal/provider_adapter.py:407` 一行上叠了两个 `# type: ignore`，新版 mypy 直接判为语法错误，CI 的类型检查步骤会红。已合并为一条。
- **顶层导出缺漏**：`SummarizingMemory` 与 `Tier` 列在 `morainet.__all__` 中却未在顶层导入，`from morainet import SummarizingMemory` 会抛 `ImportError`（README 已把它当特性宣传）。已补导入。
- **`list_trace_ids` 签名不一致**：Redis 版把 `pattern` 作为第一个位置参数，与 Postgres 的 `limit/offset` 冲突，调用方无法统一。`pattern` 改为 keyword-only，位置参数统一为 `limit, offset`。**破坏性变更**：`store.list_trace_ids("job_*")` 需改为 `store.list_trace_ids(pattern="job_*")`。
- **文档 API 误写**：`docs/api-reference.md` 中恢复示例用 `agent.resume(cp)`，在 async 上下文里会因事件循环已在运行而失败，改为 `agent.aresume(cp)`；同时修正 Checkpoint 存储参数名（`directory` / `path` / `redis_url`）。

### 测试

- 新增 `tests/test_public_api.py`：校验 `__all__` 中每个名字都可从顶层访问、无重复、无私有名、`import *` 不丢名、`__version__` 与 `pyproject.toml` 一致 —— 防止上述导出缺漏再次发生。
- 新增 `tests/test_checkpoint_listing.py`：三种本地存储的列举顺序 / 分页 / 覆盖写，以及基类的 `NotImplementedError` 契约。
- `tests/test_cli.py`：用真实 SQLite 存储替换 `--from-store` 的占位断言，覆盖导出内容、`--limit`、空库存、缺 `--store-path`。

## [1.4.0] - 2026-08-29

当前开发版本。版本号对齐到实际代码量级（多模态 / 分布式 / 工程治理等模块已落地）。

### 新增

- **Multimodal**（`morainet/multimodal/`）
  - 多模态内容模型：`TextPart` / `ImageUrlPart` / `ImageBase64Part` / `AudioPart` / `FilePart`
  - 内容工具：`content_to_str` / `content_has_text` / `content_has_images` / `split_text_and_images` / `content_to_openai_blocks` / `parse_multimodal_content` / `sanitize_content` / `source_to_part`
  - 多模态工具：`image_understand` / `describe_image` / `ocr` / `chart_parse` / `speech_to_text`
  - 多模态 RAG：`MultimodalDocument` / `MultimodalRetriever` / `MultimodalRAG` / `VisionReasoningChain` / `SimpleImageCaptioner` / `SimpleImageTextEncoder`
  - Provider 适配器：`MultimodalAdapter` / `register_adapter` / `get_adapter` / `default_adapter`
- **Distributed**（`morainet/distributed/`）
  - 任务队列：`Task` / `TaskResult` / `TaskBackend` / `RedisBackend` / `RabbitMQBackend` / `TaskProducer` / `TaskConsumer`
  - DAG 分布式调度：`DistributedScheduler` / `DistributedParallelScheduler` / `DistributedProgressScheduler` / `DistributedNodeExecutor` / `TaskEnvelope` / `TaskStatus`
  - 集群与分片：`AgentCluster` / `ClusterMember` / `EdgeNode` / `ConsistentHashRing` / `SessionShard` / `SessionShardRouter` / `cloud_or_edge`
  - 负载均衡：`Endpoint` / `RoundRobinBalancer` / `WeightedRoundRobinBalancer` / `HybridRouter` / `ProviderShard`
  - 分布式 Checkpoint：`ClusterCheckpointStore` / `HeartbeatCheckpointStore` / `DistributeCheckpointHook`
- **调试工具**
  - 本地调试面板：`morainet-debug`（`PanelStore` / `PanelHook` / `get_panel_store`）
  - Mermaid 导出：`export_mermaid_html` / `export_mermaid_svg` / `export_mermaid_png`
  - CLI：`morainet`（`morainet.cli.main`）
- 企业级示例、部署配置（`deployment/`）与 API 文档

## [1.3.0] - 2026-07

> 里程碑版本号，对应以下已落地的功能批次。

### 新增

- **Multi-agent 进阶**：A2A 协议（`A2AChannel` / `A2ABus`）、`TeamOrchestrator`、`GroupChat` / `Debate` / `DebateTeam` / `ReviewTeam` / `HierarchicalTeam` / `SharedMemoryPool`、`AgentFactory` / `AgentPool` / `AgentSandbox` 隔离
- **Memory 进阶**：`HierarchicalMemory`（分层长期记忆）、`TemporalMemory`（时间感知）
- **MCP 增强**：`MCPConnectionPool`、`MCPResourceCache`
- **Plugin 市场**：`PluginMarketplace`、`PluginManifest`、`RiskLevel`
- **Workflow 调度器**：`SerialScheduler` / `ParallelScheduler` / `ProgressScheduler` + `SchedulerRegistry` 可插拔

## [1.2.0] - 2026-06

### 新增

- **RAG 栈**：`RAGPipeline` / `KnowledgeBase` / `DocumentLoader` / `HybridRetriever` / `CrossEncoderReranker` / `LLMReranker`
- **向量库后端**：`QdrantStore` / `PgVectorStore` / `FaissStore` / `MilvusStore` + `create_vector_store` 工厂
- **推理增强**：`EnhancedReActStrategy` / `PlanSolveReflectStrategy` / `ContextCompressor` / `ToolCache`
- **中文厂商 Provider**：`QwenProvider` / `WenxinProvider` / `ZhipuProvider` / `MoonshotProvider` / `MiniMaxProvider` / `SiliconFlowProvider` / `OpenAICompatibleProvider`
- **模型路由**：`ModelRouter` / `OllamaScheduler` / `multi_model_query` / `multi_ollama_query` / `estimate_complexity`
- **流式扩展**：Claude / Gemini 的 SSE 流式

## [1.1.0] - 2026-05

### 新增

- `CompositeMemory`（组合记忆）
- `response_format` 支持
- 多 Agent：`GroupChat` / `Debate` 拓扑
- 重构 API 文档与 i18n README

## [1.0.0] - 2026-04

首个发布版本。

### 新增

- Agent Core（`Agent` / `AgentResult` / `Message` / `Usage`）
- 多 Provider：OpenAI / Claude / Gemini / Ollama / DeepSeek / Mock + `RetryingProvider`
- 推理策略：`ToolCallingStrategy`（默认）/ `ReActStrategy`
- 流式输出（OpenAI SSE / Ollama NDJSON）
- 记忆：`ShortMemory` / `LongMemory` / `SummarizingMemory`
- 工具系统：`@tool` 装饰器 + 自动 JSON Schema + 参数校验
- Workflow DAG（环检测 + 拓扑分层并行 + Mermaid/DOT 导出）
- Prompt 管理（版本化模板 + 防注入渲染）
- 可观测性：`Hook` / `TraceCollector` / `Debugger` / OTel 导出
- 持久化：`Checkpoint`（内存 / 文件 / SQLite）+ `agent.resume()`
- 生产化：重试 / token 预算 / 连续失败中止 / 危险工具审批
- 扩展：Plugin（entry points）+ MCP（`MCPClient` / `stdio_session`）
- GitHub Actions CI（ruff + mypy + pytest）+ `tests/live` 联调脚手架
