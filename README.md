# Mnemos · 忆库

> 一个受人脑认知启发的 AI 对话记忆系统。AI 不再每次"重置"——它会记住、提炼、遗忘。

**Mnemos**（μνήμη，希腊语「记忆」，记忆女神 Mnemosyne 的简称）是一套本地优先的 AI 长期记忆系统。它把对话沉淀为两层：
- **回忆 (Memories)** — 完整的对话历史（情景记忆）
- **书籍 (Books)** — 自动提炼的知识条目（语义记忆）

由 6 个 Agent 协作管理：检索、生成、评分、提炼、合并。基于本地 SQLite + Chroma + 中文 embedding 模型，零外部依赖（除 LLM API 外）。

## 核心设计

| 层 | 类比 | 用途 | 检索方式 |
|---|---|---|---|
| **书籍 (Books)** | 图书馆藏书 / 语义记忆 | 知识、事实、用户画像 | 按编号 (`B-TECH-0001`) 或语义 |
| **回忆 (Memories)** | 个人日记 / 情景记忆 | 全部对话历史 | 时间 + 语义混合，权重衰减 |

每轮对话后系统会自动：
- 全部消息存为**一般回忆**
- AI 评分 ≥ 0.7 的回合标为**重要回忆**（衰减半衰期 180 天 vs 一般 30 天）
- 提炼出可复用知识 → 创建**新书籍**并自动编号
- 后台异步执行，不阻塞用户输入

低权重 + 长期未访问的回忆可以**归档**（移出主检索池但可恢复）。

---

## 功能特性

### 🧠 智能记忆管理
- **双层记忆架构**：书籍（知识）+ 回忆（对话历史）
- **AI 自动评分**：识别值得长期记住的内容
- **AI 知识提炼**：对话中自动产生书籍
- **手动覆盖**：`/important`、`/forget`、`/category` 等命令
- **记忆合并**：多条相关回忆 → 一本汇总书籍（`/merge Python GIL`）
- **归档机制**：低权重 + 长期未访问的回忆自动/手动归档（`/archive`）

### 🔍 强大的检索
- **按编号**：`B-TECH-0001` 直接定位书籍
- **按时间**：解析中文时间词（"昨天"、"上周"、"3 天前"）
- **语义检索**：本地 embedding（默认 `BAAI/bge-small-zh-v1.5`，中文优化）
- **混合排序**：`0.5 × 权重 + 0.5 × 语义相似度`
- **重要回忆优先**：检索时优先返回重要回忆

### 🤖 多 Agent 架构
- **MainAgent**：编排回复 + function calling（按需调用 `get_book` 工具）
- **BookRetriever**：检索书籍（按编号或语义）
- **MemoryRetriever**：检索回忆（时间 + 语义 + 权重衰减）
- **ImportanceScorer**：给对话打重要性分
- **BookCreator**：从对话中提炼新知识
- **MemoryMerger**：合并相关回忆为新书籍

### ⚡ 流畅体验
- **流式回复**：逐字打印，无需等待完整生成
- **后台异步处理**：回复展示后立即可输入，post-processing 后台执行
- **两种界面**：CLI（简单）+ TUI（全屏 Textual，opencode 风格）

### 🎛️ 灵活配置
- **多 LLM 支持**：DeepSeek（默认）、OpenAI、Anthropic（通过 provider 抽象层）
- **动态类别扩展**：默认 5 类，AI 可提议新类别（用户批准后启用）
- **可换 embedding 模型**：迁移脚本支持无损切换

---

## 架构

```
                     ╭─────────────────╮
                     │   用户输入       │
                     ╰────────┬────────╯
                              │
                    ┌─────────▼─────────┐
                    │  Slash 命令？      │── 是 ──▶ commands.py
                    └─────────┬─────────┘
                              │ 否
                              ▼
            ┌──────────────────────────────────────┐
            │  并行检索（ThreadPoolExecutor）        │
            │   ┌────────────────┐  ┌──────────────┐│
            │   │ BookRetriever  │  │MemoryRetriever││
            │   │ (deepseek-flash)│ │(deepseek-flash)│
            │   └────────┬───────┘  └──────┬───────┘│
            └────────────┼─────────────────┼────────┘
                         ▼                 ▼
                    [相关书籍]         [相关回忆]
                         │                 │
                         └────────┬────────┘
                                  ▼
                       ┌──────────────────────┐
                       │      MainAgent       │
                       │   (deepseek-v4-pro)  │
                       │   + function calling │
                       │   + streaming        │
                       └─────���────┬───────────┘
                                  │
                          流式逐字打印 → 用户
                                  │
                                  ▼
                  ╭───────────────────────────────╮
                  │  Post-Processing（后台异步）   │
                  │  1. 全部对话 → memories DB    │
                  │     + Chroma embedding        │
                  │  2. ImportanceScorer 评分     │
                  │  3. BookCreator 可选提炼      │
                  │     （可提议新类别）           │
                  ╰───────────────────────────────╯
```

---

## 安装

```bash
# Python 3.11+
pip install -r requirements.txt
```

首次运行会下载 sentence-transformers 中文 embedding 模型（~95 MB）。

## 配置

复制 `.env.example` 为 `.env` 并填入 API 密钥：

```env
# 主 Agent（强模型，回复生成）
MAIN_PROVIDER=deepseek
MAIN_MODEL=deepseek-v4-pro

# 辅助 Agent（便宜快速，评分/检索/提取）
AUX_PROVIDER=deepseek
AUX_MODEL=deepseek-v4-flash

# API 密钥（仅填你用的）
DEEPSEEK_API_KEY=sk-your-deepseek-key
OPENAI_API_KEY=
ANTHROPIC_API_KEY=

# 存储路径
SQLITE_PATH=./data/memory.db
CHROMA_DIR=./data/chroma

# Embedding 模型（本地，中文优化）
EMBEDDING_MODEL=BAAI/bge-small-zh-v1.5

# 会话 ID
SESSION_ID=default
```

切换 LLM provider：把 `MAIN_PROVIDER` 改为 `openai` / `anthropic`，填对应密钥即可。

---

## 启动

### CLI（命令行）

```bash
python main.py
```

简单的 REPL 界面，适合快速对话。

### TUI（全屏终端界面）

```bash
python tui.py
```

opencode 风格的全屏终端 UI，分为：
- **左侧**：聊天区（流式渲染 + Markdown）
- **右侧**：3 个标签页（📊 统计 / 📚 书籍 / 📂 类别）
- **底部**：输入框 + 状态栏

**键盘快捷键**：
| 键 | 行为 |
|---|---|
| `Enter` | 发送消息 |
| `Ctrl+C` / `Ctrl+Q` | 退出 |
| `Ctrl+L` | 清屏（不删数据） |
| `Ctrl+I` | 标记上一回合为重要 |
| `Ctrl+F` | 删除上一回合 |
| `F1` | 显示帮助 |
| `F2` | 刷新侧边栏 |

---

## 使用示例

```
> 你好，我叫小明，是 Python 开发工程师。

你好小明！很高兴认识你...

⭐ 标为重要 (score=0.85)   📚 新书籍 B-USER-0001: 用户:小明

> /books

图书馆 (1 本):
  B-USER-0001  [USER]  用户:小明  (创建: 2026-05-19)

> 我刚才说什么职业?

你刚才说你是 Python 开发工程师...

> Python 的 GIL 是什么?

[流式打印长回答]

⭐ 标为重要 (score=0.65)   📚 新书籍 B-TECH-0001: Python GIL

> /merge Python

✅ 已合并 5 条回忆成书籍
📖 B-TECH-0002: Python 知识汇总

> 我喜欢喝拿铁

⭐ 标为重要 (score=0.7)   💡 建议新类别 LIFE: 用户讨论生活习惯

> /category approve LIFE

✓ 已批准类别: LIFE

> /stats

=== 统计 ===
回忆总数 (活跃):   24
重要回忆:          8
已归档:            0
书籍总数:          3
  - TECH   2
  - USER   1

> /exit
```

---

## CLI / TUI 命令速查

### 重要性 & 删除
| 命令 | 行为 |
|---|---|
| `/important` | 标记最后一回合为重要回忆 |
| `/forget <id>` | 删除指定 id 的记忆 |
| `/forget last` | 删除最后一回合（user + assistant） |

### 书籍
| 命令 | 行为 |
|---|---|
| `/books` | 列出全部书籍 |
| `/books TECH` | 按类别筛选 |
| `/book B-TECH-0001` | 查看某本书全文 |

### 检索 & 合并
| 命令 | 行为 |
|---|---|
| `/recall 昨天` | 手动触发回忆检索（按时间提示） |
| `/recall Python GIL` | 按关键词检索 |
| `/merge <关键词>` | 合并相关回忆 → 新书籍 |
| `/merge <关键词> 上周` | 加时间范围限制 |

### 类别管理
| 命令 | 行为 |
|---|---|
| `/category list` | 列出所有类别 |
| `/category add FINANCE` | 手动添加 |
| `/category pending` | 查看 LLM 提议的待批准类别 |
| `/category approve HOBBY` | 批准提议 |

### 归档
| 命令 | 行为 |
|---|---|
| `/archive --dry-run` | 预览候选（低权重 + 90 天未访问） |
| `/archive` | 执行归档 |
| `/archive --force <id>` | 强制归档某条（含重要回忆） |
| `/unarchive <id>` | 恢复归档到主检索池 |
| `/archived` | 列出归档区 |

### 系统
| 命令 | 行为 |
|---|---|
| `/stats` | 显示统计（回忆/书籍/类别/数据库大小） |
| `/session new` | 开启新会话 |
| `/help` | 显示帮助 |
| `/exit`, `/quit` | 退出 |

---

## 权重衰减算法

回忆检索权重综合考虑 4 个因素：

```
weight = (base + access_boost) × (0.5 + 0.5 × importance_score)

其中：
- base = 0.5 ^ (age_days / half_life)
- half_life = 30 天（一般）/ 180 天（重要）
- access_boost = min(access_count × 0.05, 0.30)
- 重要回忆有最低保留下限 0.20
```

最终检索排序 = `0.5 × weight + 0.5 × semantic_similarity`，被实际使用的回忆才会更新 access stats。

公式细节见 `src/memory/decay.py`。

---

## 升级 Embedding 模型

| 模型 | 维度 | 大小 | 中文 | 速度 |
|---|---|---|---|---|
| **`BAAI/bge-small-zh-v1.5`** ⭐ | 512 | 95 MB | ⭐⭐⭐⭐ | 快 |
| `BAAI/bge-base-zh-v1.5` | 768 | 400 MB | ⭐⭐⭐⭐⭐ | 中 |
| `moka-ai/m3e-base` | 768 | 400 MB | ⭐⭐⭐⭐ | 中 |
| `paraphrase-multilingual-MiniLM-L12-v2` | 384 | 200 MB | ⭐⭐ | 快 |

升级步骤：

```bash
# 1. 修改 .env
EMBEDDING_MODEL=BAAI/bge-base-zh-v1.5

# 2. 运行迁移脚本（从 SQLite 重建 Chroma 索引）
python scripts/migrate_embeddings.py

# 3. 重启 CLI/TUI
python main.py
```

迁移期间不可用（通常 <10 秒），SQLite 数据不受影响。

---

## 项目结构

```
mnemos/
├── main.py                       # CLI 入口
├── tui.py                        # TUI 入口（Textual）
├── config.py                     # 从 .env 加载配置
├── requirements.txt              # 依赖
├── pytest.ini                    # asyncio 测试配置
│
├── src/
│   ├── llm/                      # Provider 抽象层
│   │   ├── base.py               # LLMClient ABC + Message/ToolCall
│   │   ├── deepseek.py           # DeepSeek (OpenAI-compatible)
│   │   ├── openai_client.py
│   │   ├── anthropic_client.py
│   │   └── factory.py            # build_llm(role)
│   │
│   ├── storage/
│   │   ├── schema.sql            # SQLite DDL
│   │   ├── db.py                 # CRUD + 归档 + 类别
│   │   ├── vector_store.py       # Chroma（books / memories / archived）
│   │   └── embeddings.py         # sentence-transformers 懒加载 + 锁
│   │
│   ├── agents/
│   │   ├── base.py               # BaseAgent + AgentServices DI
│   │   ├── main_agent.py         # 流式 + function calling
│   │   ├── book_retriever.py
│   │   ├── memory_retriever.py
│   │   ├── importance_scorer.py
│   │   ├── book_creator.py       # 含动态类别提议
│   │   └── memory_merger.py
│   │
│   ├── memory/                   # 纯逻辑（便于单测）
│   │   ├── decay.py              # 权重衰减 + 归档阈值
│   │   ├── time_parser.py        # 中文时间解析
│   │   └── catalog.py            # 编号生成
│   │
│   ├── cli/
│   │   ├── chat.py               # CLI REPL 循环
│   │   └── commands.py           # 所有 slash 命令分发
│   │
│   ├── ui/
│   │   ├── app.py                # Textual App
│   │   ├── chat_widget.py        # 聊天显示
│   │   ├── sidebar_widget.py     # 侧边栏
│   │   ├── chat_handler.py       # 流式聊天逻辑
│   │   └── sidebar.py            # 侧边栏数据函数
│   │
│   └── orchestration/
│       ├── pipeline.py           # run_turn — 串联 6 Agent
│       └── background.py         # BackgroundProcessor 异步队列
│
├── scripts/
│   ├── migrate_embeddings.py     # 切换 embedding 模型
│   └── migrate_archive_schema.py # 给老数据库加归档字段
│
├── data/                         # 运行时数据（gitignore）
│   ├── memory.db                 # SQLite
│   └── chroma/                   # 向量索引
│
└── tests/                        # 107 个测试
    ├── test_archive.py           # 归档机制 (11)
    ├── test_background.py        # 后台异步 (4)
    ├── test_catalog.py           # 编号 (9)
    ├── test_category_management.py # 类别动态扩展 (11)
    ├── test_db.py                # 数据库 CRUD (11)
    ├── test_decay.py             # 权重衰减 (9)
    ├── test_embedding_migration.py # 模型切换 (5)
    ├── test_pipeline_smoke.py    # 端到端 (5)
    ├── test_time_parser.py       # 中文时间 (14)
    ├── test_tui_components.py    # TUI 组件 (6)
    ├── test_tui_e2e.py           # TUI 端到端 (4)
    └── test_ui_handlers.py       # UI 处理函数 (18)
```

---

## 开发

### 运行测试

```bash
pytest tests/ -v                     # 全部测试（含慢的 embedding 测试）
pytest tests/ --ignore=tests/test_embedding_migration.py -q   # 快速（跳过模型下载）
```

测试不依赖网络和 LLM API（用 StubLLM + StubVectorStore + StubEmbedder）。

### 数据存储

- **SQLite** (`data/memory.db`) — source of truth：内容、权重、编号、归档状态
- **Chroma** (`data/chroma/`) — 三个 collection：`books_collection` / `memories_collection` / `archived_memories_collection`

两者通过 id 关联。SQLite 写入后再写 Chroma，可以容忍 Chroma 失败（用户能继续对话）。

---

## Phase 2 完整路线图（已全部完成 ✅）

| 阶段 | 状态 | 内容 |
|---|---|---|
| Phase 2.1 | ✅ | 后台异步 post-processing |
| Phase 2.2 | ✅ | MainAgent function calling（`get_book` 工具） |
| Phase 2.3 | ✅ | 流式回复（DeepSeek/OpenAI streaming API） |
| Phase 2.4 | ✅ | 记忆合并（`/merge` 命令 + MemoryMerger Agent） |
| Phase 2.5 | ✅ | 类别动态扩展（LLM 提议 + 用户批准） |
| Phase 2.6 | ✅ | Textual TUI（替代 Gradio Web UI） |
| Phase 2.7 | ✅ | Embedding 模型升级（bge-small-zh-v1.5） |
| Phase 2.8 | ✅ | 回忆归档机制 |

**总测试数**：107 个（全部通过）

---

## 模型说明

DeepSeek API 在 2026-04 发布了 V4 系列（V4-Pro 和 V4-Flash）。原 `deepseek-chat` 和 `deepseek-reasoner` 别名将于 **2026-07-24 后停服**，请使用 V4 命名。

API 是 OpenAI 兼容的，本项目通过 `openai` SDK + `base_url` 覆盖即可调用。也支持原生的 OpenAI 和 Anthropic API。

---

## 名字由来

**Mnemos** 来自希腊语 μνήμη（mnēmē, "记忆"），是记忆女神 Mnemosyne 的简称。她是九位 Muses（缪斯）的母亲，每位 Muse 司管一个知识领域 — 这正契合本项目"书籍即知识、回忆即经历"的双层架构。

中文别名「**忆库**」=「忆」（记忆）+「图书馆」，与图书馆隐喻精确对齐。

---

## License

私有项目，按需使用。
