"""Sidebar data fetchers for the Gradio UI."""
from __future__ import annotations


def get_stats_markdown(services) -> str:
    """Return system statistics as markdown."""
    db = services.db
    cfg = services.config
    total, important = db.count_memories()
    book_counts = db.count_books_by_category()
    db_size_kb = db.db_size_bytes() / 1024

    lines = [
        "### 📊 系统统计",
        "",
        f"- **回忆总数**: `{total}` 条",
        f"- **重要回忆**: `{important}` 条",
        f"- **书籍总数**: `{sum(book_counts.values())}` 本",
        "",
        "**按类别**:",
    ]
    for cat in cfg.categories:
        count = book_counts.get(cat, 0)
        lines.append(f"- `{cat}`: {count} 本")
    lines.append("")
    lines.append(f"**数据库大小**: `{db_size_kb:.1f}` KB")
    lines.append("")
    lines.append("**模型配置**:")
    lines.append(f"- 主: `{cfg.main_provider}/{cfg.main_model}`")
    lines.append(f"- 辅助: `{cfg.aux_provider}/{cfg.aux_model}`")
    lines.append(f"- Embedding: `{cfg.embedding_model}`")
    return "\n".join(lines)


def get_books_dataframe(services) -> list[list]:
    """Return books as list of [catalog, category, title, created_at]."""
    db = services.db
    books = db.list_books()
    return [
        [b.catalog_number, b.category, b.title, b.created_at.strftime("%Y-%m-%d")]
        for b in books
    ]


def get_book_content(services, catalog_number: str) -> str:
    """Return book full content as markdown."""
    if not catalog_number or not catalog_number.strip():
        return "_请输入书籍编号_"
    db = services.db
    book = db.get_book_by_catalog(catalog_number.strip().upper())
    if not book:
        return f"❌ 未找到 `{catalog_number}`"
    db.touch_book_access(book.id)
    parts = [
        f"## {book.catalog_number}: {book.title}",
        "",
        f"**类别**: `{book.category}`",
        f"**创建**: {book.created_at.isoformat(timespec='seconds')}",
        f"**访问次数**: {book.access_count + 1}",
        "",
    ]
    if book.summary:
        parts.append("### 摘要")
        parts.append(book.summary)
        parts.append("")
    parts.append("### 正文")
    parts.append(book.content)
    return "\n".join(parts)


def get_categories_info(services) -> tuple[list, list]:
    """Return (current_categories_with_counts, pending_categories_with_reason)."""
    db = services.db
    cats = db.get_categories()
    pending = db.get_pending_categories()
    book_counts = db.count_books_by_category()

    current = [(c, book_counts.get(c, 0)) for c in cats]
    pending_list = [(name, info["reason"]) for name, info in pending.items()]
    return current, pending_list


def format_categories_markdown(services) -> str:
    """Format categories info as markdown for display."""
    current, pending = get_categories_info(services)
    lines = ["### 📂 当前类别"]
    for c, n in current:
        lines.append(f"- `{c}` ({n} 本)")
    if pending:
        lines.append("")
        lines.append("### ⏳ 待批准类别")
        for name, reason in pending:
            lines.append(f"- `{name}`: {reason}")
    return "\n".join(lines)


def recall_memories(services, query: str) -> str:
    """Run MemoryRetriever with a query and format results."""
    if not query or not query.strip():
        return "_请输入查询关键词或时间提示（如 `昨天`）_"

    from src.agents.memory_retriever import MemoryRetriever
    from src.llm.factory import build_llm

    try:
        llm = build_llm("aux", services.config)
    except Exception as e:
        return f"❌ LLM 初始化失败: {e}"

    retriever = MemoryRetriever(llm=llm, services=services)
    result = retriever.run({"user_message": query})

    memories = result.get("memories", [])
    if not memories:
        return f"未检索到与 `{query}` 相关的回忆"

    lines = [f"### 检索到 {len(memories)} 条回忆"]
    if result.get("time_filter_applied"):
        lines.append("_（使用了时间过滤）_")
    lines.append("")
    for m in memories:
        tag = "⭐" if m["is_important"] else "•"
        role = "用户" if m["role"] == "user" else "助手"
        lines.append(
            f"{tag} **{role}** _({m['created_at'][:19]})_  \n"
            f"  {m['content'][:150]}{'...' if len(m['content']) > 150 else ''}  \n"
            f"  _权重 {m['weight']:.2f} · 相似度 {m['similarity']:.2f}_"
        )
        lines.append("")
    return "\n".join(lines)
