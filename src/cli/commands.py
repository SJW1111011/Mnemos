"""Slash command dispatcher for the CLI."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from src.memory.catalog import is_valid_catalog_number


@dataclass
class CommandContext:
    services: object        # AgentServices
    pipeline: object        # Pipeline
    should_exit: bool = False


HELP_TEXT = """可用命令:
  /important            标记最后一回合为重要回忆
  /forget <id>          删除指定 id 的记忆 (带确认)
  /forget last          删除最后一回合
  /books [类别]         列出全部书籍 (可按类别过滤)
  /book <编号>          查看某本书全文 (如 /book B-TECH-0001)
  /recall <时间提示>    手动触发回忆检索 (如 /recall 昨天)
  /merge <关键词>       合并相关回忆成书籍 (如 /merge Python GIL)
  /category list        列出所有类别
  /category add <NAME>  手动添加类别
  /category pending     查看待批准的类别
  /category approve <NAME>  批准 LLM 提议的类别
  /archive              扫描并归档低权重 + 长期未访问的回忆
  /archive --dry-run    仅预览，不执行
  /archive --force <id> 强制归档某条
  /unarchive <id>       恢复归档的回忆到主检索池
  /archived             列出已归档的回忆
  /stats                显示统计信息
  /session new          开启新会话
  /help                 显示本帮助
  /exit, /quit          保存并退出
"""


def cmd_help(rest: str, ctx: CommandContext) -> str:
    return HELP_TEXT


def cmd_exit(rest: str, ctx: CommandContext) -> str:
    ctx.should_exit = True
    return "再见，你的记忆已保存到本地数据库。"


def cmd_important(rest: str, ctx: CommandContext) -> str:
    db = ctx.services.db
    cfg = ctx.services.config
    turn_id = db.get_last_turn_id(cfg.session_id)
    if not turn_id:
        return "尚无对话记录可标记。"
    rows = db.conn.execute(
        "SELECT id FROM memories WHERE turn_id = ?", (turn_id,)
    ).fetchall()
    if not rows:
        return "未找到上一回合。"
    for r in rows:
        db.mark_memory_important(r["id"], score=0.85)
    # Also update Chroma metadata for these IDs
    for r in rows:
        ctx.services.vector_store.update_memory_metadata(
            r["id"], {"is_important": True, "importance_score": 0.85}
        )
    return f"已将上一回合 ({len(rows)} 条记忆) 标记为重要。"


def cmd_forget(rest: str, ctx: CommandContext) -> str:
    db = ctx.services.db
    vs = ctx.services.vector_store
    cfg = ctx.services.config
    rest = rest.strip()
    if not rest:
        return "用法: /forget <id> 或 /forget last"

    if rest == "last":
        turn_id = db.get_last_turn_id(cfg.session_id)
        if not turn_id:
            return "没有可删除的对话。"
        ids = db.forget_turn(turn_id)
        vs.delete_memories(ids)
        return f"已删除上一回合 ({len(ids)} 条记忆)。"

    try:
        mid = int(rest)
    except ValueError:
        return f"无法识别: {rest}。用法: /forget <数字 id> 或 /forget last"

    m = db.get_memory(mid)
    if not m:
        return f"未找到 id={mid} 的记忆。"
    db.forget_memory(mid)
    vs.delete_memory(mid)
    return f"已删除记忆 id={mid} (内容: {m.content[:30]}...)"


def cmd_books(rest: str, ctx: CommandContext) -> str:
    db = ctx.services.db
    category = rest.strip().upper() if rest.strip() else None
    books = db.list_books(category=category)
    if not books:
        if category:
            return f"类别 {category} 下没有书籍。"
        return "图书馆里还没有任何书籍。"

    lines = [f"图书馆 ({len(books)} 本):"]
    for b in books:
        lines.append(
            f"  {b.catalog_number}  [{b.category}]  {b.title}"
            f"  (创建: {b.created_at.strftime('%Y-%m-%d')})"
        )
    return "\n".join(lines)


def cmd_book(rest: str, ctx: CommandContext) -> str:
    catalog = rest.strip().upper()
    if not catalog:
        return "用法: /book B-TECH-0001"
    if not is_valid_catalog_number(catalog):
        return f"无效的编号: {catalog}。格式应为 B-CATEGORY-NNNN"

    db = ctx.services.db
    b = db.get_book_by_catalog(catalog)
    if not b:
        return f"未找到 {catalog}。"
    db.touch_book_access(b.id)
    parts = [
        f"=== {b.catalog_number} ===",
        f"标题: {b.title}",
        f"类别: {b.category}",
        f"创建: {b.created_at.isoformat(timespec='seconds')}",
    ]
    if b.summary:
        parts.append(f"\n摘要: {b.summary}")
    parts.append(f"\n--- 正文 ---\n{b.content}")
    return "\n".join(parts)


def cmd_recall(rest: str, ctx: CommandContext) -> str:
    hint = rest.strip()
    if not hint:
        return "用法: /recall <时间或主题提示>，如 /recall 昨天 或 /recall Python"

    result = ctx.pipeline.memory_retriever.run({"user_message": hint})
    memories = result.get("memories", [])
    if not memories:
        return f"针对 '{hint}' 未检索到相关回忆。"

    lines = [f"针对 '{hint}' 检索到 {len(memories)} 条回忆"
             f"{' (使用时间过滤)' if result.get('time_filter_applied') else ''}:"]
    for m in memories:
        tag = "[重要]" if m["is_important"] else "[一般]"
        lines.append(
            f"  id={m['id']} {tag} ({m['created_at']}) {m['role']}: "
            f"{m['content'][:80]} | 权重={m['weight']:.2f} 相似度={m['similarity']:.2f}"
        )
    return "\n".join(lines)


def cmd_stats(rest: str, ctx: CommandContext) -> str:
    db = ctx.services.db
    cfg = ctx.services.config
    total, important = db.count_memories()
    archived = db.count_archived_memories()
    book_counts = db.count_books_by_category()
    total_books = sum(book_counts.values())
    db_size_kb = db.db_size_bytes() / 1024

    lines = [
        "=== 统计 ===",
        f"会话 ID:           {cfg.session_id}",
        f"主 Agent 模型:      {cfg.main_provider}/{cfg.main_model}",
        f"辅助 Agent 模型:    {cfg.aux_provider}/{cfg.aux_model}",
        f"Embedding 模型:    {cfg.embedding_model}",
        "",
        f"回忆总数 (活跃):   {total}",
        f"重要回忆:          {important}",
        f"已归档:            {archived}",
        "",
        f"书籍总数:          {total_books}",
    ]
    for cat in cfg.categories:
        count = book_counts.get(cat, 0)
        lines.append(f"  - {cat:6} {count}")
    lines.append("")
    lines.append(f"数据库大小:        {db_size_kb:.1f} KB")
    lines.append(f"数据库路径:        {cfg.sqlite_path}")
    return "\n".join(lines)


def cmd_session(rest: str, ctx: CommandContext) -> str:
    rest = rest.strip()
    if rest != "new":
        return "用法: /session new"
    import uuid
    new_session = f"session-{uuid.uuid4().hex[:8]}"
    object.__setattr__(ctx.services.config, "session_id", new_session)
    return f"已开启新会话: {new_session} (重启后将恢复为默认)"


def cmd_merge(rest: str, ctx: CommandContext) -> str:
    """合并相关回忆成书籍。

    用法:
      /merge <关键词>           # 按关键词检索并合并
      /merge <关键词> <时间>    # 组合条件

    示例:
      /merge Python GIL
      /merge 工作项目 最近一个月
    """
    import json

    if not rest:
        return "用法: /merge <关键词> [时间范围]\n\n示例:\n  /merge Python GIL\n  /merge 工作项目 最近一个月"

    # Parse arguments
    parts = rest.split(maxsplit=1)
    query = parts[0]
    time_hint = parts[1] if len(parts) > 1 else None

    # Parse time range
    time_range = None
    if time_hint:
        from src.memory.time_parser import parse_time_hint
        from datetime import datetime, timezone
        time_range = parse_time_hint(time_hint, now=datetime.now(timezone.utc))

    # Execute merge
    from src.agents.memory_merger import MemoryMerger
    from src.llm.factory import build_llm

    llm = build_llm("aux", ctx.services.config)
    merger = MemoryMerger(llm=llm, services=ctx.services)

    result = merger.run({"query": query, "time_range": time_range})

    if not result["should_merge"]:
        return f"❌ 不建议合并: {result['reason']}"

    # Create book
    book_id, catalog = ctx.services.db.insert_book(
        category=result["category"],
        title=result["title"],
        content=result["content"],
        summary=result["summary"],
        source_turn_ids=json.dumps(result["source_turn_ids"])
    )

    # Add to vector store
    book_text = result["summary"] or (result["title"] + "\n" + result["content"][:2000])
    try:
        book_vec = ctx.services.embedder.embed(book_text)
        ctx.services.vector_store.add_book(
            book_id=book_id,
            embedding=book_vec,
            text=book_text,
            metadata={
                "catalog_number": catalog,
                "category": result["category"],
                "title": result["title"],
            }
        )
    except Exception:
        pass  # Vector store failure is non-fatal

    return f"""✅ 已合并 {result['source_memory_count']} 条回忆成书籍

📖 {catalog}: {result['title']}
📂 类别: {result['category']}
📝 摘要: {result['summary'] or '(无)'}

使用 /book {catalog} 查看完整内容
"""


def cmd_category(rest: str, ctx: CommandContext) -> str:
    """管理书籍类别。

    用法:
      /category list              # 列出所有类别
      /category add <NAME>        # 手动添加类别
      /category pending           # 查看待批准的类别
      /category approve <NAME>    # 批准待批准的类别
    """
    parts = rest.split(maxsplit=1)
    if not parts:
        return "用法: /category <list|add|pending|approve> [参数]"

    subcmd = parts[0].lower()
    arg = parts[1] if len(parts) > 1 else ""

    db = ctx.services.db

    if subcmd == "list":
        categories = db.get_categories()
        lines = ["当前类别:"]
        for cat in categories:
            count = db.conn.execute(
                "SELECT COUNT(*) FROM books WHERE category = ?", (cat,)
            ).fetchone()[0]
            lines.append(f"  - {cat} ({count} 本书)")
        return "\n".join(lines)

    elif subcmd == "add":
        if not arg:
            return "用法: /category add <NAME>"

        name = arg.upper().strip()
        if db.add_category(name):
            # Reload config categories
            object.__setattr__(
                ctx.services.config,
                "categories",
                tuple(db.get_categories())
            )
            return f"✅ 已添加类别: {name}"
        else:
            return f"❌ 类别 {name} 已存在"

    elif subcmd == "pending":
        pending = db.get_pending_categories()
        if not pending:
            return "没有待批准的类别"

        lines = ["待批准的类别:"]
        for name, info in pending.items():
            lines.append(f"  - {name}")
            lines.append(f"    原因: {info['reason']}")
            lines.append(f"    提议时间: {info['proposed_at'][:10]}")
            lines.append(f"    批准: /category approve {name}")
        return "\n".join(lines)

    elif subcmd == "approve":
        if not arg:
            return "用法: /category approve <NAME>"

        name = arg.upper().strip()
        if db.approve_category(name):
            # Reload config categories
            object.__setattr__(
                ctx.services.config,
                "categories",
                tuple(db.get_categories())
            )
            return f"✅ 已批准类别: {name}"
        else:
            return f"❌ 未找到待批准的类别: {name}"

    else:
        return f"未知子命令: {subcmd}。可用: list / add / pending / approve"


def cmd_archive(rest: str, ctx: CommandContext) -> str:
    """归档低权重 + 长期未访问的回忆。

    用法:
      /archive               扫描并归档（先预览，确认后执行）
      /archive --dry-run     仅预览，不执行
      /archive --force <id>  强制归档某条（即使是 important）
    """
    from src.memory.decay import (
        ARCHIVE_MIN_AGE_DAYS,
        ARCHIVE_PROTECT_IMPORTANT,
        ARCHIVE_WEIGHT_THRESHOLD,
    )

    db = ctx.services.db
    vs = ctx.services.vector_store
    rest = rest.strip()

    # Force archive a specific id
    if rest.startswith("--force"):
        arg = rest.removeprefix("--force").strip()
        try:
            mid = int(arg)
        except ValueError:
            return "用法: /archive --force <id>"
        m = db.get_memory(mid)
        if not m:
            return f"❌ 未找到 id={mid} 的回忆"
        if m.is_archived:
            return f"id={mid} 已经是归档状态"
        db.archive_memory(mid)
        try:
            vs.archive_memory(mid)
        except Exception as e:
            return f"⚠️  SQLite 已归档，但向量库失败: {e}"
        return f"✅ 已强制归档 id={mid} ({m.content[:30]}...)"

    dry_run = rest == "--dry-run"

    candidates = db.get_archive_candidates(
        weight_threshold=ARCHIVE_WEIGHT_THRESHOLD,
        min_age_days=ARCHIVE_MIN_AGE_DAYS,
        protect_important=ARCHIVE_PROTECT_IMPORTANT,
    )

    if not candidates:
        return (
            "✓ 暂无符合归档条件的回忆\n"
            f"  (条件: 权重 < {ARCHIVE_WEIGHT_THRESHOLD}, "
            f"年龄 ≥ {ARCHIVE_MIN_AGE_DAYS:.0f} 天, "
            f"非重要回忆)"
        )

    if dry_run:
        lines = [f"📋 预览: 共 {len(candidates)} 条候选"]
        for m in candidates[:10]:
            lines.append(
                f"  id={m.id} ({m.created_at.strftime('%Y-%m-%d')}) "
                f"{m.role}: {m.content[:50]}"
            )
        if len(candidates) > 10:
            lines.append(f"  ... 还有 {len(candidates) - 10} 条")
        lines.append("")
        lines.append("使用 /archive 执行归档")
        return "\n".join(lines)

    # Execute archive
    archived_count = 0
    failed = []
    for m in candidates:
        try:
            db.archive_memory(m.id)
            try:
                vs.archive_memory(m.id)
            except Exception:
                pass  # Vector store failure is non-fatal
            archived_count += 1
        except Exception as e:
            failed.append((m.id, str(e)))

    msg = f"✅ 已归档 {archived_count} 条回忆"
    if failed:
        msg += f"，失败 {len(failed)} 条"
    msg += "\n  使用 /archived 查看，/unarchive <id> 恢复"
    return msg


def cmd_unarchive(rest: str, ctx: CommandContext) -> str:
    """恢复归档的回忆到主检索池。"""
    rest = rest.strip()
    try:
        mid = int(rest)
    except ValueError:
        return "用法: /unarchive <id>"

    db = ctx.services.db
    vs = ctx.services.vector_store

    m = db.get_memory(mid)
    if not m:
        return f"❌ 未找到 id={mid}"
    if not m.is_archived:
        return f"id={mid} 当前未归档（无需恢复）"

    db.unarchive_memory(mid)
    try:
        vs.unarchive_memory(mid)
    except Exception as e:
        return f"⚠️  SQLite 已恢复，但向量库失败: {e}"
    return f"✅ 已恢复 id={mid} 到主检索池"


def cmd_archived(rest: str, ctx: CommandContext) -> str:
    """列出归档的回忆。"""
    db = ctx.services.db
    archived = db.get_archived_memories(limit=50)
    if not archived:
        return "📋 归档区为空"

    lines = [f"📋 归档区 ({len(archived)} 条)"]
    for m in archived:
        archived_at = (
            m.archived_at.strftime("%Y-%m-%d") if m.archived_at else "?"
        )
        tag = "[重要]" if m.is_important else ""
        lines.append(
            f"  id={m.id} {tag} (归档于 {archived_at}) "
            f"{m.role}: {m.content[:60]}"
        )
    if len(archived) == 50:
        lines.append("  (仅显示最近 50 条)")
    lines.append("")
    lines.append("使用 /unarchive <id> 恢复某条")
    return "\n".join(lines)


COMMANDS: dict[str, Callable[[str, CommandContext], str]] = {
    "help": cmd_help,
    "exit": cmd_exit,
    "quit": cmd_exit,
    "important": cmd_important,
    "forget": cmd_forget,
    "books": cmd_books,
    "book": cmd_book,
    "recall": cmd_recall,
    "merge": cmd_merge,
    "category": cmd_category,
    "archive": cmd_archive,
    "unarchive": cmd_unarchive,
    "archived": cmd_archived,
    "stats": cmd_stats,
    "session": cmd_session,
}


def dispatch(line: str, ctx: CommandContext) -> str | None:
    """Returns command output, or None if line is not a slash command."""
    if not line.startswith("/"):
        return None
    parts = line[1:].split(maxsplit=1)
    if not parts:
        return "未知命令。输入 /help 查看命令列表。"
    cmd = parts[0].lower()
    rest = parts[1] if len(parts) > 1 else ""
    handler = COMMANDS.get(cmd)
    if not handler:
        return f"未知命令: /{cmd}。输入 /help 查看命令列表。"
    try:
        return handler(rest, ctx)
    except Exception as e:
        return f"命令执行出错: {e}"
