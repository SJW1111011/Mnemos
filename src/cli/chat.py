"""CLI REPL — the main user-facing chat loop."""
from __future__ import annotations

import sys
import traceback

from src.agents.base import AgentServices
from src.cli.commands import CommandContext, dispatch
from src.orchestration.background import BackgroundProcessor
from src.orchestration.pipeline import build_pipeline


WELCOME = """\
========================================
  AI 记忆系统 — Memory CLI
  输入 /help 查看命令；/exit 退出
========================================"""


def _build_services():
    """Lazy import so we don't pay startup cost for /help-style probes."""
    from config import CONFIG
    from src.storage.db import Database
    from src.storage.embeddings import Embedder
    from src.storage.vector_store import VectorStore

    db = Database(CONFIG.sqlite_path)
    vs = VectorStore(CONFIG.chroma_dir)
    embedder = Embedder(CONFIG.embedding_model)
    return AgentServices(db=db, vector_store=vs, embedder=embedder, config=CONFIG)


def run_chat():
    print(WELCOME)
    print("正在初始化 (首次启动会下载 embedding 模型, ~200MB)...")

    try:
        services = _build_services()
    except Exception as e:
        print(f"[错误] 服务初始化失败: {e}")
        traceback.print_exc()
        sys.exit(1)

    try:
        pipeline = build_pipeline(services)
    except Exception as e:
        print(f"[错误] Pipeline 构建失败: {e}")
        print("       请检查 .env 中的 API 密钥配置。")
        sys.exit(1)

    bg_processor = BackgroundProcessor()
    ctx = CommandContext(services=services, pipeline=pipeline)
    print(f"会话 ID: {services.config.session_id}")
    print(f"主模型:  {services.config.main_provider}/{services.config.main_model}")
    print()

    while True:
        # 1. Poll background results first
        for status, result in bg_processor.poll_results():
            if status == "success":
                _render_post_summary(result)
            elif status == "error":
                print(f"[warn] 后台处理失败: {result}")

        # 2. Get user input
        try:
            line = input("> ").strip()
        except (KeyboardInterrupt, EOFError):
            print()
            break

        if not line:
            continue

        # 3. Slash commands
        if line.startswith("/"):
            output = dispatch(line, ctx)
            if output is not None:
                print(output)
            if ctx.should_exit:
                break
            continue

        # 4. Normal turn
        try:
            result = pipeline.run_turn(line)
            print()

            # Stream and collect reply
            reply_chunks = []
            for chunk in result["reply_stream"]:
                print(chunk, end="", flush=True)
                reply_chunks.append(chunk)
            print()  # Newline after streaming
            print()

            full_reply = "".join(reply_chunks)

            # Submit to background
            bg_processor.submit(pipeline.post_process, line, full_reply)
        except KeyboardInterrupt:
            print("\n[已中断]")
            continue
        except Exception as e:
            print(f"[错误] {e}")
            traceback.print_exc()

    # Wait for last background task before exit
    print("等待后台任务完成...")
    bg_processor.wait_all(timeout=10.0)

    services.db.close()
    print("已退出。")


def _render_post_summary(post: dict):
    """Print a brief tag-line after the reply about what got saved."""
    bits = []
    imp = post.get("importance", {})
    if imp.get("is_important"):
        bits.append(f"⭐ 标为重要 (score={imp['importance_score']:.2f})")
    book = post.get("book", {})
    if book.get("should_create") and book.get("catalog_number"):
        bits.append(f"📚 新书籍 {book['catalog_number']}: {book.get('title', '')}")
    if bits:
        print("  ".join(bits))

    # Show category proposal if any
    if book.get("proposed_category"):
        proposed = book["proposed_category"]
        reason = book.get("category_reason", "")
        print(f"💡 建议添加新类别 {proposed}: {reason}")
        print(f"   使用 /category approve {proposed} 批准")
