"""Pipeline — wires the 5 agents into one conversation turn."""
from __future__ import annotations

import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from src.agents.base import AgentServices
from src.agents.book_creator import BookCreator
from src.agents.book_retriever import BookRetriever
from src.agents.importance_scorer import ImportanceScorer
from src.agents.main_agent import MainAgent
from src.agents.memory_retriever import MemoryRetriever
from src.storage.db import utc_now_iso


class Pipeline:
    def __init__(
        self,
        services: AgentServices,
        main_agent: MainAgent,
        book_retriever: BookRetriever,
        memory_retriever: MemoryRetriever,
        importance_scorer: ImportanceScorer,
        book_creator: BookCreator,
    ):
        self.services = services
        self.main_agent = main_agent
        self.book_retriever = book_retriever
        self.memory_retriever = memory_retriever
        self.importance_scorer = importance_scorer
        self.book_creator = book_creator

    # ----------------------- main turn entry point -----------------------

    def run_turn(self, user_message: str) -> dict[str, Any]:
        cfg = self.services.config
        db = self.services.db

        # 1) Parallel retrieval
        with ThreadPoolExecutor(max_workers=2) as ex:
            book_future = ex.submit(
                self.book_retriever.run, {"user_message": user_message}
            )
            memory_future = ex.submit(
                self.memory_retriever.run, {"user_message": user_message}
            )
            book_result = book_future.result()
            memory_result = memory_future.result()

        # 2) Touch access stats for items actually used
        for b in book_result.get("books", []):
            try:
                db.touch_book_access(b["id"])
            except Exception:
                pass
        for m in memory_result.get("memories", []):
            try:
                db.touch_memory_access(m["id"])
            except Exception:
                pass

        # 3) Recent conversation context
        recent_history = db.get_recent_memories(
            cfg.session_id, cfg.recent_history_turns
        )

        # 4) Generate reply (streaming with tool calling enabled)
        reply_stream = self.main_agent.run_with_tools_streaming({
            "user_message": user_message,
            "books": book_result.get("books", []),
            "memories": memory_result.get("memories", []),
            "recent_history": recent_history,
        })

        return {
            "reply_stream": reply_stream,
            "retrieved_books": book_result,
            "retrieved_memories": memory_result,
        }

    # ----------------------- post-processing -----------------------

    def post_process(self, user_message: str, reply: str) -> dict[str, Any]:
        """Save memories, score importance, optionally create a book."""
        cfg = self.services.config
        db = self.services.db
        vs = self.services.vector_store
        emb = self.services.embedder

        turn_id = str(uuid.uuid4())

        # Save raw memories first (cheap, always succeeds)
        user_id = db.insert_memory(
            role="user", content=user_message,
            turn_id=turn_id, session_id=cfg.session_id,
        )
        assistant_id = db.insert_memory(
            role="assistant", content=reply,
            turn_id=turn_id, session_id=cfg.session_id,
        )

        # Embed and add to vector store
        try:
            uvec, avec = emb.embed_batch([user_message, reply])
            now_iso = utc_now_iso()
            vs.add_memory(
                memory_id=user_id, embedding=uvec, text=user_message,
                metadata={"role": "user", "turn_id": turn_id,
                          "created_at": now_iso, "is_important": False,
                          "importance_score": 0.0},
            )
            vs.add_memory(
                memory_id=assistant_id, embedding=avec, text=reply,
                metadata={"role": "assistant", "turn_id": turn_id,
                          "created_at": now_iso, "is_important": False,
                          "importance_score": 0.0},
            )
        except Exception as e:
            print(f"[warn] embedding failed: {e}")

        # Importance scoring
        score_result = {"importance_score": 0.0, "is_important": False, "reason": ""}
        try:
            score_result = self.importance_scorer.run({
                "user_turn": user_message,
                "assistant_turn": reply,
            })
            score = score_result["importance_score"]
            is_imp = score_result["is_important"]
            db.update_memory_score(user_id, score, is_imp)
            db.update_memory_score(assistant_id, score, is_imp)
            vs.update_memory_metadata(
                user_id,
                {"is_important": is_imp, "importance_score": score,
                 "role": "user", "turn_id": turn_id},
            )
            vs.update_memory_metadata(
                assistant_id,
                {"is_important": is_imp, "importance_score": score,
                 "role": "assistant", "turn_id": turn_id},
            )
        except Exception as e:
            print(f"[warn] importance scoring failed: {e}")

        # Book creation
        book_outcome: dict[str, Any] = {"should_create": False}
        try:
            book_outcome = self.book_creator.run({
                "user_turn": user_message,
                "assistant_turn": reply,
                "recent_context": "",
            })
            if book_outcome.get("should_create"):
                bid, catalog_number = db.insert_book(
                    category=book_outcome["category"],
                    title=book_outcome["title"],
                    content=book_outcome["content"],
                    summary=book_outcome.get("summary"),
                    source_turn_ids=[turn_id],
                )
                # Embed summary (or title+content fallback)
                embed_text = (
                    book_outcome.get("summary")
                    or f"{book_outcome['title']} {book_outcome['content'][:1500]}"
                )
                try:
                    bvec = emb.embed(embed_text)
                    vs.add_book(
                        book_id=bid, embedding=bvec, text=embed_text,
                        metadata={
                            "catalog_number": catalog_number,
                            "category": book_outcome["category"],
                            "title": book_outcome["title"],
                        },
                    )
                except Exception as e:
                    print(f"[warn] book embedding failed: {e}")
                book_outcome["catalog_number"] = catalog_number
                book_outcome["book_id"] = bid
        except Exception as e:
            print(f"[warn] book extraction failed: {e}")

        return {
            "turn_id": turn_id,
            "user_id": user_id,
            "assistant_id": assistant_id,
            "importance": score_result,
            "book": book_outcome,
        }


def build_pipeline(services: AgentServices) -> Pipeline:
    """Construct a Pipeline with all agents wired to the right LLM roles."""
    from src.llm.factory import build_llm

    main_llm = build_llm("main", services.config)
    aux_llm = build_llm("aux", services.config)

    return Pipeline(
        services=services,
        main_agent=MainAgent(main_llm, services),
        book_retriever=BookRetriever(aux_llm, services),
        memory_retriever=MemoryRetriever(aux_llm, services),
        importance_scorer=ImportanceScorer(aux_llm, services),
        book_creator=BookCreator(aux_llm, services),
    )
