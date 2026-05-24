"""MemoryRetriever — finds episodic memories relevant to the user's message.

Strategy: time filter (if hint detected) + semantic search, ranked by
decay weight + similarity. Important memories prioritized when ties happen.
"""
from __future__ import annotations

from datetime import datetime, timezone

from src.agents.base import BaseAgent
from src.memory.decay import compute_weight, combined_rank
from src.memory.time_parser import parse_time_hint


SIMILARITY_THRESHOLD = 0.25


class MemoryRetriever(BaseAgent):
    name = "MemoryRetriever"

    def system_prompt(self) -> str:
        return ""

    def run(self, payload: dict) -> dict:
        user_message = payload["user_message"]
        now = datetime.now(timezone.utc)
        k = self.cfg.top_k_memories
        mix = self.cfg.weight_similarity_mix

        # 1) Time-window detection
        time_window = parse_time_hint(user_message, now=now)
        time_filter_applied = time_window is not None

        # 2) Semantic candidate set
        try:
            qvec = self.embedder.embed(user_message)
        except Exception:
            qvec = None

        candidate_ids: dict[int, float] = {}  # id -> similarity

        if qvec is not None:
            sem_results = self.vector_store.search_memories(qvec, k=k * 3)
            for r in sem_results:
                if r["similarity"] < SIMILARITY_THRESHOLD:
                    continue
                try:
                    mid = int(r["id"])
                except (TypeError, ValueError):
                    continue
                candidate_ids[mid] = max(candidate_ids.get(mid, 0.0), r["similarity"])

        # 3) Time-window candidates (important first, then general)
        if time_window is not None:
            start_iso = time_window[0].isoformat(timespec="seconds")
            end_iso = time_window[1].isoformat(timespec="seconds")
            for m in self.db.get_memories_in_range(start_iso, end_iso, important_only=True, limit=20):
                candidate_ids.setdefault(m.id, 0.4)  # time-only match gets modest similarity floor
            for m in self.db.get_memories_in_range(start_iso, end_iso, important_only=False, limit=20):
                candidate_ids.setdefault(m.id, 0.3)

        # 4) Always include some recent important memories as a safety net
        for m in self.db.get_important_memories(limit=5):
            candidate_ids.setdefault(m.id, 0.2)

        if not candidate_ids:
            return {"memories": [], "time_filter_applied": time_filter_applied}

        # 5) Materialize memories and score them
        memories = self.db.get_memories_by_ids(candidate_ids.keys())
        scored = []
        for m in memories:
            weight = compute_weight(
                created_at=m.created_at,
                last_accessed=m.last_accessed,
                importance_score=m.importance_score,
                is_important=m.is_important,
                access_count=m.access_count,
                now=now,
            )
            sim = candidate_ids[m.id]
            rank = combined_rank(weight, sim, mix=mix)
            # Important boost in case of tie
            if m.is_important:
                rank += 0.05
            scored.append((rank, m, sim, weight))

        scored.sort(key=lambda t: t[0], reverse=True)
        top = scored[:k]

        out = []
        for rank, m, sim, weight in top:
            out.append({
                "id": m.id,
                "role": m.role,
                "content": m.content,
                "created_at": m.created_at.isoformat(timespec="seconds"),
                "is_important": m.is_important,
                "importance_score": m.importance_score,
                "weight": weight,
                "similarity": sim,
                "rank": rank,
            })

        return {
            "memories": out,
            "time_filter_applied": time_filter_applied,
        }
