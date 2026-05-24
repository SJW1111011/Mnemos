"""Weight decay formulas for memory retrieval ranking.

Pure functions — no I/O, no DB access. Easy to unit-test.
"""
from __future__ import annotations

from datetime import datetime, timezone


HALF_LIFE_NORMAL_DAYS = 30.0
HALF_LIFE_IMPORTANT_DAYS = 180.0
ACCESS_BOOST_PER_HIT = 0.05
ACCESS_BOOST_CAP = 0.30
IMPORTANCE_FLOOR = 0.20

# Archive thresholds (Phase 2.8)
ARCHIVE_WEIGHT_THRESHOLD = 0.05      # 权重低于此值候选归档
ARCHIVE_MIN_AGE_DAYS = 90.0          # 至少 90 天未创建/访问
ARCHIVE_PROTECT_IMPORTANT = True     # 重要回忆永不自动归档


def _age_days(later: datetime, earlier: datetime) -> float:
    return (later - earlier).total_seconds() / 86400.0


def compute_weight(
    *,
    created_at: datetime,
    last_accessed: datetime | None,
    importance_score: float,
    is_important: bool,
    access_count: int,
    now: datetime | None = None,
) -> float:
    """Returns a weight in [0, 1]. Higher = more relevant for retrieval.

    Components:
      - base exponential decay from creation, half-life depends on importance
      - recency boost: partial refresh if memory has been accessed recently
      - access count boost: capped additive bonus per access
      - importance scaling: continuous score in [0,1] scales final weight
      - importance floor: important memories never drop below IMPORTANCE_FLOOR
    """
    if now is None:
        now = datetime.now(timezone.utc)

    half_life = HALF_LIFE_IMPORTANT_DAYS if is_important else HALF_LIFE_NORMAL_DAYS
    age = max(0.0, _age_days(now, created_at))
    base = 0.5 ** (age / half_life)

    if last_accessed is not None:
        recency = 0.5 ** (max(0.0, _age_days(now, last_accessed)) / (half_life * 0.5))
        base = max(base, 0.6 * recency)

    boost = min(access_count * ACCESS_BOOST_PER_HIT, ACCESS_BOOST_CAP)

    # Continuous importance scaling: importance_score=1 keeps full weight,
    # importance_score=0 halves it.
    score = (base + boost) * (0.5 + 0.5 * max(0.0, min(1.0, importance_score)))

    if is_important:
        score = max(score, IMPORTANCE_FLOOR)

    return min(score, 1.0)


def combined_rank(
    weight: float, similarity: float, mix: float = 0.5
) -> float:
    """Final retrieval ranking: linear mix of decay weight and semantic similarity."""
    mix = max(0.0, min(1.0, mix))
    return mix * weight + (1 - mix) * similarity
