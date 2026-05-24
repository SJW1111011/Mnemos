"""Tests for BackgroundProcessor."""
from __future__ import annotations

import time

from src.orchestration.background import BackgroundProcessor


def test_submit_and_poll():
    bp = BackgroundProcessor()

    def slow_task(x):
        time.sleep(0.1)
        return x * 2

    bp.submit(slow_task, 5)

    # Immediately poll - should be empty
    assert bp.poll_results() == []

    # Wait and poll again
    time.sleep(0.2)
    results = bp.poll_results()
    assert len(results) == 1
    assert results[0] == ("success", 10)


def test_error_handling():
    bp = BackgroundProcessor()

    def failing_task():
        raise ValueError("test error")

    bp.submit(failing_task)
    time.sleep(0.1)

    results = bp.poll_results()
    assert len(results) == 1
    status, error = results[0]
    assert status == "error"
    assert isinstance(error, ValueError)


def test_sequential_tasks():
    bp = BackgroundProcessor()

    bp.submit(lambda: "first")
    bp.submit(lambda: "second")

    time.sleep(0.1)
    results = bp.poll_results()

    # Both should complete
    assert len(results) == 2
    assert results[0][1] == "first"
    assert results[1][1] == "second"


def test_wait_all():
    bp = BackgroundProcessor()

    def slow_task():
        time.sleep(0.2)
        return "done"

    bp.submit(slow_task)

    # wait_all should block until completion
    bp.wait_all(timeout=1.0)

    results = bp.poll_results()
    assert len(results) == 1
    assert results[0] == ("success", "done")
