"""Background task processor for async post-processing."""
from __future__ import annotations

import queue
import threading
from typing import Any, Callable


class BackgroundProcessor:
    """Single-threaded background task executor with result queue."""

    def __init__(self):
        self._result_queue: queue.Queue = queue.Queue()
        self._active_thread: threading.Thread | None = None

    def submit(self, func: Callable, *args, **kwargs) -> None:
        """Submit a task to run in background thread.

        If a previous task is still running, waits briefly (non-blocking).
        For CLI use case, tasks are sequential enough that this is fine.
        """
        # Wait for previous task if still running (with timeout to avoid blocking)
        if self._active_thread and self._active_thread.is_alive():
            self._active_thread.join(timeout=0.1)

        def wrapper():
            try:
                result = func(*args, **kwargs)
                self._result_queue.put(("success", result))
            except Exception as e:
                self._result_queue.put(("error", e))

        self._active_thread = threading.Thread(target=wrapper, daemon=True)
        self._active_thread.start()

    def poll_results(self) -> list[tuple[str, Any]]:
        """Non-blocking poll for completed results.

        Returns list of (status, result) tuples where status is "success" or "error".
        """
        results = []
        while not self._result_queue.empty():
            try:
                results.append(self._result_queue.get_nowait())
            except queue.Empty:
                break
        return results

    def wait_all(self, timeout: float = 5.0) -> None:
        """Block until active thread completes (for graceful shutdown)."""
        if self._active_thread and self._active_thread.is_alive():
            self._active_thread.join(timeout=timeout)
