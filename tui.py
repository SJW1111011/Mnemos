"""TUI entry point for AI Memory System.

Run: python tui.py
"""
import sys
import io

# Ensure UTF-8 output on Windows console
if sys.platform == "win32":
    try:
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")
    except Exception:
        pass

from src.ui.app import run_tui

if __name__ == "__main__":
    run_tui()
