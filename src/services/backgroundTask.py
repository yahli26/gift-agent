"""
Background task runner for parallelizing LLM calls with user interaction.
Uses threading to run expensive operations (like keyword extraction)
while the UI remains responsive.
"""

import threading
from typing import Any, Callable, Optional


class BackgroundTask:
    """
    Wraps a function call in a background thread.
    Allows checking completion and retrieving the result.
    """

    def __init__(self):
        self._thread: Optional[threading.Thread] = None
        self._result: Any = None
        self._error: Optional[Exception] = None
        self._done = threading.Event()

    def start(self, fn: Callable, *args, **kwargs) -> "BackgroundTask":
        """Launch fn(*args, **kwargs) in a background thread."""
        self._done.clear()
        self._result = None
        self._error = None

        def _worker():
            try:
                self._result = fn(*args, **kwargs)
            except Exception as e:
                self._error = e
            finally:
                self._done.set()

        self._thread = threading.Thread(target=_worker, daemon=True)
        self._thread.start()
        return self

    @property
    def is_done(self) -> bool:
        return self._done.is_set()

    def wait(self, timeout: float = 30.0) -> Any:
        """
        Block until the background task completes.
        Returns the result or raises the captured exception.
        """
        self._done.wait(timeout=timeout)
        if self._error:
            raise self._error
        return self._result

    @property
    def result(self) -> Any:
        if not self.is_done:
            raise RuntimeError("Task not yet completed. Call wait() first.")
        if self._error:
            raise self._error
        return self._result