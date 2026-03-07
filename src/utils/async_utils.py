"""
Utility to run async coroutines from synchronous code.
Compatible with Streamlit Community Cloud (which runs its own event loop).
"""

import asyncio
import concurrent.futures


def async_run(coro):
    """
    Run an async coroutine from sync code.

    Handles the case where an event loop is already running
    (common in Streamlit Community Cloud) by using a new thread.
    """
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        # No event loop running — safe to use asyncio.run()
        return asyncio.run(coro)

    # Event loop already running (Streamlit) — run in a new thread
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(asyncio.run, coro)
        return future.result(timeout=60)