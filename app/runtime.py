"""Request deadlines and bounded off-loop CPU work (ONNX/tokenization only)."""

import asyncio
import contextvars

DEADLINE = contextvars.ContextVar("request_deadline", default=None)
_CPU_SEMAPHORE = asyncio.Semaphore(1)


async def run_cpu(function, *args, **kwargs):
    """Run synchronous embedding/tokenizer work outside the event loop."""
    async with _CPU_SEMAPHORE:
        task = asyncio.create_task(asyncio.to_thread(function, *args, **kwargs))
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            # A Python thread cannot be stopped safely. Keep the single CPU slot
            # until the ONNX operation really finishes, then propagate cancellation.
            while not task.done():
                try:
                    await asyncio.shield(task)
                except asyncio.CancelledError:
                    continue
                except Exception:
                    break
            if not task.cancelled():
                task.exception()
            raise


async def drain(task):
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            continue
    return task.result()


async def cleanup(function, *args, **kwargs):
    """Bounded terminal-state cleanup using an asynchronous repository method."""
    task = asyncio.create_task(function(*args, **kwargs))
    deadline = asyncio.get_running_loop().time() + 5
    current = asyncio.current_task()
    cancelled = False
    timed_out = False
    while not task.done():
        remaining = deadline - asyncio.get_running_loop().time()
        if remaining <= 0:
            timed_out = True
            task.cancel()
            break
        try:
            await asyncio.wait_for(asyncio.shield(task), timeout=remaining)
        except asyncio.CancelledError:
            if current is not None and current.cancelling():
                cancelled = True
                current.uncancel()
                continue
            break
        except TimeoutError:
            if not task.done():
                timed_out = True
                task.cancel()
            break
        except BaseException:
            break

    if not task.done():
        task.add_done_callback(
            lambda completed: None if completed.cancelled() else completed.exception()
        )
    if cancelled:
        if task.done():
            try:
                task.result()
            except BaseException:
                pass
        raise asyncio.CancelledError
    if timed_out:
        if task.done():
            try:
                task.result()
            except BaseException:
                pass
        raise TimeoutError
    return task.result()


async def cancel_task(task):
    if not task.done() and not task.cancelling():
        task.cancel()
    try:
        await drain(task)
    except asyncio.CancelledError as error:
        return error
