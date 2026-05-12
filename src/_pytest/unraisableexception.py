from __future__ import annotations

import collections
from collections.abc import Callable
import functools
import gc
import sys
import traceback
from typing import NamedTuple
from typing import TYPE_CHECKING
import warnings

from _pytest.config import Config
from _pytest.nodes import Item
from _pytest.stash import StashKey
from _pytest.tracemalloc import tracemalloc_message
import pytest

if TYPE_CHECKING:
    pass

if sys.version_info < (3, 11):
    from exceptiongroup import ExceptionGroup

# Stash keys
gc_collect_iterations_key = StashKey[int]()
unraisable_exceptions: StashKey[collections.deque[UnraisableMeta | BaseException]] = StashKey()
prev_unraisable_hook_key = StashKey[Callable[[sys.UnraisableHookArgs], object]]()

def gc_collect_harder(iterations: int) -> None:
    for _ in range(iterations):
        gc.collect()

class UnraisableMeta(NamedTuple):
    msg: str
    cause_msg: str
    exc_value: BaseException | None

def collect_unraisable(config: Config) -> None:
    pop_unraisable = config.stash[unraisable_exceptions].pop
    errors: list[pytest.PytestUnraisableExceptionWarning | RuntimeError] = []
    meta = None
    hook_error = None
    try:
        while True:
            try:
                meta = pop_unraisable()
            except IndexError:
                break

            if isinstance(meta, BaseException):
                hook_error = RuntimeError("Failed to process unraisable exception")
                hook_error.__cause__ = meta
                errors.append(hook_error)
                continue

            msg = meta.msg
            try:
                warnings.warn(pytest.PytestUnraisableExceptionWarning(msg))
            except pytest.PytestUnraisableExceptionWarning as e:
                if meta.exc_value is not None:
                    e.args = (meta.cause_msg,)
                    e.__cause__ = meta.exc_value
                errors.append(e)

        if len(errors) == 1:
            raise errors[0]
        if errors:
            raise ExceptionGroup("multiple unraisable exception warnings", errors)
    finally:
        del errors, meta, hook_error

def cleanup(*, config: Config) -> None:
    """Lightweight cleanup called during the normal pytest teardown phase."""
    # Restore the original unraisable hook if stored.
    prev_hook = config.stash.get(prev_unraisable_hook_key)
    if prev_hook is not None:
        sys.unraisablehook = prev_hook
    # Remove stash entries.
    config.stash.pop(unraisable_exceptions, None)
    config.stash.pop(prev_unraisable_hook_key, None)

def unraisable_hook(
    unraisable: sys.UnraisableHookArgs,
    /,
    *,
    append: Callable[[UnraisableMeta | BaseException], object],
) -> None:
    try:
        err_msg = (
            "Exception ignored in" if unraisable.err_msg is None else unraisable.err_msg
        )
        summary = f"{err_msg}: {unraisable.object!r}"
        traceback_message = "\n\n" + "".join(
            traceback.format_exception(
                unraisable.exc_type,
                unraisable.exc_value,
                unraisable.exc_traceback,
            )
        )
        tracemalloc_tb = "\n" + tracemalloc_message(unraisable.object)
        msg = summary + traceback_message + tracemalloc_tb
        cause_msg = summary + tracemalloc_tb

        append(UnraisableMeta(msg=msg, cause_msg=cause_msg, exc_value=unraisable.exc_value))
    except BaseException as e:
        append(e)
        raise

def pytest_configure(config: Config) -> None:
    """Initial configuration: install our unraisable hook and register cleanup."""
    # Store the previous hook for later restoration.
    prev_hook = sys.unraisablehook
    config.stash[prev_unraisable_hook_key] = prev_hook
    deque: collections.deque[UnraisableMeta | BaseException] = collections.deque()
    config.stash[unraisable_exceptions] = deque
    # Register a cleanup that will run after the session; heavy work is done in pytest_unconfigure.
    config.add_cleanup(functools.partial(cleanup, config=config))
    sys.unraisablehook = functools.partial(unraisable_hook, append=deque.append)

def pytest_unconfigure(config: Config) -> None:
    """Run GC and process unraisable exceptions before warnings cleanup."""
    gc_collect_iterations = config.stash.get(gc_collect_iterations_key, 5)
    gc_collect_harder(gc_collect_iterations)
    collect_unraisable(config)

def pytest_unconfigure(config: Config) -> None:
    """Perform garbage collection and process any pending unraisable exceptions before warnings teardown."""
    gc_collect_iterations = config.stash.get(gc_collect_iterations_key, 5)
    gc_collect_harder(gc_collect_iterations)
    collect_unraisable(config)

def pytest_unconfigure(config: Config) -> None:
    """
    Called before the internal cleanup stack is closed. This runs while warning
    filters from the ``warnings`` plugin are still active, ensuring that any
    ResourceWarning emitted during final garbage collection is processed as an
    error if appropriate.
    """
    # Perform the GC collections (default 5 iterations) and process pending unraisables.
    gc_collect_iterations = config.stash.get(gc_collect_iterations_key, 5)
    gc_collect_harder(gc_collect_iterations)
    collect_unraisable(config)

@pytest.hookimpl(trylast=True)
def pytest_runtest_setup(item: Item) -> None:
    collect_unraisable(item.config)

@pytest.hookimpl(trylast=True)
def pytest_runtest_call(item: Item) -> None:
    collect_unraisable(item.config)

@pytest.hookimpl(trylast=True)
def pytest_runtest_teardown(item: Item) -> None:
    collect_unraisable(item.config)
