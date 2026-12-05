"""Small exponential-backoff retry helper for transient I/O failures."""

import logging
import time
from functools import wraps
from typing import Callable, ParamSpec, TypeVar

P = ParamSpec("P")
R = TypeVar("R")
logger = logging.getLogger(__name__)


def retry(
    *,
    max_attempts: int = 3,
    delay_seconds: float = 1.0,
    backoff_factor: float = 2.0,
    exceptions: tuple[type[Exception], ...] = (Exception,),
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Retry selected failures with exponential delays, then re-raise the last error."""
    if max_attempts < 1:
        raise ValueError("max_attempts должен быть не меньше 1")
    if delay_seconds < 0:
        raise ValueError("delay_seconds не может быть отрицательным")
    if backoff_factor < 1:
        raise ValueError("backoff_factor должен быть не меньше 1")

    def decorate(function: Callable[P, R]) -> Callable[P, R]:
        @wraps(function)
        def wrapped(*args: P.args, **kwargs: P.kwargs) -> R:
            for attempt in range(1, max_attempts + 1):
                try:
                    return function(*args, **kwargs)
                except exceptions:
                    if attempt == max_attempts:
                        raise
                    delay = delay_seconds * backoff_factor ** (attempt - 1)
                    logger.warning(
                        "%s failed (attempt %d/%d); retrying in %.2f seconds",
                        function.__name__,
                        attempt,
                        max_attempts,
                        delay,
                    )
                    time.sleep(delay)
            raise RuntimeError("Недостижимое состояние retry-декоратора")

        return wrapped

    return decorate
