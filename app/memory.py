from contextvars import ContextVar
from dataclasses import dataclass, field
from threading import RLock


@dataclass
class Session:
    order_id: str = ""
    topic: str = ""
    pending: bool = False
    reason: str = ""
    conditions: dict[str, bool] = field(default_factory=dict)
    waiting: str = ""
    lock: RLock = field(default_factory=RLock)


sessions: dict[str, Session] = {}
current: ContextVar[Session] = ContextVar("current")
