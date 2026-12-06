from __future__ import annotations

from collections import deque
import threading
import time
from typing import Any, Callable, Deque, Dict, List, Optional


MetricsCallback = Callable[[Dict[str, Any]], None]


class TrainingController:
    """
    Thread-safe training lifecycle controller supporting pause/resume/stop coordination
    and live metrics broadcasting to WebSocket/log listeners.
    """

    def __init__(
        self,
        on_metrics: Optional[MetricsCallback] = None,
        history_maxlen: int = 2000,
    ) -> None:
        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)

        self._pause_requested = False
        self._stop_requested = False

        self._state: str = "idle"
        self._stage: Optional[int] = None
        self._phase: Optional[str] = None
        self._global_step: int = 0
        self._total_steps: int = 0
        self._error: Optional[str] = None
        self._updated_at: float = time.time()
        self._extra: Dict[str, Any] = {}

        self._last_metrics: Optional[Dict[str, Any]] = None
        self._history: Deque[Dict[str, Any]] = deque(maxlen=history_maxlen)
        self._listeners: List[MetricsCallback] = []
        if on_metrics is not None:
            self._listeners.append(on_metrics)

    def reset(self) -> None:
        with self._cond:
            self._pause_requested = False
            self._stop_requested = False
            self._state = "idle"
            self._error = None
            self._updated_at = time.time()
            self._cond.notify_all()

    def add_listener(self, callback: MetricsCallback) -> None:
        with self._lock:
            if callback not in self._listeners:
                self._listeners.append(callback)

    def remove_listener(self, callback: MetricsCallback) -> None:
        with self._lock:
            self._listeners = [cb for cb in self._listeners if cb is not callback]

    def request_pause(self) -> None:
        with self._cond:
            self._pause_requested = True
            self._updated_at = time.time()
            self._cond.notify_all()

    def request_resume(self) -> None:
        with self._cond:
            self._pause_requested = False
            self._updated_at = time.time()
            self._cond.notify_all()

    def request_stop(self) -> None:
        with self._cond:
            self._stop_requested = True
            if self._state in ("running", "paused", "pausing", "starting"):
                self._state = "stopping"
            self._updated_at = time.time()
            self._cond.notify_all()

    def is_pause_requested(self) -> bool:
        with self._lock:
            return self._pause_requested

    def is_stop_requested(self) -> bool:
        with self._lock:
            return self._stop_requested

    def wait_if_paused(self, on_pause: Optional[Callable[[], None]] = None) -> bool:
        """
        Check pause/stop flags at a step boundary.

        - If stop is requested, returns True immediately.
        - If pause is requested, invokes `on_pause()` once (e.g. to save an immediate
          checkpoint) BEFORE transitioning to `"paused"`, then blocks until resumed or stopped.
        - Returns True if training should stop, False if it should continue.
        """
        with self._cond:
            if self._stop_requested:
                return True
            if not self._pause_requested:
                return False
            prev_state = self._state
            self._state = "pausing"
            self._updated_at = time.time()

        if on_pause is not None:
            on_pause()

        with self._cond:
            if not self._stop_requested and self._pause_requested:
                self._state = "paused"
                self._updated_at = time.time()
                self._cond.notify_all()
            while self._pause_requested and not self._stop_requested:
                self._cond.wait(timeout=0.1)
            self._updated_at = time.time()
            if self._stop_requested:
                self._state = "stopping"
                return True
            self._state = prev_state if prev_state in ("running", "starting") else "running"
            return False

    def set_state(
        self,
        state: str,
        stage: Optional[int] = None,
        phase: Optional[str] = None,
        global_step: Optional[int] = None,
        total_steps: Optional[int] = None,
        error: Optional[str] = None,
        **extra: Any,
    ) -> None:
        with self._cond:
            self._state = state
            if stage is not None:
                self._stage = int(stage)
            if phase is not None:
                self._phase = str(phase)
            if global_step is not None:
                self._global_step = int(global_step)
            if total_steps is not None:
                self._total_steps = int(total_steps)
            if error is not None or state != "error":
                self._error = error
            if extra:
                self._extra.update(extra)
            self._updated_at = time.time()
            self._cond.notify_all()

    def emit_metrics(self, metrics: Dict[str, Any]) -> None:
        payload = dict(metrics)
        payload.setdefault("timestamp", time.time())
        with self._lock:
            self._last_metrics = payload
            self._history.append(payload)
            if "step" in payload:
                self._global_step = int(payload["step"])
            elif "global_step" in payload:
                self._global_step = int(payload["global_step"])
            if "stage" in payload:
                self._stage = int(payload["stage"])
            if "phase" in payload:
                self._phase = str(payload["phase"])
            if "total_steps" in payload:
                self._total_steps = int(payload["total_steps"])
            self._updated_at = time.time()
            listeners = list(self._listeners)

        for cb in listeners:
            try:
                cb(payload)
            except Exception:
                pass

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "state": self._state,
                "stage": self._stage,
                "phase": self._phase,
                "global_step": self._global_step,
                "total_steps": self._total_steps,
                "pause_requested": self._pause_requested,
                "stop_requested": self._stop_requested,
                "error": self._error,
                "updated_at": self._updated_at,
                "last_metrics": dict(self._last_metrics) if self._last_metrics is not None else None,
                **self._extra,
            }

    def get_metrics_history(self, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        with self._lock:
            items = list(self._history)
        if limit is not None and limit > 0:
            return items[-limit:]
        return items
