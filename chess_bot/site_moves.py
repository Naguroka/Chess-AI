from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from typing import Callable, List, Optional
from urllib.parse import urlparse

import requests
import websocket


MOVE_SELECTOR = "wc-simple-move-list span.node-highlight-content"
DEFAULT_ENDPOINTS = ["127.0.0.1:9222", "localhost:9222"]


class ChromeMoveSource:
    """Connect to a Chrome DevTools target and extract SAN moves from the page."""

    def __init__(self, base_domain: str, endpoints: Optional[List[str]] = None, selector: str = MOVE_SELECTOR) -> None:
        self.base_domain = base_domain.lower()
        self.selector = selector
        self.endpoints = endpoints or DEFAULT_ENDPOINTS
        self._socket: Optional[websocket.WebSocket] = None
        self._request_id = 0
        self._lock = threading.Lock()

    def close(self) -> None:
        with self._lock:
            if self._socket:
                try:
                    self._socket.close()
                except Exception:
                    pass
                self._socket = None

    def _match_domain(self, url: str) -> bool:
        parsed = urlparse(url)
        domain = (parsed.netloc or parsed.path).lower()
        return domain.endswith(self.base_domain)

    def _candidate_ws_urls(self) -> List[str]:
        urls: List[str] = []
        for endpoint in self.endpoints:
            try:
                response = requests.get(f"http://{endpoint}/json", timeout=1.0)
                response.raise_for_status()
            except requests.RequestException:
                continue
            for target in response.json():
                if target.get("type") != "page":
                    continue
                if target.get("url") and self._match_domain(target["url"]):
                    ws = target.get("webSocketDebuggerUrl")
                    if ws:
                        urls.append(ws)
        return urls

    def _ensure_connection(self) -> None:
        if self._socket:
            return
        for ws_url in self._candidate_ws_urls():
            try:
                sock = websocket.create_connection(ws_url, timeout=5.0)
                self._socket = sock
                self._request_id = 0
                self._send({"method": "Runtime.enable"})
                return
            except Exception:
                continue
        raise RuntimeError(
            "No Chrome tab matching domain '{}' is available via DevTools."
            .format(self.base_domain)
        )

    def _send(self, payload: dict) -> dict:
        self._request_id += 1
        payload = {"id": self._request_id, **payload}
        assert self._socket is not None
        self._socket.send(json.dumps(payload))
        while True:
            response = json.loads(self._socket.recv())
            if response.get("id") == self._request_id:
                if "error" in response:
                    raise RuntimeError(response["error"].get("message", "Unknown DevTools error"))
                return response

    def get_moves(self) -> List[str]:
        with self._lock:
            self._ensure_connection()
            expression = (
                "Array.from(document.querySelectorAll('" + self.selector + "'))"
                ".map(el => el.textContent.trim()).filter(Boolean);"
            )
            try:
                result = self._send(
                    {
                        "method": "Runtime.evaluate",
                        "params": {"expression": expression, "returnByValue": True},
                    }
                )
            except Exception:
                self.close()
                self._ensure_connection()
                result = self._send(
                    {
                        "method": "Runtime.evaluate",
                        "params": {"expression": expression, "returnByValue": True},
                    }
                )
            value = result.get("result", {}).get("result", {}).get("value", [])
            if not isinstance(value, list):
                return []
            return [str(item).strip() for item in value if isinstance(item, str) and item.strip()]


@dataclass
class SiteMoveWatcher:
    source: ChromeMoveSource
    interval: float = 1.0
    callback: Callable[[List[str]], None] = lambda moves: None

    def __post_init__(self) -> None:
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self.source.close()

    def _run(self) -> None:
        while not self._stop_event.is_set():
            try:
                moves = self.source.get_moves()
                if moves:
                    self.callback(moves)
                else:
                    self.callback([])
            except Exception as exc:
                self.callback([f"__error__::{exc}"])
            finally:
                if self._stop_event.wait(self.interval):
                    break
