"""Private loopback transport for the browser's real-time generation feed."""

from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from secrets import token_urlsafe
from threading import Lock, Thread
from time import perf_counter
from typing import Iterator, TextIO
from urllib.parse import parse_qs, urlsplit

from .showcase_log import describe


class LiveFeed:
    """Hold published events in order for the browser to read incrementally."""

    def __init__(
        self, log: TextIO, *, readable_log: TextIO | None = None,
        started_at: float | None = None,
    ) -> None:
        self.events: list[dict[str, object]] = []
        self.lock = Lock()
        self.log = log
        self.readable_log = readable_log
        self.started = perf_counter() if started_at is None else started_at

    def publish(self, event: dict[str, object]) -> None:
        with self.lock:
            number = len(self.events) + 1
            elapsed = round((perf_counter() - self.started) * 1000)
            summary, details = describe(event)
            record = {
                "event": number, "run_elapsed_ms": elapsed,
                **event, "summary": summary, "details": details,
            }
            self.log.write(json.dumps(record, allow_nan=False) + "\n")
            self.log.flush()
            if self.readable_log is not None:
                self.readable_log.write(
                    f"[+{elapsed / 1000:08.3f}s #{number:04d}] {summary}\n"
                )
                for line in details:
                    self.readable_log.write(f"    {line}\n")
                self.readable_log.flush()
            self.events.append(record)

    def since(self, after: int) -> list[dict[str, object]]:
        with self.lock:
            return self.events[after:after + 64]


@contextmanager
def serve_live(html: str, feed: LiveFeed) -> Iterator[str]:
    """Serve the live app only on loopback behind an unguessable local URL."""
    live_path = f"/{token_urlsafe(24)}/"
    document = html.encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.headers.get("Host") != host:
                self.send_error(403)
                return
            url = urlsplit(self.path)
            if url.path == live_path:
                self.send_body(document, "text/html; charset=utf-8")
            elif url.path == live_path + "events":
                cursor = parse_qs(url.query).get("after", ["0"])[0]
                try:
                    after = max(0, int(cursor))
                except ValueError:
                    self.send_error(400)
                    return
                events = json.dumps(feed.since(after), allow_nan=False)
                self.send_body(events.encode(), "application/json")
            else:
                self.send_error(404)

        def send_body(self, body: bytes, content_type: str) -> None:
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def log_message(self, fmt: str, *args: object) -> None:
            """Avoid printing one terminal entry per browser poll."""

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        host = f"127.0.0.1:{server.server_port}"
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://{host}{live_path}"
        finally:
            server.shutdown()
            thread.join()
