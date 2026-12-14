"""Durable local review queue and loopback clip viewer."""
from __future__ import annotations

import argparse
from contextlib import closing
from html import escape
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import secrets
import sqlite3
from threading import Thread
from urllib.parse import parse_qs, quote, unquote, urlsplit

from videomae.event_io import utc_now


ALERT_LABEL = "Review requested"
REVIEW_STATES = {"acknowledged", "dismissed"}


class ReviewQueue:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self.connect()) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS reviews (
                event_id TEXT PRIMARY KEY, evidence TEXT NOT NULL,
                review_status TEXT NOT NULL DEFAULT 'pending', reviewed_at_utc TEXT
            )""")

    def connect(self):
        return sqlite3.connect(self.path, timeout=10)

    def add(self, event, fusion):
        if fusion["decision"] != "human_review":
            return
        evidence = {
            "event_id": event["event_id"],
            "label": ALERT_LABEL,
            "camera_id": event["camera_id"],
            "person_id": event["person_id"],
            "created_at_utc": event["created_at_utc"],
            "trigger_timestamp_sec": event["trigger_timestamp_sec"],
            "pose_evidence_score": fusion["pose_trigger_score"],
            "videomae_concealment_score": fusion["videomae_concealment_probability"],
            "trigger_reasons": event["trigger_reasons"],
            "clip_path": str(Path(event["video_path"]).resolve()),
        }
        with closing(self.connect()) as db, db:
            db.execute("INSERT OR IGNORE INTO reviews(event_id, evidence) VALUES (?, ?)",
                       (event["event_id"], json.dumps(evidence)))

    def list(self):
        with closing(self.connect()) as db:
            rows = db.execute("""SELECT evidence, review_status, reviewed_at_utc
                FROM reviews ORDER BY review_status != 'pending', rowid DESC""").fetchall()
        return [dict(json.loads(item), review_status=status, reviewed_at_utc=reviewed)
                for item, status, reviewed in rows]

    def get(self, event_id):
        with closing(self.connect()) as db:
            row = db.execute("SELECT evidence FROM reviews WHERE event_id = ?", (event_id,)).fetchone()
        return json.loads(row[0]) if row else None

    def update(self, event_id, status):
        if status not in REVIEW_STATES:
            raise ValueError("Invalid review status")
        with closing(self.connect()) as db, db:
            return db.execute("""UPDATE reviews SET review_status = ?, reviewed_at_utc = ?
                WHERE event_id = ? AND review_status = 'pending'""",
                              (status, utc_now(), event_id)).rowcount == 1


STYLE = """
body { font: 16px system-ui, sans-serif; background: #f4f7f9; color: #14253a; margin: 0 }
main { max-width: 1060px; padding: 28px; margin: auto }
h1 { margin: 0 0 24px }
h2 { font-size: 1rem; color: #784200; margin: 0 0 12px }
article { background: white; border: 1px solid #d6dce3; border-radius: 8px;
          padding: 20px; margin-bottom: 16px; overflow-wrap: anywhere }
button, a { font: inherit; color: #164b91; margin-right: .6em }
button { padding: .35em .65em; border: 1px solid #91a7be; border-radius: 4px; background: white }
form { display: inline } p { margin: .65em 0 } small { color: #44586d }
"""


def make_handler(queue):
    csrf = secrets.token_urlsafe(24)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            requested = urlsplit(self.path)
            path = requested.path
            if path.startswith("/clip/"):
                return self.serve_clip(unquote(path.removeprefix("/clip/")), requested.query == "download=1")
            if path != "/":
                return self.send_error(HTTPStatus.NOT_FOUND)
            cards = []
            for row in queue.list():
                event_id = escape(row["event_id"], quote=True)
                clip_url = "/clip/" + quote(row["event_id"], safe="")
                actions = ""
                if row["review_status"] == "pending":
                    actions = f"""<form method="post" action="/review">
                      <input type="hidden" name="csrf" value="{csrf}">
                      <input type="hidden" name="event_id" value="{event_id}">
                      <button name="status" value="acknowledged">Acknowledge</button>
                      <button name="status" value="dismissed">Dismiss</button></form>"""
                cards.append(f"""<article><h2>{ALERT_LABEL} · {row['review_status'].title()}</h2>
                  <p>Camera {escape(row['camera_id'])} · Track {row['person_id']} ·
                  {escape(row['created_at_utc'])} · Source {row['trigger_timestamp_sec']:.2f} s</p>
                  <p>Pose evidence {row['pose_evidence_score']:.2f} ·
                  VideoMAE concealment {row['videomae_concealment_score']:.3f}</p>
                  <p>{escape(' | '.join(row['trigger_reasons']))}</p>
                  <p><a href="{clip_url}">Open clip</a>
                  <a href="{clip_url}?download=1">Download MP4</a>{actions}</p>
                  <small>{event_id}<br>{escape(row['clip_path'])}</small></article>""")
            content = "".join(cards) or "<p>No alerts.</p>"
            body = (f'<!doctype html><html lang="en"><meta charset="utf-8">'
                    f'<meta name="viewport" content="width=device-width,initial-scale=1">'
                    f'<title>Local CCTV review</title><style>{STYLE}</style>'
                    f'<main><h1>Local CCTV review</h1>{content}</main></html>').encode()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            if self.path != "/review":
                return self.send_error(HTTPStatus.NOT_FOUND)
            length = self.headers.get("Content-Length", "")
            if not length.isdecimal() or not 0 < int(length) <= 4096:
                return self.send_error(HTTPStatus.BAD_REQUEST)
            fields = parse_qs(self.rfile.read(int(length)).decode("utf-8", errors="replace"))
            if not secrets.compare_digest(fields.get("csrf", [""])[0].encode(), csrf.encode()):
                return self.send_error(HTTPStatus.FORBIDDEN)
            event_id, status = fields.get("event_id", [""])[0], fields.get("status", [""])[0]
            if status not in REVIEW_STATES or queue.get(event_id) is None:
                return self.send_error(HTTPStatus.BAD_REQUEST)
            queue.update(event_id, status)
            self.send_response(HTTPStatus.SEE_OTHER)
            self.send_header("Location", "/")
            self.end_headers()

        def serve_clip(self, event_id, download=False):
            row = queue.get(event_id)
            if row is None:
                return self.send_error(HTTPStatus.NOT_FOUND)
            try:
                video = Path(row["clip_path"]).open("rb")
            except OSError:
                return self.send_error(HTTPStatus.NOT_FOUND)
            with video:
                size = video.seek(0, 2)
                if not size:
                    return self.send_error(HTTPStatus.NOT_FOUND)
                start, end = 0, size - 1
                requested = self.headers.get("Range")
                if requested:
                    span = re.fullmatch(r"bytes=(\d*)-(\d*)", requested)
                    if not span or not any(span.groups()):
                        return self.send_error(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    first, last = span.groups()
                    if first:
                        start = int(first)
                        if last:
                            end = min(end, int(last))
                    else:
                        start = max(0, size - int(last))
                    if start > end:
                        return self.send_error(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                self.send_response(HTTPStatus.PARTIAL_CONTENT if requested else HTTPStatus.OK)
                self.send_header("Content-Type", "video/mp4")
                if download:
                    self.send_header("Content-Disposition", "attachment; filename*=UTF-8''" + quote(event_id) + ".mp4")
                self.send_header("Accept-Ranges", "bytes")
                remaining = end - start + 1
                self.send_header("Content-Length", str(remaining))
                if requested:
                    self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                self.end_headers()
                video.seek(start)
                try:
                    while remaining and (chunk := video.read(min(remaining, 64 * 1024))):
                        self.wfile.write(chunk)
                        remaining -= len(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    pass

    return Handler


def start_review_server(queue, port=0):
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(queue))
    Thread(target=server.serve_forever, kwargs={"poll_interval": 0.2}, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_port}/"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events-dir", required=True, type=Path)
    parser.add_argument("--port", default=8765, type=int)
    args = parser.parse_args()
    queue = ReviewQueue(args.events_dir / "review.sqlite3")
    with ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(queue)) as server:
        print(f"Review list http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
