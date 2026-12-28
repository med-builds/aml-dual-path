"""SQLite-backed SAR investigation queue and lightweight stdlib HTTP JSON/HTML viewer."""

from __future__ import annotations

import html
import json
import sqlite3
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from aml_dual_path.serving.contracts import SarCase

_CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS sar_cases (
    tx_id INTEGER PRIMARY KEY,
    timestamp_epoch INTEGER NOT NULL,
    from_account TEXT NOT NULL,
    to_account TEXT NOT NULL,
    amount_paid REAL NOT NULL,
    payment_format TEXT NOT NULL,
    m1_score REAL NOT NULL,
    m3_score REAL,
    fused_score REAL NOT NULL,
    escalation_reason TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'OPEN',
    pattern_bucket TEXT,
    shap_json TEXT
);
CREATE INDEX IF NOT EXISTS idx_sar_fused_score ON sar_cases(fused_score DESC);
"""


class SqliteSarStore:
    """Persistent SQLite SAR queue ordered by descending risk score."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.executescript(_CREATE_TABLE_SQL)
        cols = {row[1] for row in self._conn.execute("PRAGMA table_info(sar_cases)").fetchall()}
        if "shap_json" not in cols:
            self._conn.execute("ALTER TABLE sar_cases ADD COLUMN shap_json TEXT")
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def upsert(self, case: SarCase) -> None:
        shap_payload = (
            json.dumps(case.shap_top_features) if case.shap_top_features is not None else None
        )
        self._conn.execute(
            """
            INSERT INTO sar_cases (
                tx_id, timestamp_epoch, from_account, to_account, amount_paid,
                payment_format, m1_score, m3_score, fused_score, escalation_reason,
                status, pattern_bucket, shap_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(tx_id) DO UPDATE SET
                m3_score=excluded.m3_score,
                fused_score=excluded.fused_score,
                escalation_reason=excluded.escalation_reason,
                status=excluded.status,
                shap_json=COALESCE(excluded.shap_json, sar_cases.shap_json)
            """,
            (
                case.tx_id,
                case.timestamp_epoch,
                case.from_account,
                case.to_account,
                case.amount_paid,
                case.payment_format,
                case.m1_score,
                case.m3_score,
                case.fused_score,
                case.escalation_reason,
                case.status,
                case.pattern_bucket,
                shap_payload,
            ),
        )
        self._conn.commit()

    def list_cases(self, limit: int = 50, min_score: float = 0.0) -> list[SarCase]:
        rows = self._conn.execute(
            """
            SELECT tx_id, timestamp_epoch, from_account, to_account, amount_paid,
                   payment_format, m1_score, m3_score, fused_score, escalation_reason,
                   status, pattern_bucket, shap_json
            FROM sar_cases
            WHERE fused_score >= ?
            ORDER BY fused_score DESC
            LIMIT ?
            """,
            (min_score, limit),
        ).fetchall()
        return [
            SarCase(*r[:12], shap_top_features=json.loads(r[12]) if r[12] else None) for r in rows
        ]

    def stats(self) -> dict[str, object]:
        row = self._conn.execute(
            "SELECT COUNT(*), SUM(CASE WHEN m3_score IS NOT NULL THEN 1 ELSE 0 END), "
            "AVG(fused_score), MAX(fused_score) FROM sar_cases"
        ).fetchone()
        by_reason = dict(
            self._conn.execute(
                "SELECT escalation_reason, COUNT(*) FROM sar_cases GROUP BY escalation_reason"
            ).fetchall()
        )
        return {
            "total_cases": int(row[0] or 0),
            "deep_path_enriched": int(row[1] or 0),
            "mean_fused_score": round(float(row[2] or 0.0), 6),
            "max_fused_score": round(float(row[3] or 0.0), 6),
            "by_reason": by_reason,
        }


def render_sar_html(cases: list[SarCase], stats: dict[str, object]) -> str:
    """Render a self-contained HTML analyst investigation view of the SAR queue."""
    rows_html = "\n".join(
        f"<tr><td>{c.tx_id}</td><td>{html.escape(c.from_account)}</td>"
        f"<td>{html.escape(c.to_account)}</td><td>{c.amount_paid:,.2f}</td>"
        f"<td>{html.escape(c.payment_format)}</td><td>{c.m1_score:.4f}</td>"
        f"<td>{f'{c.m3_score:.4f}' if c.m3_score is not None else '—'}</td>"
        f"<td><b>{c.fused_score:.4f}</b></td><td>{html.escape(c.escalation_reason)}</td>"
        f"<td>{html.escape(c.status)}</td></tr>"
        for c in cases
    )
    return (
        "<!doctype html><html><head><meta charset='utf-8'>"
        "<title>AML Dual-Path SAR Investigation Queue</title>"
        "<style>body{font-family:system-ui,sans-serif;margin:24px;color:#111}"
        "table{border-collapse:collapse;width:100%}th,td{border:1px solid #ddd;padding:6px 8px;text-align:left}"
        "th{background:#f4f4f4}</style></head><body>"
        "<h1>AML Dual-Path SAR Investigation Queue</h1>"
        f"<p>Total cases: <b>{stats['total_cases']}</b> | Deep-path enriched: "
        f"<b>{stats['deep_path_enriched']}</b> | Max fused score: <b>{stats['max_fused_score']}</b></p>"
        "<table><thead><tr><th>tx_id</th><th>From</th><th>To</th><th>Amount</th><th>Format</th>"
        "<th>M1</th><th>M3</th><th>Fused</th><th>Reason</th><th>Status</th></tr></thead>"
        f"<tbody>{rows_html}</tbody></table></body></html>"
    )


def build_sar_http_server(
    store: SqliteSarStore, host: str = "127.0.0.1", port: int = 8090
) -> HTTPServer:
    """Create a stdlib HTTPServer exposing ``/`` (HTML) and ``/api/cases`` + ``/api/stats`` (JSON)."""

    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)
            limit = int(qs.get("limit", ["50"])[0])
            min_score = float(qs.get("min_score", ["0.0"])[0])
            if parsed.path == "/api/stats":
                body = json.dumps(store.stats(), indent=2).encode("utf-8")
                self._send(200, "application/json", body)
            elif parsed.path == "/api/cases":
                cases = [asdict(c) for c in store.list_cases(limit=limit, min_score=min_score)]
                self._send(200, "application/json", json.dumps(cases, indent=2).encode("utf-8"))
            else:
                page = render_sar_html(
                    store.list_cases(limit=limit, min_score=min_score), store.stats()
                )
                self._send(200, "text/html; charset=utf-8", page.encode("utf-8"))

        def _send(self, code: int, ctype: str, body: bytes) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            return  # quiet in tests

    return HTTPServer((host, port), _Handler)
