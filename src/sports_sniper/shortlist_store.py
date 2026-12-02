"""Isolated append-only SQLite evidence for the frozen shortlist."""
from __future__ import annotations

import json
from pathlib import Path
import sqlite3

from sports_sniper.config import ROOT

FOLDER = ROOT / "data" / "sniper_shortlist"
DB = FOLDER / "trial.db"
REGISTRATION = FOLDER / "registration.json"
TABLES = ("decisions", "attempts", "observations", "account_checks", "closes", "results", "forecast_seen")
SCHEMA = """
CREATE TABLE IF NOT EXISTS forecast_seen (
 fingerprint TEXT PRIMARY KEY, first_seen TEXT NOT NULL, payload TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS decisions (
 id INTEGER PRIMARY KEY, registration TEXT NOT NULL, event_id TEXT NOT NULL,
 player_key TEXT NOT NULL, market TEXT NOT NULL, captured_at TEXT NOT NULL, payload TEXT NOT NULL,
 UNIQUE(registration,event_id,player_key,market));
CREATE TABLE IF NOT EXISTS attempts (
 id INTEGER PRIMARY KEY, decision_id INTEGER NOT NULL REFERENCES decisions(id), side TEXT NOT NULL,
 attempted_at TEXT NOT NULL, UNIQUE(decision_id,side));
CREATE TABLE IF NOT EXISTS observations (
 attempt_id INTEGER PRIMARY KEY REFERENCES attempts(id), recorded_at TEXT NOT NULL, payload TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS account_checks (
 id INTEGER PRIMARY KEY, decision_id INTEGER NOT NULL REFERENCES decisions(id), side TEXT NOT NULL,
 checked_at TEXT NOT NULL, recorded_at TEXT NOT NULL, payload TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS closes (
 decision_id INTEGER PRIMARY KEY REFERENCES decisions(id), recorded_at TEXT NOT NULL, payload TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS results (
 decision_id INTEGER PRIMARY KEY REFERENCES decisions(id), recorded_at TEXT NOT NULL, payload TEXT NOT NULL);
"""


def encode(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, default=lambda x: x.isoformat() if hasattr(x,"isoformat") else x.item())


def connect(path=DB, *, readonly=False):
    path = Path(path)
    if readonly:
        conn = sqlite3.connect(path.resolve().as_uri()+"?mode=ro", uri=True, timeout=20)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(path, timeout=20)
        conn.execute("PRAGMA journal_mode=WAL")
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    if not readonly:
        conn.executescript(SCHEMA)
        for table in TABLES:
            for action in ("UPDATE", "DELETE"):
                conn.execute(f"CREATE TRIGGER IF NOT EXISTS immutable_{table}_{action.lower()} BEFORE {action} ON {table} "
                             "BEGIN SELECT RAISE(ABORT,'Shortlist evidence is append-only'); END")
        conn.commit()
    return conn


def rows(conn, sql, params=()):
    out = [dict(r) for r in conn.execute(sql, params)]
    for r in out:
        if r.get("payload") is not None:
            r["payload"] = json.loads(r["payload"])
    return out


def append_decision(conn, registration, offer, predictions, captured_at):
    payload = dict(offer=offer, arms=predictions)
    with conn:
        cur = conn.execute("INSERT OR IGNORE INTO decisions(registration,event_id,player_key,market,captured_at,payload) VALUES(?,?,?,?,?,?)",
                           (registration,offer["event_id"],offer["player_key"],offer["market"],str(captured_at),encode(payload)))
    return cur.lastrowid if cur.rowcount else None


def claim(conn, decision_id, side, now):
    with conn:
        cur = conn.execute("INSERT OR IGNORE INTO attempts(decision_id,side,attempted_at) VALUES(?,?,?)", (decision_id,side,str(now)))
    return cur.lastrowid if cur.rowcount else None


def append_observation(conn, attempt_id, now, payload):
    with conn:
        conn.execute("INSERT INTO observations VALUES(?,?,?)", (attempt_id,str(now),encode(payload)))


def append_final(conn, table, decision_id, now, payload):
    if table not in ("closes", "results"):
        raise ValueError("Not a final evidence table")
    with conn:
        conn.execute(f"INSERT OR IGNORE INTO {table} VALUES(?,?,?)", (decision_id,str(now),encode(payload)))
