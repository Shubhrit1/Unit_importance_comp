"""SQLite plus CSV storage for every study run."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from heart_units.data import RESULTS_DIR

TABLES = (
    "scenarios",
    "model_scores",
    "coefficients",
    "importances",
    "detection_scores",
    "variable_stats",
    "correlations",
    "theory",
    "change_log",
    "metadata_checks",
    "review_decisions",
    "audit",
    "site_summary",
    "missingness",
    "runtimes",
    "stress_detection",
    "stress_scores",
)

SOURCE_TABLES = {
    "model_scores",
    "coefficients",
    "importances",
    "detection_scores",
    "variable_stats",
    "correlations",
}


def _kind(value: object) -> str:
    if isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)):
        return "INTEGER"
    if isinstance(value, (float, np.floating)):
        return "REAL"
    return "TEXT"


def _quote(name: str) -> str:
    """Quote an identifier. Names such as action and check are SQL keywords."""
    return '"' + str(name).replace('"', '""') + '"'


def _clean(value: object) -> object:
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        return int(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return None if not np.isfinite(number) else number
    if isinstance(value, str):
        return value
    if pd.isna(value):
        return None
    return value


class StudyStore:
    def __init__(self, path: Path | None = None):
        self.path = Path(path) if path else RESULTS_DIR / "study.sqlite"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._ensure()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        return conn

    def _ensure(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    created_at TEXT,
                    n_rows INTEGER,
                    settings_json TEXT,
                    runtime_json TEXT
                )
                """
            )

    def create_run(self, run_id: str, created_at: str, n_rows: int, settings: dict, runtime: dict) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO runs (run_id, created_at, n_rows, settings_json, runtime_json) VALUES (?, ?, ?, ?, ?)",
                (run_id, created_at, int(n_rows), json.dumps(settings), json.dumps(runtime)),
            )

    def write_frame(self, table: str, frame: pd.DataFrame, replace_sql: str | None = None, replace_params: tuple = ()) -> None:
        if frame is None:
            return
        records = frame.to_dict(orient="records")
        columns = list(frame.columns)
        with self._connect() as conn:
            if columns:
                sample = records[0] if records else {column: "" for column in columns}
                declared = ", ".join(f"{_quote(column)} {_kind(sample[column])}" for column in columns)
                conn.execute(f"CREATE TABLE IF NOT EXISTS {_quote(table)} ({declared})")
                existing = {row[1] for row in conn.execute(f"PRAGMA table_info({_quote(table)})")}
                for column in columns:
                    if column not in existing:
                        conn.execute(f"ALTER TABLE {_quote(table)} ADD COLUMN {_quote(column)} {_kind(sample[column])}")
            if replace_sql:
                conn.execute(replace_sql, replace_params)
            if not records:
                return
            columns = list(records[0].keys())
            placeholders = ", ".join("?" for _ in columns)
            sql = f"INSERT INTO {_quote(table)} ({', '.join(_quote(column) for column in columns)}) VALUES ({placeholders})"
            conn.executemany(sql, [tuple(_clean(row[column]) for column in columns) for row in records])

    def read_table(self, table: str, run_id: str | None = None) -> pd.DataFrame:
        with self._connect() as conn:
            names = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if table not in names:
                return pd.DataFrame()
            if run_id is None:
                return pd.read_sql_query(f"SELECT * FROM {table}", conn)
            return pd.read_sql_query(f"SELECT * FROM {table} WHERE run_id = ?", conn, params=(run_id,))

    def list_runs(self) -> pd.DataFrame:
        with self._connect() as conn:
            names = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if "runs" not in names:
                return pd.DataFrame(columns=["run_id", "created_at", "n_rows"])
            frame = pd.read_sql_query(
                "SELECT run_id, created_at, n_rows, settings_json, runtime_json FROM runs ORDER BY created_at DESC",
                conn,
            )
        return frame

    def export_csv(self, run_id: str, folder: Path, extra: dict[str, pd.DataFrame] | None = None) -> Path:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        for table in TABLES:
            frame = self.read_table(table, run_id)
            frame.to_csv(folder / f"{table}.csv", index=False)
        if extra:
            for name, frame in extra.items():
                frame.to_csv(folder / f"{name}.csv", index=False)
        return folder


def write_settings(folder: Path, settings: dict) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    rows = []
    for key, value in settings.items():
        if isinstance(value, (dict, list)):
            text = json.dumps(value)
        else:
            text = "" if value is None else str(value)
        rows.append({"key": key, "value": text})
    pd.DataFrame(rows).to_csv(folder / "settings.csv", index=False)
