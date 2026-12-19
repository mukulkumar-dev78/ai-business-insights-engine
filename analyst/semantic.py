"""Semantic layer: turns the YAML config into safe, reusable DuckDB queries.

Every metric = SUM(numerator) / SUM(denominator). Engines downstream only ever
see three columns per (week, segment): num, den, value. That is what makes the
whole analyst domain-agnostic.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from pathlib import Path

import duckdb
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class Metric:
    key: str
    label: str
    numerator: str
    denominator: str | None = None
    format: str = "num"
    higher_is_better: bool = True
    drivers: dict = field(default_factory=dict)
    min_abs_change: float = 0.0       # moves smaller than this are never alerts
    denominator_unit: str | None = None   # what the denominator counts, e.g. "delivered orders"

    @property
    def is_ratio(self) -> bool:
        return self.denominator is not None


@dataclass
class Dimension:
    key: str
    label: str
    parent: str | None = None
    max_segments: int | None = None


class Dataset:
    """A business dataset described by a config file."""

    def __init__(self, config_path: str | Path, frame: pd.DataFrame | None = None):
        config_path = Path(config_path)
        if not config_path.is_absolute():
            config_path = ROOT / config_path
        self.config_path = config_path
        self.cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        self.name = self.cfg["name"]
        self.description = self.cfg.get("description", "").strip()
        self.currency = self.cfg.get("currency", "")
        self.time_col = self.cfg["time_column"]
        self.min_history = int(self.cfg.get("min_history_weeks", 8))
        self.metrics = {k: Metric(key=k, **v) for k, v in self.cfg["metrics"].items()}
        self.dimensions = {k: Dimension(key=k, **v) for k, v in self.cfg["dimensions"].items()}
        self.watch = self.cfg.get("watch", list(self.metrics))

        self.con = duckdb.connect()
        self.con.execute("SET enable_progress_bar = false")
        self._local = threading.local()   # one cursor per thread: the web app runs reruns in parallel
        if frame is None:
            frame = pd.read_parquet(ROOT / self.cfg["data"])
        self.load_frame(frame)

    # ------------------------------------------------------------------ data
    def load_frame(self, frame: pd.DataFrame) -> None:
        """(Re)load the fact table. Used by the evaluation harness to plant anomalies."""
        frame = frame.copy()
        frame[self.time_col] = pd.to_datetime(frame[self.time_col])
        self.frame = frame
        self.con.register("fact_df", frame)
        self.con.execute("CREATE OR REPLACE TABLE fact AS SELECT * FROM fact_df")
        self.con.unregister("fact_df")
        # full calendar of weeks: a week with no rows (e.g. shop closed) is a real zero, not a gap
        first, last = frame[self.time_col].min(), frame[self.time_col].max()
        self.weeks = list(pd.date_range(first, last, freq="7D"))
        # Separate sandbox for agent-written SQL: no file system access, config locked.
        self.sandbox = duckdb.connect(config={"enable_external_access": False})
        self.sandbox.register("fact_df", frame)
        self.sandbox.execute("CREATE TABLE fact AS SELECT * FROM fact_df")
        self.sandbox.unregister("fact_df")
        self.sandbox.execute("SET lock_configuration = true")

    # --------------------------------------------------------------- queries
    def _cur(self, sandbox: bool = False) -> duckdb.DuckDBPyConnection:
        """A cursor for the current thread. A DuckDB connection serves one call at a time;
        cursors share the same in-memory database, so parallel requests never collide."""
        con = self.sandbox if sandbox else self.con
        key = "sandbox" if sandbox else "main"
        cached = getattr(self._local, key, None)
        if cached is None or cached[0] is not con:     # (re)create after load_frame swaps connections
            cur = con.cursor()
            if not sandbox:   # cosmetic; the sandbox keeps its locked configuration
                cur.execute("SET enable_progress_bar = false")
            cached = (con, cur)
            setattr(self._local, key, cached)
        return cached[1]

    def _exprs(self, m: Metric) -> tuple[str, str]:
        return f"SUM({m.numerator})", f"SUM({m.denominator})" if m.denominator else "NULL"

    def _where(self, filters: dict | None) -> tuple[str, list]:
        if not filters:
            return "", []
        parts, params = [], []
        for col, val in filters.items():
            self._check_dim(col)
            parts.append(f'"{col}" = ?')
            params.append(val)
        return "WHERE " + " AND ".join(parts), params

    def _check_dim(self, col: str) -> None:
        if col not in self.dimensions:
            raise ValueError(f"Unknown dimension '{col}'. Known: {list(self.dimensions)}")

    def series(self, metric: str, filters: dict | None = None) -> pd.DataFrame:
        """Weekly series for one metric: columns week, num, den, value."""
        m = self.metrics[metric]
        num, den = self._exprs(m)
        where, params = self._where(filters)
        df = self._cur().execute(
            f'SELECT "{self.time_col}" AS week, {num} AS num, {den} AS den '
            f"FROM fact {where} GROUP BY 1 ORDER BY 1", params).df()
        # make sure every week exists (a segment can have zero orders in a week)
        df = pd.DataFrame({"week": self.weeks}).merge(df, on="week", how="left")
        df["num"] = df["num"].fillna(0.0).astype(float)
        if m.is_ratio:
            df["den"] = df["den"].fillna(0.0).astype(float)
            df["value"] = df["num"] / df["den"].where(df["den"] > 0)
        else:
            df["den"] = float("nan")
            df["value"] = df["num"]
        return df

    def breakdown(self, metric: str, dimension: str, weeks: list,
                  filters: dict | None = None) -> pd.DataFrame:
        """num/den per segment of `dimension`, summed over `weeks`.

        High-cardinality dimensions are capped at max_segments (by overall size);
        the rest is grouped as 'Other' so tiny segments do not create noise.
        """
        self._check_dim(dimension)
        m = self.metrics[metric]
        num, den = self._exprs(m)
        where, params = self._where(filters)
        week_list = ", ".join(f"DATE '{pd.Timestamp(w).date()}'" for w in weeks)
        cond = f'"{self.time_col}" IN ({week_list})'
        where = f"{where} AND {cond}" if where else f"WHERE {cond}"
        seg = self._segment_expr(dimension, metric)
        df = self._cur().execute(
            f"SELECT {seg} AS segment, {num} AS num, {den} AS den "
            f"FROM fact {where} GROUP BY 1", params).df()
        df["segment"] = df["segment"].astype(str)
        df["num"] = df["num"].astype(float)
        df["den"] = df["den"].astype(float) if m.is_ratio else float("nan")
        return df

    def panel(self, metric: str, dimension: str) -> tuple[pd.DataFrame, pd.DataFrame]:
        """num and den as (weeks x segments) tables, in a single query."""
        self._check_dim(dimension)
        m = self.metrics[metric]
        num, den = self._exprs(m)
        seg = self._segment_expr(dimension, metric)
        df = self._cur().execute(
            f'SELECT "{self.time_col}" AS week, {seg} AS segment, {num} AS num, {den} AS den '
            f"FROM fact GROUP BY 1, 2").df()
        df["segment"] = df["segment"].astype(str)
        idx = pd.Index(self.weeks, name="week")
        n = df.pivot(index="week", columns="segment", values="num").reindex(idx).fillna(0.0)
        d = (df.pivot(index="week", columns="segment", values="den").reindex(idx).fillna(0.0)
             if m.is_ratio else n * float("nan"))
        return n.astype(float), d.astype(float)

    def _segment_expr(self, dimension: str, metric: str | None = None) -> str:
        """Segment label; high-cardinality dimensions keep their top segments and fold
        the rest into 'Other'. 'Top' is measured on the metric being analysed (e.g. for
        a cancellation rate: by cancelled value), so a single huge outlier is never
        hidden inside 'Other'."""
        d = self.dimensions[dimension]
        if not d.max_segments:
            return f"COALESCE(CAST(\"{dimension}\" AS VARCHAR), 'unknown')"
        weight = "COUNT(*)"
        if metric:
            m = self.metrics[metric]
            weight = f"SUM(ABS({m.numerator}))"
        top = self._cur().execute(
            f'SELECT "{dimension}" FROM fact WHERE "{dimension}" IS NOT NULL '
            f"GROUP BY 1 ORDER BY {weight} DESC LIMIT {int(d.max_segments)}").df().iloc[:, 0]
        quoted = ", ".join("'" + str(v).replace("'", "''") + "'" for v in top)
        return (f"CASE WHEN \"{dimension}\" IN ({quoted}) "
                f"THEN CAST(\"{dimension}\" AS VARCHAR) ELSE 'Other' END")

    def parent_of(self, dimension: str, segment: str) -> str | None:
        """Parent segment, e.g. customer_state 'SP' -> customer_region 'Southeast'."""
        parent = self.dimensions[dimension].parent
        if not parent:
            return None
        rows = self._cur().execute(
            f'SELECT DISTINCT "{parent}" FROM fact WHERE CAST("{dimension}" AS VARCHAR) = ? LIMIT 1',
            [segment]).fetchall()
        return str(rows[0][0]) if rows else None

    # ------------------------------------------------------------- read-only SQL
    def run_sql(self, sql: str, limit: int = 200) -> pd.DataFrame:
        """Read-only SQL for the Q&A agent.

        Two layers of protection: (1) only one SELECT/WITH statement, wrapped as a
        sub-query so it cannot write; (2) it runs on a sandbox connection that has
        file-system access disabled and its configuration locked.
        """
        cleaned = sql.strip().rstrip(";").strip()
        low = cleaned.lower()
        if ";" in cleaned or not (low.startswith("select") or low.startswith("with")):
            raise ValueError("Only a single SELECT query is allowed.")
        return self._cur(sandbox=True).execute(f"SELECT * FROM ({cleaned}) LIMIT {int(limit)}").df()

    def schema_text(self) -> str:
        cols = self._cur().execute("DESCRIBE fact").df()
        return ", ".join(f"{r.column_name} ({r.column_type})" for r in cols.itertuples())

    # ---------------------------------------------------------------- formatting
    def fmt(self, metric: str, value: float | None) -> str:
        if value is None or pd.isna(value):
            return "n/a"
        f = self.metrics[metric].format
        if f == "money":
            sign = "-" if value < 0 else ""
            return f"{sign}{self.currency}{abs(value):,.0f}"
        if f == "pct":
            return f"{value * 100:.1f}%"
        if f == "int":
            return f"{value:,.0f}"
        return f"{value:,.2f}"
