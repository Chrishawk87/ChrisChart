"""Closed count bars, kept across a restart.

Chris: "everytime i reset or restart the page all the ticks charts
candles disappear and i have to start over from scratch".

WHY THEY WERE NOT KEPT, AND WHY THAT WAS ONLY HALF RIGHT.

The tick and fused builders were deliberately left in memory. The
reason given was sound: a count bar is defined by the prints that
built it, so a HALF-BUILT bar cannot be resumed from a disk row --
it would come back as a bar of the wrong length wearing the right
label, and every count and accumulator inside it would be a lie.

But that argument is about the bar still forming. A CLOSED bar is
finished: its open, high, low, close, volume, prints and
accumulators are final and will never change again. There is
nothing to resume. Keeping those costs nothing in correctness and
is the difference between coming back to your chart and coming
back to an empty one -- which, on a service that redeploys every
time a patch lands, was happening several times a day.

SO ONLY CLOSED BARS ARE KEPT, and the forming one is never
written. After a restart the chart has its history back and one
partial candle fills in from the live tape, which is exactly what
a time-bar chart does and for the same reason.

ROWS, NOT OBJECTS. What goes to disk is the dict the chart is
already served -- `to_dict()` -- and what comes back is that same
dict, handed to `rows()` ahead of this session's own bars. No
builder state is reconstructed, because reconstructing it is the
thing that cannot be done honestly. A restored bar can be drawn
and read; it cannot be resumed, and nothing asks it to be.

WRITING NEVER TOUCHES THE INGEST THREAD. `save` is a queue put and
nothing else. A background thread drains the queue in batches, so
a slow disk shows up as bars written late rather than as latency
on the tape -- the feed is the one thing that must not wait.
"""

from __future__ import annotations

import json
import queue
import sqlite3
import threading
import time
from pathlib import Path

# How many closed bars are kept per series. The chart asks for at
# most 500, so this is that with room to spare rather than a
# guess at how much history is interesting.
KEEP_PER_SERIES = 600

# How long the writer waits to gather a batch. Bar closes arrive in
# bursts -- seventeen tick sizes can finish within the same second
# -- and one transaction for the burst is far cheaper than one per
# bar. A quarter second late to disk is invisible; it is only read
# at startup.
FLUSH_S = 0.25

SCHEMA = """
CREATE TABLE IF NOT EXISTS count_bars (
    symbol     TEXT    NOT NULL,
    kind       TEXT    NOT NULL,
    a          INTEGER NOT NULL,
    b          INTEGER NOT NULL,
    start_ts   REAL    NOT NULL,
    payload    TEXT    NOT NULL,
    written_at REAL    NOT NULL,
    PRIMARY KEY (symbol, kind, a, b, start_ts)
);
CREATE INDEX IF NOT EXISTS count_bars_recent
    ON count_bars (symbol, kind, a, b, start_ts DESC);
"""


def series_key(kind: str, a: int, b: int = 0) -> tuple[str, int, int]:
    """One series' identity: what it is and the sizes that define it.

    `a`/`b` are the targets, not a label: a 5,000-print bar and a
    5,000x2,000 fused bar are different series that must never
    share rows, and two builders of the same kind and size are the
    same series whatever they are called elsewhere.
    """
    return (str(kind), int(a), int(b or 0))


class BarStore:
    """Closed count bars on disk, written off the hot path."""

    def __init__(self, path: str | Path = "liqmap.db",
                 keep: int = KEEP_PER_SERIES) -> None:
        self.path = str(path)
        parent = Path(self.path).parent
        if str(parent) not in ("", "."):
            parent.mkdir(parents=True, exist_ok=True)
        self.keep = max(1, int(keep))
        self._q: queue.Queue = queue.Queue(maxsize=20_000)
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._local = threading.local()
        self.written = 0
        self.dropped = 0
        self.errors = 0
        self.last_error = ""
        with self._conn() as c:
            c.executescript(SCHEMA)
        self._t = threading.Thread(target=self._run, name="barstore",
                                   daemon=True)
        self._t.start()

    # ---- connection, one per thread -----------------------------
    def _conn(self) -> sqlite3.Connection:
        c = getattr(self._local, "c", None)
        if c is None:
            c = sqlite3.connect(self.path, timeout=30.0,
                                check_same_thread=False)
            c.row_factory = sqlite3.Row
            c.execute("PRAGMA journal_mode=WAL")
            c.execute("PRAGMA synchronous=NORMAL")
            self._local.c = c
        return c

    # ---- the hot path -------------------------------------------
    def save(self, symbol: str, kind: str, a: int, b: int,
             row: dict) -> None:
        """Queue one CLOSED bar. Returns immediately, always.

        A FULL QUEUE DROPS THE BAR rather than blocking. This is
        called from the thread that feeds the tape: a reader that
        cannot keep up must cost history, never prints. The drop is
        counted so it is visible rather than silent.
        """
        if not row:
            return
        try:
            self._q.put_nowait(
                (str(symbol), str(kind), int(a), int(b or 0),
                 float(row.get("ts") or 0.0), row))
        except queue.Full:
            self.dropped += 1

    # ---- the writer ---------------------------------------------
    def _run(self) -> None:
        while not self._stop.is_set():
            batch = []
            try:
                batch.append(self._q.get(timeout=0.5))
            except queue.Empty:
                continue
            deadline = time.time() + FLUSH_S
            while time.time() < deadline and len(batch) < 500:
                try:
                    batch.append(self._q.get_nowait())
                except queue.Empty:
                    break
            self._write(batch)

    def _write(self, batch: list) -> None:
        if not batch:
            return
        now = time.time()
        rows = [(sym, kind, a, b, ts, json.dumps(row), now)
                for sym, kind, a, b, ts, row in batch]
        try:
            with self._lock:
                c = self._conn()
                with c:
                    c.executemany(
                        "INSERT OR REPLACE INTO count_bars"
                        " (symbol, kind, a, b, start_ts, payload,"
                        "  written_at) VALUES (?,?,?,?,?,?,?)", rows)
                # FROM `batch`, NOT `rows`. `rows` carries the
                # serialised payload and the timestamp as well, so
                # unpacking it six ways raised -- and because the
                # insert had already committed, the symptom was a
                # file that grew forever while every bar was
                # stored correctly. The counter said `written: 0`
                # and nothing else did.
                self._prune({(s, k, a, b)
                             for s, k, a, b, _ts, _row in batch})
            self.written += len(rows)
        except Exception as exc:                        # noqa: BLE001
            # A FAILED WRITE IS LOST HISTORY, NOT A STOPPED FEED.
            self.errors += 1
            self.last_error = f"{type(exc).__name__}: {exc}"

    def _prune(self, series: set) -> None:
        """Hold `keep` per series, so the file cannot grow forever."""
        c = self._conn()
        with c:
            for sym, kind, a, b in series:
                c.execute(
                    "DELETE FROM count_bars WHERE symbol=? AND kind=?"
                    " AND a=? AND b=? AND start_ts NOT IN ("
                    "  SELECT start_ts FROM count_bars WHERE symbol=?"
                    "  AND kind=? AND a=? AND b=?"
                    "  ORDER BY start_ts DESC LIMIT ?)",
                    (sym, kind, a, b, sym, kind, a, b, self.keep))

    # ---- reading ------------------------------------------------
    def load(self, symbol: str, kind: str, a: int, b: int = 0,
             limit: int = KEEP_PER_SERIES) -> list[dict]:
        """The newest closed bars for one series, OLDEST FIRST.

        Oldest first because that is the order `rows()` returns and
        the order every reader downstream assumes -- handing back
        newest-first would put a reversed chart on the screen after
        a restart and nowhere else, which is the kind of bug that
        survives a long time.
        """
        try:
            with self._lock:
                rows = self._conn().execute(
                    "SELECT payload FROM count_bars WHERE symbol=?"
                    " AND kind=? AND a=? AND b=?"
                    " ORDER BY start_ts DESC LIMIT ?",
                    (str(symbol), str(kind), int(a), int(b or 0),
                     max(1, int(limit)))).fetchall()
        except Exception as exc:                        # noqa: BLE001
            self.errors += 1
            self.last_error = f"{type(exc).__name__}: {exc}"
            return []
        out = []
        for r in reversed(rows):
            try:
                d = json.loads(r["payload"])
            except Exception:                           # noqa: BLE001
                continue
            if isinstance(d, dict):
                # IT CAME BACK CLOSED, and it says so. A restored
                # row that looked live would be drawn as the bar in
                # progress and read as the current candle.
                d["closed"] = True
                d["live"] = False
                d["restored"] = True
                out.append(d)
        return out

    def counts(self) -> dict:
        """What is on disk, for the diagnostics panel."""
        try:
            with self._lock:
                rows = self._conn().execute(
                    "SELECT kind, a, b, COUNT(*) n FROM count_bars"
                    " GROUP BY kind, a, b").fetchall()
            return {f"{r['kind']}:{r['a']}x{r['b']}": int(r["n"])
                    for r in rows}
        except Exception:                               # noqa: BLE001
            return {}

    def stop(self) -> None:
        self._stop.set()

    def flush(self, timeout: float = 5.0) -> None:
        """Wait for the queue to drain. For tests and shutdown."""
        end = time.time() + float(timeout)
        while time.time() < end and not self._q.empty():
            time.sleep(0.01)
        time.sleep(FLUSH_S + 0.1)
