"""How far trades ran, and how much heat they took first.

Chris: "my goal was to make between 5 and 10 ticks per trade on
the 5 or 15 minute candle ... it still fills like a guessing
game".

THIS IS THE MEASUREMENT, NOT AN OPINION. For every trade in the
journal it asks three questions of the candles that were stored
while it was open:

    MFE   maximum favourable excursion -- the best the trade ever
          was, in ticks, whether or not it was taken.
    MAE   maximum adverse excursion -- the worst it ever was,
          which is the number a stop has to survive.
    got   what was actually realised at the exit.

`got / MFE` is the efficiency: how much of the move the exit
kept. A book of trades with a good MFE and a poor efficiency is
an exit problem, not an entry problem, and the two are fixed by
opposite changes.

AND THE SAME THREE AT FIXED HORIZONS from the entry -- one, three,
five and fifteen minutes -- which ask a different question:
what was ON OFFER, regardless of when the exit happened. "Was
there ever 10 ticks in it" and "did I take 10 ticks" are not the
same question and the answers point different ways.

WHAT THIS CANNOT TELL YOU. The journal does not record what the
reader said when the trade was opened, so nothing here can be
grouped by the headline. That needs logging from now on; it
cannot be recovered from what is stored.

THE RESOLUTION IS ONE MINUTE, AND IT IS REPORTED, NOT HIDDEN.
`cme_candles` keeps minute bars, so the minute a trade opened in
includes ticks that printed BEFORE the entry, and the minute it
closed in includes ticks after the exit. Both inflate MFE and
MAE. The shorter the trade the worse it is, so every trade
carries the number of whole minutes it actually spanned, and
trades too short for the resolution are counted and reported
separately rather than quietly averaged in with the rest.

IT READS. It opens the database read-only, runs SELECTs, and
prints. It takes no trade, closes no trade and writes no row.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field

# ES is a quarter-point tick. Every number out of this module is
# in ticks, because that is the unit the target is set in.
TICK = 0.25

# Minutes from the entry at which "what was on offer" is asked.
HORIZONS = (1, 3, 5, 15)

# The targets being tested. Chris: "between 5 and 10 ticks".
TARGETS = (5.0, 10.0)

# A trade spanning fewer whole minutes than this is below the
# stored resolution: its MFE and MAE are mostly made of ticks
# that printed outside the trade. Counted, reported, and kept out
# of the headline averages.
MIN_MINUTES = 2


def _f(v, default: float = 0.0) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


@dataclass
class Trade:
    """One journal row, with its excursions measured."""

    tid: int
    coin: str
    side: str
    strategy: str
    opened_ts: float
    open_px: float
    closed_ts: float
    close_px: float
    minutes: int = 0
    got: float = 0.0            # realised, in ticks, signed by side
    mfe: float = 0.0            # best it ever was, in ticks
    mae: float = 0.0            # worst it ever was, in ticks (>= 0)
    at: dict = field(default_factory=dict)   # horizon -> (mfe, mae)
    hit: dict = field(default_factory=dict)  # target -> minutes, or None
    heat: dict = field(default_factory=dict)  # target -> MAE before it hit

    @property
    def long(self) -> bool:
        return self.side.strip().lower() in ("buy", "long", "b", "bid")

    @property
    def closed(self) -> bool:
        return self.closed_ts > 0 and self.close_px > 0

    @property
    def usable(self) -> bool:
        """Long enough for minute candles to mean anything."""
        return self.minutes >= MIN_MINUTES


def _excursion(long: bool, entry: float, high: float, low: float
               ) -> tuple[float, float]:
    """(favourable, adverse) from one high/low, in ticks.

    ADVERSE IS RETURNED POSITIVE. A stop is a distance, and a
    column of negative numbers that are really distances is read
    wrong once and then trusted.
    """
    if long:
        return (high - entry) / TICK, (entry - low) / TICK
    return (entry - low) / TICK, (high - entry) / TICK


def measure(t: Trade, candles: list) -> Trade:
    """Fill in a trade's excursions from the minute bars it spanned.

    `candles` is (start_ts, high, low) OLDEST FIRST, already cut
    to the trade's own window.
    """
    if t.closed:
        t.got = ((t.close_px - t.open_px) if t.long
                 else (t.open_px - t.close_px)) / TICK
    t.minutes = len(candles)
    if not candles:
        return t

    best = worst = 0.0
    for start, high, low in candles:
        up, dn = _excursion(t.long, t.open_px, high, low)
        best = max(best, up)
        worst = max(worst, dn)
    t.mfe, t.mae = best, worst

    # WHAT WAS ON OFFER, at each horizon from the entry.
    for h in HORIZONS:
        cut = t.opened_ts + h * 60.0
        up = dn = 0.0
        for start, high, low in candles:
            if start >= cut:
                break
            a, b = _excursion(t.long, t.open_px, high, low)
            up, dn = max(up, a), max(dn, b)
        t.at[h] = (up, dn)

    # HOW LONG TO THE TARGET, AND WHAT IT COST TO WAIT.
    #
    # The heat is the adverse excursion UP TO AND INCLUDING the
    # minute the target was first reached -- which is the number
    # a stop has to survive to collect that target. Measuring it
    # over the whole trade instead would charge the stop for heat
    # that arrived after the money was already there.
    for target in TARGETS:
        dn = 0.0
        for start, high, low in candles:
            a, b = _excursion(t.long, t.open_px, high, low)
            dn = max(dn, b)
            if a >= target:
                t.hit[target] = max(0.0, (start - t.opened_ts) / 60.0)
                t.heat[target] = dn
                break
        else:
            t.hit[target] = None
            t.heat[target] = None
    return t


def _median(xs: list) -> float:
    ys = sorted(x for x in xs if x is not None)
    if not ys:
        return 0.0
    n = len(ys)
    mid = n // 2
    return ys[mid] if n % 2 else (ys[mid - 1] + ys[mid]) / 2.0


def _pct(xs: list, p: float) -> float:
    ys = sorted(x for x in xs if x is not None)
    if not ys:
        return 0.0
    i = min(len(ys) - 1, max(0, int(round(p * (len(ys) - 1)))))
    return ys[i]


def _share(xs: list, test) -> float:
    ys = [x for x in xs if x is not None]
    return (sum(1 for x in ys if test(x)) / len(ys)) if ys else 0.0


# ------------------------------------------------------------------
# READING THE DATABASE
# ------------------------------------------------------------------

def _connect(path: str) -> sqlite3.Connection:
    """READ-ONLY, and by URI so sqlite enforces it rather than
    this module promising it. A study that can write to the
    journal is one bad query away from editing the record it is
    supposed to be measuring."""
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    return con


def load(con: sqlite3.Connection, coin: str = "", strategy: str = "",
         limit: int = 5000) -> list:
    sql = ["SELECT * FROM journal_trades WHERE closed_ts IS NOT NULL"
           " AND close_px IS NOT NULL"]
    args: list = []
    if coin:
        sql.append(" AND coin = ?")
        args.append(coin)
    if strategy:
        sql.append(" AND strategy = ?")
        args.append(strategy)
    sql.append(" ORDER BY opened_ts DESC LIMIT ?")
    args.append(int(limit))
    rows = con.execute("".join(sql), args).fetchall()
    out = []
    for r in reversed(rows):
        out.append(Trade(
            tid=int(r["id"]), coin=str(r["coin"]), side=str(r["side"]),
            strategy=str(r["strategy"] or "ofi"),
            opened_ts=_f(r["opened_ts"]), open_px=_f(r["open_px"]),
            closed_ts=_f(r["closed_ts"]), close_px=_f(r["close_px"])))
    return out


def candles_for(con: sqlite3.Connection, symbol: str, lo: float,
                hi: float, interval: str = "1m") -> list:
    """(start_ts, high, low) oldest first, covering [lo, hi].

    THE BAR CONTAINING `lo` IS INCLUDED. A trade opened at 09:31:40
    lives inside the 09:31 bar, and dropping it because its start
    is before the entry would throw away the minute the entry
    happened in -- usually the one holding the adverse excursion
    that matters most.
    """
    rows = con.execute(
        "SELECT start_ts, high, low, interval_s FROM cme_candles"
        " WHERE symbol=? AND interval=? AND start_ts <= ?"
        " AND start_ts + interval_s > ? ORDER BY start_ts ASC",
        (str(symbol), str(interval), float(hi), float(lo))).fetchall()
    return [(_f(r["start_ts"]), _f(r["high"]), _f(r["low"]))
            for r in rows]


def study(path: str, coin: str = "", strategy: str = "",
          limit: int = 5000, interval: str = "1m") -> dict:
    """Every closed trade, measured. Returns the report's data."""
    con = _connect(path)
    try:
        trades = load(con, coin, strategy, limit)
        for t in trades:
            measure(t, candles_for(con, t.coin, t.opened_ts,
                                   t.closed_ts, interval))
        have = con.execute(
            "SELECT COUNT(*) FROM journal_trades").fetchone()[0]
        bars = con.execute(
            "SELECT COUNT(*) FROM cme_candles WHERE interval=?",
            (interval,)).fetchone()[0]
    finally:
        con.close()
    return {"trades": trades, "rows": int(have), "bars": int(bars),
            "path": path, "interval": interval}


# ------------------------------------------------------------------
# THE REPORT
# ------------------------------------------------------------------

def _group(trades: list) -> dict:
    out: dict = {}
    for t in trades:
        out.setdefault((t.strategy, t.coin, "both"), []).append(t)
        out.setdefault((t.strategy, t.coin,
                        "long" if t.long else "short"), []).append(t)
    return out


def _block(name: str, ts: list) -> list:
    usable = [t for t in ts if t.usable]
    lines = [f"  {name}  --  {len(ts)} trades"
             f" ({len(usable)} long enough to measure)"]
    if not usable:
        lines.append("      every one of them was shorter than "
                     f"{MIN_MINUTES} minutes; nothing to measure")
        return lines

    got = [t.got for t in usable]
    mfe = [t.mfe for t in usable]
    mae = [t.mae for t in usable]
    lines.append(
        f"      got   median {_median(got):+6.1f}t"
        f"   win rate {_share(got, lambda x: x > 0) * 100:4.0f}%")
    lines.append(
        f"      MFE   median {_median(mfe):6.1f}t"
        f"   75th {_pct(mfe, 0.75):6.1f}t")
    lines.append(
        f"      MAE   median {_median(mae):6.1f}t"
        f"   75th {_pct(mae, 0.75):6.1f}t"
        f"   90th {_pct(mae, 0.90):6.1f}t")

    eff = [t.got / t.mfe for t in usable if t.mfe > 0]
    if eff:
        lines.append(f"      kept  median {_median(eff) * 100:5.0f}%"
                     " of the best the trade ever was")

    for target in TARGETS:
        hit = [t.hit[target] for t in usable if target in t.hit]
        reached = [h for h in hit if h is not None]
        share = (len(reached) / len(hit) * 100) if hit else 0.0
        heat = [t.heat[target] for t in usable
                if t.heat.get(target) is not None]
        # PADDED, because "+5t" and "+10t" are different widths and
        # two rows of figures that do not line up get compared
        # wrongly at a glance.
        tag = f"+{target:.0f}t"
        if not reached:
            # NOT "0.0 min". A median of nothing is not zero, and a
            # zero in a time column reads as "instantly".
            lines.append(f"      {tag:<5} reached by    0%"
                         "   -- never, in any of them")
            continue
        lines.append(
            f"      {tag:<5} reached by {share:4.0f}%"
            f"   median {_median(reached):4.1f} min"
            f"   heat first: median {_median(heat):4.1f}t,"
            f" 90th {_pct(heat, 0.90):4.1f}t")

    for h in HORIZONS:
        ups = [t.at[h][0] for t in usable if h in t.at]
        dns = [t.at[h][1] for t in usable if h in t.at]
        lines.append(
            f"      {h:>2}m    on offer {_median(ups):5.1f}t"
            f"   against {_median(dns):5.1f}t"
            f"   reached +5t {_share(ups, lambda x: x >= 5.0) * 100:3.0f}%"
            f"   +10t {_share(ups, lambda x: x >= 10.0) * 100:3.0f}%")
    return lines


def report(data: dict) -> str:
    trades = data["trades"]
    out = ["MFE / MAE -- what the trades were worth, in ticks",
           f"  database {data['path']}"
           f"   journal rows {data['rows']}"
           f"   {data['interval']} candles {data['bars']}", ""]

    if not trades:
        out += [
            "  NO CLOSED TRADES MATCHED.",
            "",
            f"  The journal holds {data['rows']} rows in total. If that",
            "  is zero, this database is not the one the trading runs",
            "  against -- the service writes to $LIQMAP_DB, and on",
            "  Railway that is the mounted volume, not this file.",
        ]
        return "\n".join(out)

    if not data["bars"]:
        out += ["  NO CANDLES STORED AT THIS INTERVAL, so nothing can",
                "  be measured. The trades are listed; the excursions",
                "  are all zero and mean nothing.", ""]

    short = [t for t in trades if not t.usable]
    if short:
        out.append(f"  {len(short)} of {len(trades)} trades spanned fewer"
                   f" than {MIN_MINUTES} whole minutes and are excluded")
        out.append("  from the figures below: at one-minute resolution"
                   " their excursions are")
        out.append("  mostly made of ticks that printed outside the"
                   " trade.")
        out.append("")

    for key in sorted(_group(trades)):
        strategy, coin, side = key
        out += _block(f"{strategy} / {coin} / {side}",
                      _group(trades)[key])
        out.append("")

    out += [
        "  HOW TO READ IT.",
        "    MFE high, kept low      -- the entries are fine and the",
        "                               exits are early.",
        "    MFE low                 -- the entries are the problem;",
        "                               the move was never there.",
        "    MAE 90th > your stop    -- the stop is inside the noise",
        "                               and gets taken out of trades",
        "                               that go on to work.",
        "    heat before +5t         -- the smallest stop that could",
        "                               have collected that target.",
        "",
        "  Nothing here knows what the reader said at entry; the",
        "  journal does not record it. That needs logging from now",
        "  on and cannot be recovered from what is stored.",
    ]
    return "\n".join(out)


def main(argv: list | None = None) -> int:
    import argparse

    from .settings import default_db_path

    ap = argparse.ArgumentParser(
        prog="python -m liqmap.mfemae",
        description="How far your trades ran, and the heat they took.")
    ap.add_argument("--db", default="", help="database (default: the"
                    " one the service uses)")
    ap.add_argument("--coin", default="", help="only this symbol")
    ap.add_argument("--strategy", default="", help="only this strategy")
    ap.add_argument("--interval", default="1m", help="candle interval")
    ap.add_argument("--limit", type=int, default=5000)
    a = ap.parse_args(argv)

    path = a.db or default_db_path()
    try:
        data = study(path, a.coin, a.strategy, a.limit, a.interval)
    except sqlite3.OperationalError as exc:
        print(f"could not read {path}: {exc}")
        print("pass --db with the path to the database the trading"
              " actually writes to.")
        return 1
    print(report(data))
    return 0


if __name__ == "__main__":       # pragma: no cover
    raise SystemExit(main())
