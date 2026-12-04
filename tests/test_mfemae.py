"""The excursions are arithmetic, so they are pinned to arithmetic.

EVERY NUMBER IN HERE IS WORKED OUT BY HAND in the test itself,
not read back out of the module. A study that agrees with its own
implementation proves nothing, and this one is going to be used to
set a stop.
"""

from __future__ import annotations

import ast
import pathlib
import sqlite3

import pytest

from liqmap import mfemae
from liqmap.mfemae import (HORIZONS, MIN_MINUTES, TICK, Trade, _excursion,
                           candles_for, load, measure, report, study)

SRC = pathlib.Path(mfemae.__file__)


# --------------------------------------------------------------
# THE STANDING RULE
# --------------------------------------------------------------

def test_module_places_no_orders():
    tree = ast.parse(SRC.read_text())
    named = {n.name for n in ast.walk(tree)
             if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    assert not named & {"submit", "execute", "place", "order"}


def test_module_never_writes_to_the_database():
    """It measures the record; it must not be able to edit it."""
    text = SRC.read_text().upper()
    for word in ("INSERT ", "UPDATE ", "DELETE ", "DROP ", "CREATE TABLE"):
        assert word not in text, word


# --------------------------------------------------------------
# ONE BAR, BY HAND
# --------------------------------------------------------------

def test_a_long_measures_up_as_favourable():
    # entry 5000, bar 5002 / 4999  ->  +8 ticks up, 4 ticks against
    up, dn = _excursion(True, 5000.0, 5002.0, 4999.0)
    assert up == 8.0 and dn == 4.0


def test_a_short_measures_down_as_favourable():
    up, dn = _excursion(False, 5000.0, 5002.0, 4999.0)
    assert up == 4.0 and dn == 8.0


def test_adverse_comes_back_positive():
    """A stop is a distance. Both sides, both signs."""
    assert _excursion(True, 5000.0, 5000.0, 4990.0)[1] == 40.0
    assert _excursion(False, 5000.0, 5010.0, 5000.0)[1] == 40.0


def test_a_bar_that_never_left_the_entry_is_zero_both_ways():
    assert _excursion(True, 5000.0, 5000.0, 5000.0) == (0.0, 0.0)


# --------------------------------------------------------------
# A WHOLE TRADE, BY HAND
# --------------------------------------------------------------

def _trade(side="buy", entry=5000.0, exit_px=5001.0, t0=0.0, t1=300.0):
    return Trade(tid=1, coin="ES", side=side, strategy="ofi",
                 opened_ts=t0, open_px=entry,
                 closed_ts=t1, close_px=exit_px)


# minute bars: (start, high, low). Entry is 5000 at t=0.
#   0-60   high 5000.50 (+2t)  low 4999.50 (-2t)
#  60-120  high 5001.50 (+6t)  low 4999.75 (-1t)
# 120-180  high 5003.00 (+12t) low 5000.75
# 180-240  high 5002.00        low 4998.00 (-8t)
# 240-300  high 5001.50        low 5000.50
BARS = [(0.0, 5000.50, 4999.50), (60.0, 5001.50, 4999.75),
        (120.0, 5003.00, 5000.75), (180.0, 5002.00, 4998.00),
        (240.0, 5001.50, 5000.50)]


def test_mfe_is_the_best_it_ever_was():
    t = measure(_trade(), BARS)
    assert t.mfe == (5003.00 - 5000.0) / TICK == 12.0


def test_mae_is_the_worst_it_ever_was():
    t = measure(_trade(), BARS)
    assert t.mae == (5000.0 - 4998.00) / TICK == 8.0


def test_got_is_the_exit_not_the_extreme():
    t = measure(_trade(exit_px=5001.0), BARS)
    assert t.got == 4.0
    assert t.mfe == 12.0


def test_a_losing_long_reports_a_negative_got():
    t = measure(_trade(exit_px=4999.0), BARS)
    assert t.got == -4.0


def test_a_short_is_measured_the_other_way_round():
    """Same bars, same entry, opposite side: MFE and MAE swap."""
    t = measure(_trade(side="sell", exit_px=4999.0), BARS)
    assert t.mfe == 8.0
    assert t.mae == 12.0
    assert t.got == 4.0


def test_the_horizons_only_see_bars_that_started_before_them():
    t = measure(_trade(), BARS)
    # 1m: only the 0-60 bar  -> +2 / -2
    assert t.at[1] == (2.0, 2.0)
    # 3m: bars starting 0, 60, 120 -> best +12, worst -2
    assert t.at[3] == (12.0, 2.0)
    # 5m: everything -> +12 / -8
    assert t.at[5] == (12.0, 8.0)


def test_a_later_horizon_is_never_worse_than_an_earlier_one():
    """Excursions accumulate; they cannot shrink with more time."""
    t = measure(_trade(), BARS)
    for a, b in zip(HORIZONS, HORIZONS[1:]):
        assert t.at[b][0] >= t.at[a][0]
        assert t.at[b][1] >= t.at[a][1]


def test_time_to_target_is_the_first_bar_that_reached_it():
    t = measure(_trade(), BARS)
    # +5t needs 5001.25; first bar with a high at or above it is
    # the 60-120 bar, one minute in.
    assert t.hit[5.0] == 1.0
    # +10t needs 5002.50; the 120-180 bar, two minutes in.
    assert t.hit[10.0] == 2.0


def test_a_bar_that_reaches_the_target_exactly_counts():
    """+5 ticks from 5000.00 is 5001.25, to the cent.

    Every other fixture here clears the target by a tick or more,
    so `>=` and `>` give the same answer in all of them. Hitting
    the target on the nose and stopping is the commonest way a
    scalp fills, and it must not read as a miss.
    """
    exact = [(0.0, 5000.25, 4999.75), (60.0, 5001.25, 5000.00)]
    t = measure(_trade(), exact)
    assert (5001.25 - 5000.0) / TICK == 5.0
    assert t.hit[5.0] == 1.0
    assert t.heat[5.0] == 1.0


def test_a_target_never_reached_is_none_not_zero():
    """Zero would read as "instantly", which is the opposite."""
    flat = [(0.0, 5000.25, 4999.75), (60.0, 5000.25, 4999.75)]
    t = measure(_trade(), flat)
    assert t.hit[10.0] is None
    assert t.heat[10.0] is None


def test_heat_is_only_what_came_before_the_target():
    """The stop that could have collected it, not the whole trade.

    The -8t bar at 180s arrives AFTER +10t was reached at 120s.
    Charging the stop for it would demand a stop twice the size
    of the one that would actually have worked.
    """
    t = measure(_trade(), BARS)
    assert t.mae == 8.0
    assert t.heat[10.0] == 2.0


def test_heat_includes_the_bar_the_target_was_hit_in():
    """Within one bar there is no order, so the low counts."""
    bars = [(0.0, 5003.0, 4997.0)]
    t = measure(_trade(), bars)
    assert t.hit[10.0] == 0.0
    assert t.heat[10.0] == 12.0


def test_minutes_counts_the_bars_the_trade_spanned():
    t = measure(_trade(), BARS)
    assert t.minutes == 5
    assert t.usable


def test_a_trade_too_short_to_measure_is_marked_unusable():
    t = measure(_trade(t1=30.0), BARS[:1])
    assert t.minutes == 1 < MIN_MINUTES
    assert not t.usable


def test_no_candles_leaves_the_excursions_at_zero():
    t = measure(_trade(), [])
    assert (t.mfe, t.mae, t.minutes) == (0.0, 0.0, 0)
    # ...but the realised result still stands; it needs no candles.
    assert t.got == 4.0


# --------------------------------------------------------------
# THE DATABASE
# --------------------------------------------------------------

@pytest.fixture
def db(tmp_path):
    p = tmp_path / "j.db"
    con = sqlite3.connect(p)
    con.executescript("""
        CREATE TABLE journal_trades (
            id INTEGER PRIMARY KEY, coin TEXT, side TEXT,
            mode TEXT DEFAULT 'manual', opened_ts REAL, open_px REAL,
            closed_ts REAL, close_px REAL, why TEXT DEFAULT '',
            tp REAL DEFAULT 0, sl REAL DEFAULT 0, note TEXT DEFAULT '',
            bar_ts REAL DEFAULT 0, strategy TEXT DEFAULT 'ofi');
        CREATE TABLE cme_candles (
            symbol TEXT, interval TEXT, start_ts REAL, interval_s REAL,
            open REAL, high REAL, low REAL, close REAL,
            volume REAL DEFAULT 0, trades INTEGER DEFAULT 0,
            buy_notional REAL DEFAULT 0, sell_notional REAL DEFAULT 0,
            flow_measured INTEGER DEFAULT 1, seeded INTEGER DEFAULT 1,
            written_at REAL DEFAULT 0,
            PRIMARY KEY (symbol, interval, start_ts));
    """)
    for start, high, low in BARS:
        con.execute("INSERT INTO cme_candles (symbol, interval, start_ts,"
                    " interval_s, open, high, low, close)"
                    " VALUES ('ES','1m',?,60,5000,?,?,5000)",
                    (start, high, low))
    con.execute("INSERT INTO journal_trades (coin, side, opened_ts,"
                " open_px, closed_ts, close_px, strategy)"
                " VALUES ('ES','buy',0,5000,300,5001,'ofi')")
    con.commit()
    con.close()
    return str(p)


def test_it_reads_a_trade_back(db):
    d = study(db)
    assert len(d["trades"]) == 1
    t = d["trades"][0]
    assert t.mfe == 12.0 and t.mae == 8.0 and t.got == 4.0


def test_the_entry_bar_is_included_even_though_it_started_earlier(db):
    """A trade opened mid-minute still happened in that minute.

    Dropping it would throw away the bar that usually holds the
    adverse excursion the entry has to survive.
    """
    con = mfemae._connect(db)
    try:
        rows = candles_for(con, "ES", 30.0, 300.0)
    finally:
        con.close()
    assert rows[0][0] == 0.0, rows


def test_the_database_is_opened_read_only(db):
    con = mfemae._connect(db)
    try:
        with pytest.raises(sqlite3.OperationalError):
            con.execute("DELETE FROM journal_trades")
    finally:
        con.close()


def test_open_trades_are_left_out(db):
    con = sqlite3.connect(db)
    con.execute("INSERT INTO journal_trades (coin, side, opened_ts,"
                " open_px, strategy) VALUES ('ES','buy',0,5000,'ofi')")
    con.commit()
    con.close()
    assert len(study(db)["trades"]) == 1


def test_a_filter_that_matches_nothing_says_so_rather_than_crashing(db):
    d = study(db, coin="NQ")
    assert d["trades"] == []
    out = report(d)
    assert "NO CLOSED TRADES MATCHED" in out
    assert "1" in out


def test_the_report_names_what_it_cannot_tell_him(db):
    """The one thing it must never be read as answering."""
    out = report(study(db))
    assert "does not record" in out


def test_the_report_states_the_resolution_exclusion(db):
    con = sqlite3.connect(db)
    con.execute("INSERT INTO journal_trades (coin, side, opened_ts,"
                " open_px, closed_ts, close_px, strategy)"
                " VALUES ('ES','buy',0,5000,20,5001,'ofi')")
    con.commit()
    con.close()
    out = report(study(db))
    assert "fewer than" in out and "excluded" in out


def test_the_report_renders_with_real_numbers(db):
    out = report(study(db))
    assert "MFE" in out and "MAE" in out
    assert "ofi / ES / long" in out
    assert "+5t" in out and "+10t" in out


def test_loading_orders_oldest_first(db):
    con = sqlite3.connect(db)
    con.execute("INSERT INTO journal_trades (coin, side, opened_ts,"
                " open_px, closed_ts, close_px, strategy)"
                " VALUES ('ES','buy',600,5000,900,5001,'ofi')")
    con.commit()
    con.close()
    con = mfemae._connect(db)
    try:
        ts = [t.opened_ts for t in load(con)]
    finally:
        con.close()
    assert ts == sorted(ts), ts


def test_a_missing_database_is_reported_not_raised(tmp_path, capsys):
    rc = mfemae.main(["--db", str(tmp_path / "nope.db")])
    assert rc == 1
    assert "could not read" in capsys.readouterr().out


def test_the_cli_runs_the_study(db, capsys):
    assert mfemae.main(["--db", db]) == 0
    assert "MFE" in capsys.readouterr().out
