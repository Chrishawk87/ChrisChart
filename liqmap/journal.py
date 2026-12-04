"""The trade journal for the four-must-agree rule.

WHAT THIS IS, AND WHAT IT IS NOT.

It is a record of trades Chris takes, and a score of how they went in
ticks and in dollars. It opens and closes rows in a table.

IT DOES NOT PLACE ORDERS. There is no broker in this module, no
credential, no network call, and no function that could be mistaken
for one. "Auto" here means the journal writes its own rows when the
four line up, so a signal does not have to be clicked to be recorded;
the order at Ironbeam is still Chris's to place by hand. A test greps
this file for the shapes an execution path would take, and the point
of that test is to fail loudly if anyone -- including me -- ever
starts down that road.

WHAT A TICK IS WORTH. ES moves in quarter-points and a tick is
$12.50, so the dollar column is ticks times 12.5 and nothing else. It
is not a P&L: commission is not in it, and the price recorded is the
live mid at the moment the button was pressed, which is not a price
anybody is filled at. Crossing the spread costs about a tick a round
trip, so a journal averaging under a tick a trade is describing a
loss. The panel says that out loud rather than leaving it to be
remembered.

THE ROWS SURVIVE A RESTART, because a trade log that forgets is worse
than no trade log -- it looks complete and is not.
"""
from __future__ import annotations

import sqlite3
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

from .db import ThreadedDB

TICK = 0.25
TICK_VALUE = 12.50
# What a round trip costs in ticks, near enough, when you cross the
# spread on both sides. Used ONLY to tell the reader whether the
# numbers above it mean anything -- never subtracted from them.
ROUND_TRIP_TICKS = 1.0

SCHEMA = """
CREATE TABLE IF NOT EXISTS journal_trades (
    id         INTEGER PRIMARY KEY,
    coin       TEXT    NOT NULL,
    side       TEXT    NOT NULL,
    mode       TEXT    NOT NULL DEFAULT 'manual',
    opened_ts  REAL    NOT NULL,
    open_px    REAL    NOT NULL,
    closed_ts  REAL,
    close_px   REAL,
    why        TEXT    NOT NULL DEFAULT '',
    tp         REAL    NOT NULL DEFAULT 0,
    sl         REAL    NOT NULL DEFAULT 0,
    note       TEXT    NOT NULL DEFAULT '',
    -- WHICH OFI CANDLE THIS TRADE BELONGS TO. The cap is two per
    -- candle and one per direction, and a cap held only in memory
    -- resets on every restart -- which on a poll-driven column is
    -- indistinguishable from no cap at all.
    bar_ts     REAL    NOT NULL DEFAULT 0,
    -- WHICH STRATEGY TOOK IT. Two rules share this table and the
    -- totals are meaningless mixed together.
    strategy   TEXT    NOT NULL DEFAULT 'ofi'
);
CREATE INDEX IF NOT EXISTS journal_open
    ON journal_trades (coin, closed_ts);

CREATE TABLE IF NOT EXISTS journal_settings (
    coin       TEXT PRIMARY KEY,
    auto       INTEGER NOT NULL DEFAULT 0,
    tp_on      INTEGER NOT NULL DEFAULT 0,
    sl_on      INTEGER NOT NULL DEFAULT 0,
    tp_ticks   REAL    NOT NULL DEFAULT 16,
    sl_ticks   REAL    NOT NULL DEFAULT 8,
    -- Which clock the signal reads. 300 or 900 seconds.
    window_s   REAL    NOT NULL DEFAULT 900,
    strategy   TEXT    NOT NULL DEFAULT 'ofi'
);
"""


@dataclass
class Settings:
    coin: str = "ES"
    auto: bool = False
    tp_on: bool = False
    sl_on: bool = False
    tp_ticks: float = 16.0
    sl_ticks: float = 8.0
    window_s: float = 900.0
    # GATE 2'S CHART, BY PRINT COUNT. Chris: "i want to add a few
    # tick profiles for gate number 2". It was derived -- a fifth of
    # gate 1 -- which is no use when gate 1 is a time candle and has
    # no fifth.
    tick_bar: int = 5000
    # GATE 3'S CHART. Chris: "add a 3rd gate that is going to help
    # with entries another tick chart ... only when they all agree
    # a trade will be taken". A faster series than gate 2 by
    # default, because a second copy of the same size would agree
    # with the first by construction and decide nothing.
    tick_bar_3: int = 1000
    # GATE 3 ON THE EXIT, AS A SWITCH. Chris: "we can also make it
    # for exits as well but allow that to be a option a button we
    # can switch on and off". OFF is the shipped default, because
    # his exit rule is the one thing he asked to leave alone when
    # gate 3 went in -- turning it on is a deliberate act.
    tick3_exit: bool = False
    # THE FUSED BAR THE GATE PANEL WATCHES, as (prints, contracts).
    # Chris: "the fused bar should be a visible gate all on its own
    # that i can look at". One of the four pairs a builder exists
    # for -- a builder is a running count and a running
    # accumulator, so one created on demand starts empty and says
    # nothing until it fills.
    fused_ticks: int = 10000
    fused_ofi: int = 4000
    # HOW MUCH GIVE-BACK IS A BOUNCE, as a percentage, picked on
    # the panel. Chris, after watching it: "give me a list of
    # percentages that i can select from starting from 0 to 33%".
    # It is his exit, so it is a dial rather than a constant.
    fused_bounce: int = 33
    # THE LIVE TIMEFRAME THE FUSED RULE FILTERS ON, in seconds, or
    # 0 for off. Chris: "lets include a 5 minute or a 15 minute
    # live time on side of price and use it as a trade filter".
    fused_tf: int = 0
    # A SECOND ONE BESIDE IT, same rule. Chris: "lets add another
    # timeframe on the side of that one". Both must agree to open
    # and price turning against either one closes the trade.
    fused_tf2: int = 0
    # HOW FAR PRICE COMES BACK OFF ITS RUNNING EXTREME BEFORE THE
    # TURNING ROW FLIPS, in ticks. A dial rather than a constant
    # because the band that reads as a turn and the band that
    # reads as noise is a property of his tape, not of the rule.
    # The row is shown only -- this setting moves nothing that
    # opens or closes a trade.
    fused_turn: int = 4
    # THE BOUNCE CHECK'S BAND, IN TICKS.
    #
    # How far price must travel against its running extreme
    # before the leg counts as having turned. It sets how long
    # the reading holds still, which is the whole of whether it
    # can tell one entry from the next.
    #
    # 12 IS MEASURED, NOT PICKED. On ES tape at 2.7 prints a
    # second: 4 ticks gives a median dwell of 19s, 8 gives 61s,
    # 12 gives 133s and 16 gives 329s. His target and stop are
    # 10 bps, about 29 ticks, so a trade lives minutes -- and 12
    # is the smallest band whose dwell is on that scale.
    #
    # ZERO IS HIS LITERAL ANSWER, kept reachable: the raw tick
    # bar body, which measured 1.5s of dwell. Off is not a
    # setting here; zero is.
    fused_bounce_band: int = 12
    # THE THREE THAT CAME BACK FROM f175c20, each its own switch.
    # ALL DEFAULT OFF, because off is how the rule has traded
    # since `7d961a9 take profit or apart: the only two exits` --
    # a restored feature that switches itself on is a rule change
    # nobody asked for, applied to every market at once.
    # HOW LONG A FUSED BAR SHOULD AIM TO TAKE, in seconds, with
    # the pair sized from the tape to hit it. 0 is off and the
    # fixed pair on the selector is used instead.
    #
    # Chris, shown that his 10,000 x 4,000 bar closed on the 900s
    # cap 92% of the time and carried the same high and low as a
    # 15-minute Ironbeam candle: "Size the pair from the tape".
    # HOW LONG A FOOTPRINT BAR SHOULD AIM TO TAKE, in seconds, with
    # its volume size measured off the tape to hit it. 0 is off.
    #
    # Chris: "what if we took a actual foot print chart and use
    # that to build actual candles" -- and, on what the bar should
    # say: "the bar should mark push and activity".
    # WHERE THE FUSED PANEL'S TWO ROWS COME FROM.
    #
    # 0 is the fused bar's own two legs, which is how it has always
    # worked. 1 reads them off the two INDEPENDENT charts instead:
    # the OFI chart for the outer row, the tick chart for the inner.
    #
    # Chris: "i want you to make the outer OFI actually read the OFI
    # chart and the inner tick read the actual tick chart itself 2
    # different reading from 2 individual charts what this does is
    # give a better reading from 2 different sources for better
    # trades".
    #
    # HE IS RIGHT AND THE OLD ARGUMENT WAS WRONG. The fused bar's
    # two legs covering the same prints was defended here as a
    # virtue -- agreement about one event rather than two. But two
    # legs sharing a bar boundary are not independent evidence, they
    # are one event described twice. Two series cut by different
    # rules that happen to agree is a real confirmation.
    # HOW FAR PAST ZERO THE BOOK HAS TO GET before the outer row
    # calls a side, as a PERCENTAGE OF THAT BAR'S OWN TARGET, with
    # the side then held until it clears the band the other way.
    #
    # Chris has complained about both halves of this: with no band
    # "the OFI is bouncing all over the place when im looking at
    # the chart OFI is pretty stable"; with the chart's own flat
    # 500-contract level, "these goes flat when there is actual
    # movement". 0 is the bare sign, which is what it did before.
    fused_ofi_band: int = 10
    fused_src: int = 0
    # THE SIZE OF EACH OF THOSE CHARTS, when they are what is being
    # read. Contracts for the OFI chart, prints for the tick chart.
    fused_ofi_bar: int = 500
    fused_tick_bar: int = 1000
    # THE SIZE THE CANDLE READING SHOWS BESIDE ITSELF, and nothing
    # else. Chris: "add the tick candle reader on the side as a
    # drop down that i could use with the dam tick bar reading".
    #
    # ITS OWN SETTING, NOT `fused_tick_bar`. That one feeds the
    # rule and its selector lives in the fusion panel, which is
    # now hidden -- so reusing it meant a reading he could not
    # change without unhiding a panel, and a dropdown that moved
    # the rule's tick bar every time he looked at a different
    # size. A display control must not be able to retune the
    # strategy.
    say_tick_bar: int = 1000
    # THE SECOND ONE, BESIDE THE FIRST. Chris: "lets add
    # another tick dropdown on side of the one thats there".
    # A different default, because two readers showing the
    # same size is one reader drawn twice.
    say_tick_bar_2: int = 2000
    # THE TIME CANDLE LAID OVER THE CHART, in seconds. 0 is
    # off, which is the switch Chris asked for -- "it can be a
    # feature i turn on and off" -- and the same control picks
    # the timeframe, because "off" and "which one" are one
    # choice and two controls for it is one more thing to get
    # out of step.
    tf_overlay_s: int = 0
    # EACH TIMEFRAME BLOCK READ FROM ITS OWN OPENING PRICE.
    # Chris: "anchor it to the exact opening price of every new
    # 15-minute candle (at :00, :15, :30, and :45), you turn
    # each 15-minute block into a self-contained trading
    # window". Its own switch, because it is a second reading
    # and not a second way of drawing the first.
    tf_anchor: bool = False
    foot_s: int = 0
    fused_auto_s: int = 0
    fused_bounce_on: bool = False
    fused_bar_exit: bool = False
    fused_settle_exit: bool = False
    strategy: str = "ofi"

    def to_dict(self) -> dict:
        return {"coin": self.coin, "auto": self.auto,
                "tp_on": self.tp_on, "sl_on": self.sl_on,
                "tp_ticks": self.tp_ticks, "sl_ticks": self.sl_ticks,
                "window_s": self.window_s,
                "window_label": window_label(self.window_s),
                "tick_bar": int(self.tick_bar or 5000),
                "tick_bar_3": int(self.tick_bar_3 or 1000),
                "tick3_exit": bool(self.tick3_exit),
                "fused_ticks": int(self.fused_ticks or 10000),
                "fused_ofi": int(self.fused_ofi or 4000),
                "fused_bounce": int(self.fused_bounce),
                "fused_tf": int(self.fused_tf),
                # `window_label` ALREADY RENDERS A NEGATIVE as
                # "233t" -- the same encoding `window_s` has used
                # since tick windows were added. Nothing new is
                # needed here, and a second spelling of it would be
                # a second chance to disagree with the selector.
                "fused_tf_label": (window_label(float(self.fused_tf))
                                   if self.fused_tf else "off"),
                "fused_tf2": int(self.fused_tf2),
                "fused_tf2_label": (window_label(float(self.fused_tf2))
                                    if self.fused_tf2 else "off"),
                "fused_turn": int(self.fused_turn),
                "fused_bounce_band": int(self.fused_bounce_band),
                "fused_ofi_band": int(self.fused_ofi_band),
                "fused_src": int(self.fused_src),
                "fused_ofi_bar": int(self.fused_ofi_bar),
                "fused_tick_bar": int(self.fused_tick_bar),
                "say_tick_bar": int(self.say_tick_bar),
                "say_tick_bar_2": int(self.say_tick_bar_2),
                "tf_overlay_s": int(self.tf_overlay_s),
                "tf_anchor": bool(self.tf_anchor),
                "foot_s": int(self.foot_s),
                "fused_auto_s": int(self.fused_auto_s),
                "fused_bounce_on": bool(self.fused_bounce_on),
                "fused_bar_exit": bool(self.fused_bar_exit),
                "fused_settle_exit": bool(self.fused_settle_exit),
                "strategy": self.strategy,
                "strategy_label": STRATEGIES.get(self.strategy,
                                                 self.strategy),
                "tick_value": TICK_VALUE, "tick": TICK}


@dataclass
class Trade:
    id: int = 0
    coin: str = "ES"
    side: str = "up"
    mode: str = "manual"
    opened_ts: float = 0.0
    open_px: float = 0.0
    closed_ts: float | None = None
    close_px: float | None = None
    why: str = ""
    tp: float = 0.0
    sl: float = 0.0
    note: str = ""
    bar_ts: float = 0.0
    strategy: str = "ofi"

    @property
    def open(self) -> bool:
        return self.closed_ts is None

    def ticks_at(self, px: float) -> float:
        """Signed ticks from the open, in this trade's direction."""
        if not px or not self.open_px:
            return 0.0
        d = (px - self.open_px) / TICK
        return d if self.side == "up" else -d

    @property
    def ticks(self) -> float:
        if self.close_px is None:
            return 0.0
        return round(self.ticks_at(float(self.close_px)), 2)

    @property
    def dollars(self) -> float:
        return round(self.ticks * TICK_VALUE, 2)

    @property
    def won(self) -> bool:
        return self.ticks > 0

    def to_dict(self, live_px: float = 0.0) -> dict:
        d = {"id": self.id, "coin": self.coin, "side": self.side,
             "mode": self.mode, "opened_ts": self.opened_ts,
             "open_px": self.open_px, "closed_ts": self.closed_ts,
             "close_px": self.close_px, "why": self.why,
             "tp": self.tp, "sl": self.sl, "note": self.note,
             "open": self.open}
        if self.open:
            # UNREALISED, AND LABELLED AS SUCH. An open trade showing a
            # number in the same column as the closed ones is how a
            # journal flatters itself: the figure is whatever the last
            # print happened to be and it is not money.
            t = round(self.ticks_at(live_px), 2) if live_px else 0.0
            d["live_ticks"] = t
            d["live_dollars"] = round(t * TICK_VALUE, 2)
        else:
            d["ticks"] = self.ticks
            d["dollars"] = self.dollars
            d["won"] = self.won
            d["held_s"] = round(max(0.0, (self.closed_ts or 0)
                                    - self.opened_ts), 1)
        return d


@dataclass
class Stats:
    trades: list = field(default_factory=list)

    @property
    def n(self) -> int:
        return len(self.trades)

    @property
    def wins(self) -> int:
        return sum(1 for t in self.trades if t.ticks > 0)

    @property
    def losses(self) -> int:
        return sum(1 for t in self.trades if t.ticks < 0)

    @property
    def flat(self) -> int:
        return sum(1 for t in self.trades if t.ticks == 0)

    @property
    def ticks(self) -> float:
        return round(sum(t.ticks for t in self.trades), 2)

    @property
    def dollars(self) -> float:
        return round(self.ticks * TICK_VALUE, 2)

    @property
    def rate(self) -> float:
        return (self.wins / self.n) if self.n else 0.0

    @property
    def won_ticks(self) -> float:
        return round(sum(t.ticks for t in self.trades if t.ticks > 0), 2)

    @property
    def lost_ticks(self) -> float:
        return round(sum(t.ticks for t in self.trades if t.ticks < 0), 2)

    @property
    def spread_ticks(self) -> float:
        """How much the trades scatter, as a standard deviation.

        Needed because the average on its own cannot say whether it
        means anything. Twenty trades averaging +0.4 ticks with a
        spread of 8 is indistinguishable from a coin.
        """
        if self.n < 2:
            return 0.0
        m = self.ticks / self.n
        var = sum((t.ticks - m) ** 2 for t in self.trades) / (self.n - 1)
        return var ** 0.5

    def verdict(self) -> dict:
        """Whether this record is long enough to mean anything yet.

        THE QUESTION CHRIS IS ACTUALLY ASKING: let it log trades, then
        decide whether to trust it. The totals alone answer that
        badly, because the thing that fools you at small sample size
        is a run of wins -- and a run of wins is exactly what a
        promising start looks like.

        So this reports the average per trade against its own standard
        ERROR, and against the cost of trading. `t` is how many
        standard errors the average sits above a round trip: under 2
        the record cannot tell this rule from a coin that happens to
        be ahead. It is a rough normal approximation and nothing more
        -- trades are not independent, a trending session correlates
        them, so 2 here is weaker evidence than 2 would be in a
        textbook. It is a floor to clear, not a result.
        """
        if self.n < 2:
            return {"enough": False, "t": 0.0, "se": 0.0,
                    "need": max(0, 30 - self.n),
                    "say": f"{self.n} trade"
                           f"{'' if self.n == 1 else 's'} so far. "
                           "Nothing can be read from this yet."}
        m = self.ticks / self.n
        se = self.spread_ticks / (self.n ** 0.5)
        t = ((m - ROUND_TRIP_TICKS) / se) if se > 0 else 0.0
        enough = self.n >= 30 and t >= 2.0
        if self.n < 30:
            say = (f"{self.n} trades. Under thirty, a good run and a "
                   "real edge look the same -- keep logging.")
        elif t >= 2.0:
            say = (f"{self.n} trades averaging {m:+.2f} ticks, which "
                   f"is {t:.1f} standard errors above what a round "
                   "trip costs. That is a floor cleared, not a result: "
                   "trades in one session are not independent, so this "
                   "is weaker than the number looks. Check it against "
                   "a stretch it has not seen.")
        elif m <= ROUND_TRIP_TICKS:
            say = (f"{self.n} trades averaging {m:+.2f} ticks, which "
                   "does not cover the ~1 tick a round trip costs. On "
                   "this record the rule is not paying for itself.")
        else:
            say = (f"{self.n} trades averaging {m:+.2f} ticks, but it "
                   f"scatters {self.spread_ticks:.1f} ticks either "
                   "way -- that average is within noise of the cost. "
                   "Not yet distinguishable from a coin.")
        return {"enough": enough, "t": round(t, 2),
                "se": round(se, 3), "need": max(0, 30 - self.n),
                "say": say}

    def stopped_then_ran(self, trades=None) -> dict:
        """How often a stop was hit and the trade was RIGHT anyway.

        Chris: "the ones that we lose actually end up going the way
        of the loss just the SL was hit before it continued in the
        direction of the trade".

        That is a measurable claim and this is the measurement -- of
        the trades that ended on a stop, it reports how much room
        they had against how much they were given. It cannot see
        what price did AFTER the stop, because nothing in this
        journal records that; what it can say is how tight the stop
        was relative to the winners' own excursions, which is the
        same question from the other end.

        A stop wider than the winners typically travel is not a stop
        at all; one tighter than the losers' normal wobble is a
        donation.
        """
        rows = self.trades if trades is None else trades
        stops = [t for t in rows if t.why == "sl"]
        wins = [t for t in rows if t.ticks > 0]
        if not rows:
            return {"stops": 0, "say": "no trades yet"}
        avg_win = (sum(t.ticks for t in wins) / len(wins)
                   if wins else 0.0)
        sl_set = [abs(t.sl) for t in rows if t.sl]
        stop_ticks = (sum(sl_set) / len(sl_set)) if sl_set else 0.0
        out = {"stops": len(stops),
               "stop_share": round(len(stops) / len(rows), 3),
               "avg_win_ticks": round(avg_win, 2),
               "stop_ticks": round(stop_ticks, 2)}
        if not stop_ticks:
            out["say"] = ("no stop is set, so nothing here was "
                          "stopped out")
        elif not wins:
            out["say"] = "no winners yet to measure the stop against"
        elif stop_ticks < avg_win / 2:
            out["say"] = (
                f"the stop is {stop_ticks:.0f} ticks and the average "
                f"winner runs {avg_win:.0f}. A stop under half the "
                "winners' travel is inside the noise those winners "
                "went through -- widening it is the first thing to "
                "try, and it costs more per loss.")
        else:
            out["say"] = (
                f"the stop is {stop_ticks:.0f} ticks against an "
                f"average winner of {avg_win:.0f}, which is not "
                "obviously too tight. If losers are still running "
                "your way afterwards, the entry is early rather than "
                "the stop narrow.")
        return out

    def streaks(self) -> dict:
        """Longest run of wins and of losses, oldest first.

        A record is read in order or not at all: ten wins then ten
        losses and an alternating twenty have the same totals and are
        not the same thing.
        """
        best = {"win": 0, "loss": 0}
        run, kind = 0, ""
        for t in reversed(self.trades):          # `closed` is newest-first
            k = "win" if t.ticks > 0 else "loss" if t.ticks < 0 else ""
            if k and k == kind:
                run += 1
            else:
                kind, run = k, 1 if k else 0
            if k:
                best[k] = max(best[k], run)
        return best

    def to_dict(self) -> dict:
        per = (self.ticks / self.n) if self.n else 0.0
        return {
            "trades": self.n, "wins": self.wins, "losses": self.losses,
            "flat": self.flat, "rate": round(self.rate, 4),
            "ticks": self.ticks, "dollars": self.dollars,
            "won_ticks": self.won_ticks, "lost_ticks": self.lost_ticks,
            "won_dollars": round(self.won_ticks * TICK_VALUE, 2),
            "lost_dollars": round(self.lost_ticks * TICK_VALUE, 2),
            "per_trade_ticks": round(per, 3),
            "per_trade_dollars": round(per * TICK_VALUE, 2),
            # NOT SUBTRACTED, just stated. Whether these numbers
            # survive costs is the first question to ask of them.
            "round_trip_ticks": ROUND_TRIP_TICKS,
            "beats_costs": bool(self.n and per > ROUND_TRIP_TICKS),
            "avg_win_ticks": round(self.won_ticks / self.wins, 2)
                             if self.wins else 0.0,
            "avg_loss_ticks": round(self.lost_ticks / self.losses, 2)
                              if self.losses else 0.0,
            "spread_ticks": round(self.spread_ticks, 2),
            "verdict": self.verdict(),
            "streaks": self.streaks(),
            "stops": self.stopped_then_ran(),
        }


def _trade_of(r: sqlite3.Row) -> Trade:
    return Trade(id=int(r["id"]), coin=r["coin"], side=r["side"],
                 mode=r["mode"], opened_ts=float(r["opened_ts"]),
                 open_px=float(r["open_px"]),
                 closed_ts=(float(r["closed_ts"])
                            if r["closed_ts"] is not None else None),
                 close_px=(float(r["close_px"])
                           if r["close_px"] is not None else None),
                 why=r["why"] or "", tp=float(r["tp"]),
                 sl=float(r["sl"]), note=r["note"] or "",
                 bar_ts=float(r["bar_ts"] or 0.0),
                 strategy=(r["strategy"] or "ofi"))


# Columns added after the table first shipped. CREATE TABLE IF NOT
# EXISTS does NOT alter a table that already exists, so a database
# written by an earlier build keeps its old shape and every insert
# fails with "no column named ...". Chris hit exactly that on a
# deploy: the trade button returned OperationalError and nothing
# could be logged at all.
_ADDED = (
    ("bar_ts", "REAL NOT NULL DEFAULT 0"),
    ("strategy", "TEXT NOT NULL DEFAULT 'ofi'"),
)
# Columns the SETTINGS table grew. Same rule, same reason: CREATE
# TABLE IF NOT EXISTS does not alter one that already exists.
_ADDED_SETTINGS = (
    ("window_s", "REAL NOT NULL DEFAULT 900"),
    ("strategy", "TEXT NOT NULL DEFAULT 'ofi'"),
    ("tick_bar", "INTEGER NOT NULL DEFAULT 5000"),
    ("tick_bar_3", "INTEGER NOT NULL DEFAULT 1000"),
    ("tick3_exit", "INTEGER NOT NULL DEFAULT 0"),
    ("fused_ticks", "INTEGER NOT NULL DEFAULT 10000"),
    ("fused_ofi", "INTEGER NOT NULL DEFAULT 4000"),
    ("fused_bounce", "INTEGER NOT NULL DEFAULT 33"),
    ("fused_tf", "INTEGER NOT NULL DEFAULT 0"),
    ("fused_tf2", "INTEGER NOT NULL DEFAULT 0"),
    ("fused_turn", "INTEGER NOT NULL DEFAULT 4"),
    ("fused_bounce_band", "INTEGER NOT NULL DEFAULT 12"),
    ("fused_ofi_band", "INTEGER NOT NULL DEFAULT 10"),
    ("fused_src", "INTEGER NOT NULL DEFAULT 0"),
    ("fused_ofi_bar", "INTEGER NOT NULL DEFAULT 500"),
    ("fused_tick_bar", "INTEGER NOT NULL DEFAULT 1000"),
    ("say_tick_bar", "INTEGER NOT NULL DEFAULT 1000"),
    ("say_tick_bar_2", "INTEGER NOT NULL DEFAULT 2000"),
    ("tf_overlay_s", "INTEGER NOT NULL DEFAULT 0"),
    ("tf_anchor", "INTEGER NOT NULL DEFAULT 0"),
    ("foot_s", "INTEGER NOT NULL DEFAULT 0"),
    ("fused_auto_s", "INTEGER NOT NULL DEFAULT 0"),
    ("fused_bounce_on", "INTEGER NOT NULL DEFAULT 0"),
    ("fused_bar_exit", "INTEGER NOT NULL DEFAULT 0"),
    ("fused_settle_exit", "INTEGER NOT NULL DEFAULT 0"),
)


class Journal(ThreadedDB):
    """Trades and their settings. One row open per market at a time."""

    def __init__(self, path: str | Path = "liqmap.db"):
        super().__init__(path, SCHEMA)
        self._lock = threading.Lock()

    def _bootstrap(self, conn: sqlite3.Connection) -> None:
        """Create the tables, then add any column a later build grew.

        Rows written before a column existed keep their rows and read
        back with its default, which for `bar_ts` is zero -- and zero
        means "no candle recorded", which is what those trades
        honestly are. Nothing is rewritten: a logged trade is a fact,
        and inventing a candle id for one that never had one would
        put it into a cap it was never subject to.
        """
        super()._bootstrap(conn)
        have = {r[1] for r in
                conn.execute("PRAGMA table_info(journal_trades)")}
        for name, decl in _ADDED:
            if name not in have:
                conn.execute(
                    f"ALTER TABLE journal_trades ADD COLUMN {name} {decl}")
        have_s = {r[1] for r in
                  conn.execute("PRAGMA table_info(journal_settings)")}
        for name, decl in _ADDED_SETTINGS:
            if name not in have_s:
                conn.execute(
                    "ALTER TABLE journal_settings ADD COLUMN "
                    f"{name} {decl}")
        conn.commit()

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        try:
            yield self._conn
            self._conn.commit()
        except Exception:
            self._conn.rollback()
            raise

    # -- settings --------------------------------------------------------

    def settings(self, coin: str = "ES") -> Settings:
        r = self._conn.execute(
            "SELECT * FROM journal_settings WHERE coin=?",
            (str(coin),)).fetchone()
        if r is None:
            return Settings(coin=str(coin))
        return Settings(coin=r["coin"], auto=bool(r["auto"]),
                        tp_on=bool(r["tp_on"]), sl_on=bool(r["sl_on"]),
                        tp_ticks=float(r["tp_ticks"]),
                        sl_ticks=float(r["sl_ticks"]),
                        window_s=float(r["window_s"] or 900.0),
                        tick_bar=int(r["tick_bar"] or 5000),
                        tick_bar_3=int(r["tick_bar_3"] or 1000),
                        tick3_exit=bool(r["tick3_exit"]),
                        fused_ticks=int(r["fused_ticks"] or 10000),
                        fused_ofi=int(r["fused_ofi"] or 4000),
                        fused_bounce=int(r["fused_bounce"]),
                        fused_tf=int(r["fused_tf"]),
                        fused_tf2=int(r["fused_tf2"]),
                        fused_turn=int(r["fused_turn"] or 4),
                        # `or 12` WOULD DESTROY THE ZERO. It is a
                        # real setting here -- his literal answer
                        # -- so it is read as a value, not as a
                        # presence test.
                        fused_bounce_band=_snap_band_ticks(
                            r["fused_bounce_band"]),
                        fused_ofi_band=int(r["fused_ofi_band"]),
                        fused_src=int(r["fused_src"] or 0),
                        fused_ofi_bar=int(r["fused_ofi_bar"] or 500),
                        fused_tick_bar=int(r["fused_tick_bar"] or 1000),
                        say_tick_bar=int(r["say_tick_bar"] or 1000),
                        say_tick_bar_2=int(
                            r["say_tick_bar_2"] or 2000),
                        tf_overlay_s=int(r["tf_overlay_s"] or 0),
                        tf_anchor=bool(r["tf_anchor"]),
                        foot_s=int(r["foot_s"] or 0),
                        fused_auto_s=int(r["fused_auto_s"] or 0),
                        fused_bounce_on=bool(r["fused_bounce_on"]),
                        fused_bar_exit=bool(r["fused_bar_exit"]),
                        fused_settle_exit=bool(r["fused_settle_exit"]),
                        strategy=(r["strategy"] or "ofi"))

    def save_settings(self, s: Settings) -> Settings:
        with self._tx() as conn:
            conn.execute(
                "INSERT INTO journal_settings"
                " (coin, auto, tp_on, sl_on, tp_ticks, sl_ticks,"
                "  window_s, tick_bar, tick_bar_3, tick3_exit,"
                "  fused_ticks, fused_ofi, fused_bounce,"
                "  fused_tf, fused_tf2, fused_turn,"
                "  fused_bounce_band,"
                "  fused_ofi_band, fused_src, fused_ofi_bar,"
                "  fused_tick_bar, say_tick_bar, say_tick_bar_2,"
                "  tf_overlay_s, tf_anchor,"
                "  foot_s, fused_auto_s, fused_bounce_on,"
                "  fused_bar_exit, fused_settle_exit, strategy)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)"
                " ON CONFLICT(coin) DO UPDATE SET"
                " auto=excluded.auto, tp_on=excluded.tp_on,"
                " sl_on=excluded.sl_on, tp_ticks=excluded.tp_ticks,"
                " sl_ticks=excluded.sl_ticks,"
                " window_s=excluded.window_s,"
                " tick_bar=excluded.tick_bar,"
                " tick_bar_3=excluded.tick_bar_3,"
                " tick3_exit=excluded.tick3_exit,"
                " fused_ticks=excluded.fused_ticks,"
                " fused_ofi=excluded.fused_ofi,"
                " fused_bounce=excluded.fused_bounce,"
                " fused_tf=excluded.fused_tf,"
                " fused_tf2=excluded.fused_tf2,"
                " fused_turn=excluded.fused_turn,"
                " fused_bounce_band=excluded.fused_bounce_band,"
                " fused_ofi_band=excluded.fused_ofi_band,"
                " fused_src=excluded.fused_src,"
                " fused_ofi_bar=excluded.fused_ofi_bar,"
                " fused_tick_bar=excluded.fused_tick_bar,"
                " say_tick_bar=excluded.say_tick_bar,"
                " say_tick_bar_2=excluded.say_tick_bar_2,"
                " tf_overlay_s=excluded.tf_overlay_s,"
                " tf_anchor=excluded.tf_anchor,"
                " foot_s=excluded.foot_s,"
                " fused_auto_s=excluded.fused_auto_s,"
                " fused_bounce_on=excluded.fused_bounce_on,"
                " fused_bar_exit=excluded.fused_bar_exit,"
                " fused_settle_exit=excluded.fused_settle_exit,"
                " strategy=excluded.strategy",
                (s.coin, int(s.auto), int(s.tp_on), int(s.sl_on),
                 max(0.0, float(s.tp_ticks)),
                 max(0.0, float(s.sl_ticks)),
                 # A TICK WINDOW IS STORED NEGATIVE. The clamp
                 # below forced every value to 300 or 900, which
                 # would have erased a tick size on the first save.
                 # Negative is unambiguous: a window of seconds is
                 # never below zero.
                 # ONE OF THE OFFERED WINDOWS, AND NOTHING ELSE.
                 # The clamp exists so a junk value cannot reach the
                 # rule; it has to know every window that is offered
                 # or it silently rewrites the one that was picked.
                 # It erased tick windows once already.
                 _clamp_window(s.window_s),
                 max(1, int(s.tick_bar or 5000)),
                 max(1, int(s.tick_bar_3 or 1000)),
                 int(bool(s.tick3_exit)),
                 # ONE OF THE FOUR OFFERED PAIRS AND NOTHING ELSE.
                 # A pair with no builder behind it is not a
                 # slower reading, it is no reading at all.
                 *_snap_fused(s.fused_ticks, s.fused_ofi),
                 # ONE OF THE OFFERED PERCENTAGES. Zero is one of
                 # them and means "any give-back at all", so this
                 # cannot use `or` anywhere -- zero is a choice,
                 # not an absence.
                 _snap_bounce(s.fused_bounce),
                 # OFF, A CLOCK CANDLE, OR A TICK BAR -- AND
                 # NOTHING ELSE. Zero is off and is a choice, so no
                 # `or` on this path.
                 _snap_tf(s.fused_tf),
                 _snap_tf(s.fused_tf2),
                 # ONE OF THE OFFERED TICK BANDS. Unlike the
                 # bounce, zero is NOT offered here: a band of
                 # zero is a row that flips on every tick and
                 # says nothing at all.
                 _snap_turn(s.fused_turn),
                 # ZERO IS A CHOICE HERE TOO -- the raw tick bar
                 # body -- so this snaps rather than falling back.
                 _snap_band_ticks(s.fused_bounce_band),
                 # ONE OF THE OFFERED DURATIONS. Zero is off and
                 # is a choice, so nothing on this path may use
                 # `or` -- the same trap the bounce dial has.
                 # ZERO IS A CHOICE -- the bare sign -- so nothing
                 # on this path may use `or`.
                 _snap_band(s.fused_ofi_band),
                 (1 if int(s.fused_src or 0) else 0),
                 # ONE OF THE SIZES THAT HAS A BUILDER. A size with
                 # none is not a slower reading, it is no reading
                 # at all -- and both of these snap to the NEAREST
                 # silently if they get through.
                 _snap_ofi_bar(s.fused_ofi_bar),
                 _snap_tick_bar(s.fused_tick_bar),
                 _snap_tick_bar(s.say_tick_bar),
                 _snap_tick_bar(s.say_tick_bar_2),
                 # OFF, OR ONE OF THE PERIODS THAT EXIST.
                 # Anything else would draw a time candle the
                 # rest of the engine has no name for.
                 (int(s.tf_overlay_s)
                  if int(s.tf_overlay_s or 0) in TF_SECONDS else 0),
                 int(bool(s.tf_anchor)),
                 _snap_auto(s.foot_s),
                 _snap_auto(s.fused_auto_s),
                 int(bool(s.fused_bounce_on)),
                 int(bool(s.fused_bar_exit)),
                 int(bool(s.fused_settle_exit)),
                 s.strategy if s.strategy in STRATEGIES else "ofi"))
        return self.settings(s.coin)

    # -- trades ----------------------------------------------------------

    def open_trade(self, coin: str, side: str, px: float,
                   mode: str = "manual", ts: float | None = None,
                   tp: float = 0.0, sl: float = 0.0,
                   bar_ts: float = 0.0,
                   strategy: str = "ofi") -> Trade | None:
        """Open one. Returns None when one is already open.

        ONE AT A TIME, enforced here rather than in the page. A double
        click, a retried request and the auto rule firing on the same
        poll are three ways to end up with two rows for one position,
        and a journal that can hold two is a journal whose total is
        wrong in a way nobody will spot.
        """
        side = "up" if str(side).lower() in ("up", "buy", "long") \
            else "down"
        if not px or px <= 0:
            return None
        with self._lock:
            if self.open_trade_for(coin) is not None:
                return None
            with self._tx() as conn:
                cur = conn.execute(
                    "INSERT INTO journal_trades"
                    " (coin, side, mode, opened_ts, open_px, tp, sl,"
                    "  bar_ts, strategy)"
                    " VALUES (?,?,?,?,?,?,?,?,?)",
                    (str(coin), side, str(mode),
                     float(ts if ts is not None else time.time()),
                     float(px), float(tp), float(sl), float(bar_ts),
                     str(strategy)))
                new_id = int(cur.lastrowid)
        return self.get(new_id)

    def close_trade(self, coin: str, px: float, why: str = "manual",
                    ts: float | None = None) -> Trade | None:
        if not px or px <= 0:
            return None
        with self._lock:
            t = self.open_trade_for(coin)
            if t is None:
                return None
            with self._tx() as conn:
                conn.execute(
                    "UPDATE journal_trades SET closed_ts=?, close_px=?,"
                    " why=? WHERE id=?",
                    (float(ts if ts is not None else time.time()),
                     float(px), str(why), t.id))
        return self.get(t.id)

    def open_trade_for(self, coin: str) -> Trade | None:
        r = self._conn.execute(
            "SELECT * FROM journal_trades WHERE coin=? AND closed_ts IS"
            " NULL ORDER BY id DESC LIMIT 1", (str(coin),)).fetchone()
        return _trade_of(r) if r else None

    def get(self, trade_id: int) -> Trade | None:
        r = self._conn.execute(
            "SELECT * FROM journal_trades WHERE id=?",
            (int(trade_id),)).fetchone()
        return _trade_of(r) if r else None

    def coins(self) -> tuple:
        """Every market that has journal settings, so the stepper
        knows what to step without being told.

        From the SETTINGS table rather than the trades table: a
        market Chris has configured but not yet traded still needs
        stepping, and that is exactly the state a fresh strategy is
        in.
        """
        try:
            rows = self._conn.execute(
                "SELECT DISTINCT coin FROM journal_settings").fetchall()
        except Exception:                               # noqa: BLE001
            return ()
        return tuple(r["coin"] for r in rows if r["coin"])

    def sides_in_bar(self, coin: str, bar_ts: float,
                     strategy: str = "", strict: bool = False) -> tuple:
        """Which directions have already been opened in this candle.

        FROM THE TABLE, NOT FROM MEMORY. The column is driven by a
        poll and the process restarts; a cap counted in a variable
        would reset on both, which is indistinguishable from having
        no cap.
        """
        if not bar_ts:
            # NO BAR ID MEANS NO CAP, and an empty tuple here reads
            # to the caller as "this candle has taken nothing" --
            # which permits an entry on every single poll. A rule
            # capped at one trade a bar then takes them as fast as
            # the poll runs, which is indistinguishable from having
            # no rule at all.
            #
            # OPT-IN, and that is deliberate. Returning the sentinel
            # to everyone changes what the OFI, candle and footprint
            # rules do in a case Chris has not complained about, and
            # a strategy that silently stops trading is a worse
            # surprise than one that caps loosely. Only the caller
            # that genuinely depends on the cap asks for it.
            return ("?",) if strict else ()
        # PER STRATEGY. They share the table, so a window the OFI
        # rule has used must not block the candle rule from using it.
        sql = ("SELECT side FROM journal_trades WHERE coin=?"
               " AND bar_ts=?")
        args: list = [str(coin), float(bar_ts)]
        if strategy:
            sql += " AND strategy=?"
            args.append(str(strategy))
        rows = self._conn.execute(sql + " ORDER BY id", args).fetchall()
        return tuple(r["side"] for r in rows)

    def closed(self, coin: str, limit: int = 200,
               strategy: str = "") -> list:
        sql = ("SELECT * FROM journal_trades WHERE coin=?"
               " AND closed_ts IS NOT NULL")
        args: list = [str(coin)]
        if strategy:
            sql += " AND strategy=?"
            args.append(str(strategy))
        sql += " ORDER BY id DESC LIMIT ?"
        args.append(max(1, int(limit)))
        return [_trade_of(r) for r in
                self._conn.execute(sql, args).fetchall()]

    def stats(self, coin: str, limit: int = 1000,
              strategy: str = "") -> Stats:
        """TOTALS PER STRATEGY. Two rules share this table and a
        combined score measures neither."""
        return Stats(trades=self.closed(coin, limit, strategy))

    def delete(self, trade_id: int) -> bool:
        with self._tx() as conn:
            cur = conn.execute("DELETE FROM journal_trades WHERE id=?",
                               (int(trade_id),))
            return bool(cur.rowcount)

    def clear(self, coin: str) -> int:
        """Wipe this market's trades. Only ever on an explicit ask."""
        with self._tx() as conn:
            cur = conn.execute("DELETE FROM journal_trades WHERE coin=?",
                               (str(coin),))
            return int(cur.rowcount or 0)


def should_close(t: Trade, s: Settings, px: float,
                 agree: str, diverged: str = "",
                 window_rule: bool = False,
                 disagreed: str = "") -> str:
    """Why this open trade should end now, or "" to hold it.

    LOSING AGREEMENT IS NOT AN EXIT. ONLY A FLIP IS.

    It used to exit the moment the four stopped agreeing, and Chris
    watched it close for -1 tick over and over: the read is price
    against the OFI bar open and it crosses that open constantly, so
    agreement breaks for an instant, the trade closes, and the next
    look re-opens it. Each of those round trips gives back about a
    tick, and none of them was a decision about the market -- the
    exit was firing on noise.

    So a trade is held through anything that is not an opposite
    signal. Neutral holds. One of the four going quiet holds. Two
    against two holds. Only three of the four pointing the OTHER way
    ends it, and then the position turns rather than flattening.

    The stop is still checked before the target, because a move
    through both is recorded as stopped out -- the pessimistic
    reading, and the one that does not assume a fill.
    """
    if not t.open or not px:
        return ""
    ticks = t.ticks_at(px)
    if s.sl_on and s.sl_ticks > 0 and ticks <= -s.sl_ticks:
        return "sl"
    if s.tp_on and s.tp_ticks > 0 and ticks >= s.tp_ticks:
        return "tp"
    other = "down" if t.side == "up" else "up"
    if agree == other:
        return "flip"
    # ANY ONE OF THE THREE DISAGREEING ENDS A FUSION TRADE.
    #
    # Chris: "all 3 must agree for a entry if one disagrees it exits
    # that simple". Symmetric with the entry, which is the only way
    # it can be stated in one sentence and stay stated.
    #
    # THIS IS THE CONSTRUCTION THAT CHURNED, and it is allowed back
    # for a specific reason: what stops the churn now is not a
    # softer exit but a hard limit on ENTRIES. One trade per
    # 5-minute bar. The exit may fire as often as the tape makes it
    # fire; nothing can re-enter until a new 5m bar opens, so
    # fourteen trades in a few minutes is arithmetically impossible
    # -- the ceiling is twelve an hour.
    #
    # The caller passes the reason only when one of the three has
    # actually turned, so an empty string here means they still
    # agree.
    if disagreed:
        return "disagree"
    # THE DIVERGENCE EXIT IS OFF FOR A WINDOW SIGNAL.
    #
    # It was written when the signal was the OFI lean and price was
    # the separate confirmation: price turning meant the reason for
    # the trade had gone. Once the 15-minute window became the
    # signal, its mid candle is one of the three that FORM the
    # agreement -- so the exit fired the instant that candle ticked
    # the other way, while the OFI and the CVD still agreed and
    # price carried on. Chris watched trades close on a diverge and
    # the move continue without him.
    #
    # A trade now ends when the window agrees the OTHER way, or on a
    # target or a stop. `diverged` is still taken so a caller using
    # the old bucket rule keeps its behaviour, and it is ignored
    # when it is simply one of the three.
    if diverged and diverged == other and not window_rule:
        return "diverge"
    return ""


def decide(t: Trade | None, s: Settings, px: float,
           agree: str, taken: tuple = (),
           price: str = "",
           window_rule: bool = False,
           disagreed: str = "",
           max_per_bar: int = 0,
           advisory: bool = False) -> tuple[str, str]:
    """What the journal should do right now.

    ("open", side), ("close", why), or ("", reason) -- and the reason
    is never blank when nothing happens. A column that goes quiet
    without saying why is the failure that has cost the most time on
    this panel: it reads as a market with nothing in it, and it has
    meant a missing read, a stale cap and a switch left off.

    THE POLICY LIVES HERE, NOT IN THE ROUTE. It was in a route
    closure, where the only way to reach it was an HTTP request
    through a fixture that never produced agreement -- so a test that
    auto-off opens nothing passed while the check was deleted. A
    policy that cannot be called directly cannot be tested directly.

    AUTO ONLY EVER OPENS. Closing on a target or a stop happens
    whether auto is on or not, because those are settings Chris
    turned on: a journal that ignored them until he refreshed would
    be scoring trades he had already said he was out of. Closing on a
    FLIP is for auto rows only -- a trade he took by hand is his to
    end.

    RE-ENTRY IS IMMEDIATE AND THAT HAS A CONSEQUENCE. His rule: open
    whenever three of the four agree. After a target, the signal that
    opened the trade is usually still there, so the next look opens it
    again at about the price it just closed. The two pieces sum to the
    one move, which means the take profit changes the win RATE and not
    the total. Measured on the backtest before this was written:
    4/2, 2/2 and no levels at all came out at +216.00 to the cent.
    It is his call, it is stated here, and the column counts the
    re-entries so it can be seen happening rather than inferred.
    """
    if not px or px <= 0:
        return "", "no live price -- the tape has not printed"
    if t is not None and t.open:
        why = should_close(t, s, px, agree, price,
                           window_rule, disagreed)
        # ADVISORY MODE ANSWERS "what would you do", NOT "do it".
        #
        # Chris cannot get an Ironbeam API key until the account is
        # funded, so he is trading the signals by hand in the
        # meantime. For that he needs the EXIT called out as loudly
        # as the entry -- an exit he does not notice is an
        # unmanaged position, which is worse than a missed entry.
        #
        # But a hand-taken row is his to end, so the acting path
        # still suppresses a flip or a disagreement on it. The two
        # questions are different and this is the only difference
        # between them: advisory says what the rule sees, the
        # normal path says what the journal is allowed to do about
        # it. Sharing the function is what stops the panel
        # advertising one rule while the column follows another.
        if (why in ("flip", "diverge", "disagree")
                and t.mode != "auto" and not advisory):
            why = ""
        return ("close", why) if why else ("", "a trade is already open")
    if not s.auto and not advisory:
        return "", "AUTO is off -- the button says MANUAL"
    if agree not in ("up", "down"):
        return "", "no signal"
    # ONE TRADE PER DIRECTION, TWO PER CANDLE AT MOST.
    #
    # Chris: "its trading the same ofi candle over and over again it
    # gets out of the trade and immediately gets back in". Holding to
    # a flip stopped the exit churning; it did not stop the entry.
    # With re-entry immediate, one candle could be traded the same
    # way again and again -- and each of those is the same read, the
    # same bar and the same idea, charged a round trip every time.
    #
    # `taken` is the sides already opened in THIS candle.
    # THE SENTINEL FROM `sides_in_bar`: the candle could not be
    # identified. Refusing is the only safe reading -- an
    # unidentifiable candle cannot hold a one-trade cap, so allowing
    # the entry means allowing one on every poll.
    if "?" in taken:
        return "", ("the candle this would be counted against could "
                    "not be identified -- nothing opens until it can")
    if agree in taken:
        return "", f"this candle has already taken its {agree}"
    # THE TWO RULES COINCIDE AT TWO DIRECTIONS, so this one never
    # fires while the one above stands -- deleting it broke no test
    # until one was written that reaches it directly. Kept because
    # the cap is the stated rule and the per-direction rule is the
    # one most likely to be relaxed later.
    # THE CAP IS THE CALLER'S TO SET. The fusion rule passes 1 -- one
    # trade per 5-minute bar, whichever way it went -- because Chris
    # watched it take a profit and step straight back into the same
    # move: "it immediately jumps in for another trade without making
    # sure the parameters still hold true". A per-DIRECTION cap does
    # not stop that; the trade after a long is usually another long.
    # 0 means "the module default". MAX_PER_BAR is defined below
    # this function, so it cannot be the literal default -- a
    # default argument is evaluated when the def runs, and that is
    # before the constant exists.
    cap = max(1, int(max_per_bar or MAX_PER_BAR))
    if len(taken) >= cap:
        return "", (f"this candle has had its {cap} "
                    f"trade{'' if cap == 1 else 's'}")
    return "open", agree


STACK = ("15m", "5m", "1m")


def signal(says: dict, read: str, cvd: str = "",
           flip_ok: bool = True) -> tuple[str, str]:
    """The direction to trade, and what stopped it.

    Returns (side, blocked). `blocked` is "" when nothing stopped it,
    otherwise "imbalance" or "stack", and the side it would have
    taken is recoverable from `read`.

    THE OFI CANDLE AND THE CVD HAVE TO MATCH. Chris: "OFI candle has
    to match the direction of CVD in order for a trade to take place
    same 1 trade per OFI candle when they agree".

    The OFI is the book leaning -- what makes the candle green or
    red. The CVD is size that actually traded, by the side CME
    stated, and cannot be pulled back. A candle leaning one way while
    the aggressive size goes the other is a lean nobody is paying
    for, and that is the trade this refuses.

    Price was the confirmation for a while and is not any more; it is
    still carried and still drawn, and it still ends a trade when it
    diverges.

    TWO CVD CHECKS, AND THEY ARE NOT THE SAME ONE. This is the
    DIRECTION of the bar's CVD. `flip_ok` is narrower: whether
    anything printed behind the OFI's last turn. A bar can be bought
    overall and have nothing behind its most recent turn, and both
    are worth refusing.

    `read` here is the OFI side, which is the candle's colour: green
    is up, red is down. It is NOT price against the bar's open --
    that was measured and called the read for a while, and it is a
    different fact that disagrees often.

    THE STACK IS STILL A VETO AND ONLY A VETO, and only when all
    three point the other way. Two against is not a veto; a silent
    row is not opposed.

    FLAT IS NOT A DIRECTION, on either of them.
    """
    side = read if read in ("up", "down") else ""
    if not side:
        return "", ""
    if cvd != side:
        # A flat CVD has not taken a side, so there is nothing for
        # the candle to match.
        return "", "cvd-side"
    # CVD AT THE FLIP POINT. The OFI says book pressure has changed
    # direction; the CVD since that change says whether aggressive
    # size actually followed it. A turn with nothing printing behind
    # it is a suspect turn, and this is where those are refused.
    if not flip_ok:
        return "", "cvd"
    other = "down" if side == "up" else "up"
    if all(says.get(t) == other for t in STACK):
        return "", "stack"
    return side, ""


# ONE TRADE PER DIRECTION PER CANDLE, which is two at most since
# there are only two directions. Chris: "a trade is taken 1 time per
# direction per candle". It was two, then one, and is two again --
# the per-direction rule is the one he keeps restating and the cap
# follows from it.
MAX_PER_BAR = 2


# NO TRADE IN THE FIRST SECONDS OF A WINDOW. Chris: "we never take a
# trade at the very opening of the candle thats when the candle is
# unstable". A window a few events old has an OFI of a few hundred
# and a CVD of one print; its three can agree on almost nothing and
# the agreement means almost nothing.
#
# A fixed thirty seconds rather than a fraction: the instability is
# a property of how little has arrived, not of how long the window
# is, and the same thirty seconds carries about the same number of
# events whether the window is five minutes or fifteen.
WARMUP_S = 30.0

STRATEGIES = {
    "ofi": "OFI -- candle, OFI and CVD must agree",
    "candle": "Candle -- the window candle alone",
    "footprint": "Footprint -- candle and footprint imbalance agree",
    "fused": "Fused -- the tick bar and the OFI, read separately, agree",
    "timed": "Timed -- the 5m candle, guided in and out by the 1m",
    "stack": ("Stack + window -- all four of the window agree, then "
              "the traded row and the one below it"),
    # TWO TICK CHARTS AND NO CLOCK. Chris: "just between gate 2 and
    # gate 3 using gate 2 as the lead and gate 3 as the confirmation
    # with the same 5 second hold on gate 3".
    "ticks": ("Two tick charts -- gate 2 leads, gate 3 confirms and "
              "has to hold 5s"),
    # THE FUSED BAR, TRADED. Chris, after watching the panel: "the
    # auto trader will then trade the direction that is set ...
    # book down or up, price down or up and says moving together".
    "together": ("Moving together -- the fused bar's book and price "
                 "agree and have held 5s"),
}


def _snap_fused(ticks: int | float, ofi: int | float) -> tuple[int, int]:
    """The offered fused pair nearest the one asked for.

    THE SAME GUARD THE TICK SIZES HAVE, for a stronger reason: a
    tick size with no builder would at worst be a chart nobody
    drew, but a fused pair with no builder is a gate that reads
    nothing and says nothing, forever, with the selector showing
    the value that was picked.
    """
    from .fusedbar import PAIRS
    try:
        t, o = int(ticks or 0), int(ofi or 0)
    except (TypeError, ValueError):
        return PAIRS[-1]
    if (t, o) in PAIRS:
        return t, o
    return min(PAIRS, key=lambda k: abs(k[0] - t) + abs(k[1] - o))


def _snap_bounce(pct: int | float) -> int:
    """The offered bounce percentage nearest the one asked for.

    ZERO IS A REAL CHOICE HERE and means "any give-back at all", so
    nothing in this path may treat it as missing. `int(pct or 33)`
    would silently turn his tightest setting into his loosest.
    """
    from .fusedread import BOUNCE_CHOICES
    opts = [int(round(100.0 * c)) for c in BOUNCE_CHOICES]
    try:
        want = int(pct)
    except (TypeError, ValueError):
        return opts[-1]
    if want in opts:
        return want
    return min(opts, key=lambda o: abs(o - want))


# THE CLOCK CANDLES THE FUSED FILTERS OFFER. Seconds, positive.
TF_SECONDS: tuple[int, ...] = (60, 300, 900)

# AND THE TICK BARS, as print counts. Chris, opening the two
# filters up: "lets add ticks to it so we will have 1m, 5m 15m, 233
# tick, 512 tick, 500 tick, 1000 tick, 1500 tick, 2000 tick, 2500
# tick 3000 tick and 3500 tick".
TF_TICKS: tuple[int, ...] = (233, 500, 512, 1000, 1500, 2000, 2500,
                             3000, 3500)


def _snap_tf(value: int | float) -> int:
    """A fused filter setting, or 0 for off.

    STORED NEGATIVE FOR A TICK BAR. The same encoding `window_s`
    has used since tick windows were added, and for the same
    reason: these columns already hold seconds, a window of seconds
    is never below zero, and a negative cannot collide with one.
    `window_label` already renders -233 as "233t".

    NOTHING IT CANNOT READ GETS THROUGH. A value with no clock
    period and no builder behind it is not a slower reading, it is
    no reading at all -- and `_tick_now` snaps an unknown size to
    the NEAREST one it has, silently, so a junk value would come
    back as a real direction off the wrong chart.
    """
    try:
        want = int(value)
    except (TypeError, ValueError):
        return 0
    if want in TF_SECONDS:
        return want
    if want < 0 and -want in TF_TICKS:
        return want
    return 0


BOUNCE_BAND_CHOICES: tuple[int, ...] = (0, 4, 8, 12, 16, 24, 32)


def _snap_band_ticks(ticks: int | float) -> int:
    """One of the offered bounce bands, in ticks.

    ZERO IS A REAL CHOICE -- the raw tick bar body, which is the
    answer Chris gave when asked -- so nothing on this path may
    use `or`. Off is not a setting here; zero is.

    The rest are the measured ones: 4 gives a median dwell of
    19s, 8 gives 61s, 12 gives 133s, 16 gives 329s. 12 is the
    default because a trade targeting 29 ticks lives minutes.
    """
    try:
        want = int(round(float(ticks)))
    except (TypeError, ValueError):
        return 12
    return want if want in BOUNCE_BAND_CHOICES else 12


def _snap_band(pct: int | float) -> int:
    """One of the offered OFI bands, as a percentage.

    ZERO IS THE BARE SIGN and is a real choice, so this cannot
    fall back on `or` anywhere -- the same trap the bounce dial
    has.
    """
    from .fusedread import OFI_BAND, OFI_BAND_CHOICES
    opts = [int(round(100.0 * c)) for c in OFI_BAND_CHOICES]
    try:
        want = int(pct)
    except (TypeError, ValueError):
        return int(round(100.0 * OFI_BAND))
    return want if want in opts else int(round(100.0 * OFI_BAND))


def _snap_ofi_bar(n: int | float) -> int:
    """One of the OFI chart's own sizes, in contracts."""
    from .ofibar import LADDER
    try:
        want = int(n)
    except (TypeError, ValueError):
        return 500
    return want if want in LADDER else 500


def _snap_tick_bar(n: int | float) -> int:
    """One of the tick chart's own sizes, or a timeframe.

    A TIMEFRAME IS STORED NEGATIVE, in seconds -- the same trick
    the tick window uses a few lines up, and for the same reason:
    one column, two kinds of thing, and no way to confuse them.
    -900 is the 15-minute candle, 1000 is the 1,000-print bar, and
    there is no number that could be either.

    Chris: "what im asking for is for the reader to read the 15
    minute like it reads a tick chart" -- so the control that
    picks what a reader reads has to be able to name one.
    """
    from .tickbar import PER_BAR_CHOICES
    try:
        want = int(n)
    except (TypeError, ValueError):
        return 1000
    if want < 0:
        # IT STAYS NEGATIVE. Flipping the sign here would store a
        # 15-minute selection as 900, which is not a tick size the
        # chart offers and not a timeframe any more either -- the
        # sign IS the kind.
        return want if -want in TF_SECONDS else 1000
    return want if want in PER_BAR_CHOICES else 1000


def _snap_auto(secs: int | float) -> int:
    """One of the offered bar durations, or 0 for off."""
    from .fusedbar import AUTO_CHOICES
    try:
        want = int(secs)
    except (TypeError, ValueError):
        return 0
    return want if want in AUTO_CHOICES else 0


def _snap_turn(ticks: int | float) -> int:
    """The offered turning band nearest the one asked for.

    ZERO IS NOT ON THE LIST, so unlike `_snap_bounce` this one may
    fall back on a default -- a band of zero ticks would flip the
    row on every print and it is not a setting anyone picked.
    """
    from .fusedread import TURN_CHOICES, TURN_TICKS
    opts = [int(c) for c in TURN_CHOICES]
    try:
        want = int(ticks)
    except (TypeError, ValueError):
        return int(TURN_TICKS)
    if want in opts:
        return want
    if want <= 0:
        return int(TURN_TICKS)
    return min(opts, key=lambda o: abs(o - want))


def _clamp_window(window_s: float) -> float:
    """The nearest window this engine actually offers.

    A junk value must not reach the rule, but the clamp has to know
    every window on the selector or it rewrites a valid choice into
    something the user did not pick -- which is how a tick window
    came back as 900 on its first save.
    """
    try:
        w = float(window_s or 900.0)
    except (TypeError, ValueError):
        return 900.0
    if w < 0:                       # a tick chart, carried negative
        return w
    if w <= 60.0:
        return 60.0
    return 300.0 if w <= 300.0 else 900.0


def window_label(window_s: float) -> str:
    """What the traded chart is called: "5m", "15m" or "5000t".

    Chris: "what if we traded the tick chart instead of the time
    chart ... a tick chart is really no different then a time chart
    only difference is a tick chart prints every other 5000ts".

    He is right, and it is why this is a label rather than a second
    rule: everything downstream wants an open, a high, a low, a
    close and a volume, and it does not care whether the bar was cut
    by a clock or by a count.

    A TICK WINDOW IS STORED NEGATIVE. `window_s` is a REAL column
    that was clamped to 300 or 900 on every save, so a tick size
    needed a value that clamp could not destroy and that no window
    of seconds can collide with.
    """
    try:
        w = float(window_s or 0.0)
    except (TypeError, ValueError):
        return "15m"
    if w < 0:
        return f"{int(round(-w))}t"
    if w <= 0.0:
        return "15m"               # no window given: the default
    if w <= 60.0:
        return "1m"
    return "5m" if w <= 300.0 else "15m"


def window_signal(win: dict, strategy: str = "ofi",
                  fp: str = "", fused: dict | None = None) -> tuple[str, str]:
    """The direction a 15-minute window is trading, and what stopped it.

    ALL THREE THE SAME WAY: the mid-price candle, the net OFI and the
    net CVD, every one of them rebuilt from the raw events over the
    same fifteen minutes. Chris: "this is not taking trades when the
    15 minute window shows that all 3 are the same directions".

    THIS REPLACES THE BUCKET CANDLE AS THE SIGNAL. The two were
    separate systems -- the column traded the 2,000-contract bar
    while the window was only ever a comparison panel -- and nothing
    on the screen said so, which is how he came to expect a trade
    from an agreement that drove nothing.

    FLAT IS NOT A DIRECTION, on any of the three. Three zeros are not
    three signals pointing together, and a window with nothing in it
    would otherwise read as the strongest kind there is.

    No flip confirmation here. That check asked whether anything
    printed behind the OFI's last turn INSIDE a bucket bar; over a
    fifteen-minute window the CVD agreeing is that question already
    answered.
    """
    # THE FUSED STRATEGY DOES NOT READ THE WINDOW AT ALL.
    #
    # It reads TWO INDEPENDENT SERIES -- the tick bar, which knows
    # nothing about the book, and the OFI bar, which knows nothing
    # about how many prints it took -- and asks each the same
    # question: which way are you pointing right now. Chris: "they
    # should read independent but have the same directional interest
    # for a trade to happen".
    #
    # Both readings are of the bar being BUILT, not the last closed
    # one: "this is a intrabar strategy not at close". Reading closed
    # bars would be late by a bar on each series, and reading the
    # window would put it back on the clock it was built to escape.
    #
    # Checked BEFORE the window guards below, because a fused signal
    # must not be refused for "no window yet" when the window is not
    # what it is looking at.
    # THE TIMED RULE READS TWO TIME CANDLES AND NOTHING ELSE.
    #
    # The 5-minute names the direction and the 1-minute says whether
    # the fight inside it is continuation or pullback. Checked here
    # with the fused rule, before the window guards, because like
    # that one it does not look at the window at all and must not be
    # refused for "no window yet".
    if strategy == "timed":
        if not fused:
            return "", "no reading from the 1m or the 5m yet"
        side = str(fused.get("side") or "")
        if side in ("up", "down"):
            return side, ""
        return "", (str(fused.get("why") or "")
                    or "the 1m and the 5m do not agree")

    # THE STACK RULE READS THE WINDOW AND THE STACK, IN THAT ORDER.
    #
    # Checked here with the fused and timed rules -- before the
    # window guards below -- not because it ignores the window, but
    # because it owns its own warmup and its own flat handling and
    # must not be refused by guards written for a three-leg rule.
    #
    # Chris watched all four of candle/OFI/CVD/footprint read DOWN
    # and no trade follow. Nothing was broken: no strategy here ever
    # asked for all four. `ofi` wants three, `footprint` wants two,
    # and the two intrabar rules return before the window is read at
    # all. A panel showing an agreement that drives nothing reads as
    # broken whichever way round the fault is.
    if strategy == "stack":
        if not fused:
            return "", "no window or stack reading yet"
        side = str(fused.get("side") or "")
        if side in ("up", "down"):
            return side, ""
        return "", (str(fused.get("why") or "")
                    or "the window and the stack do not agree")

    # THE TWO-TICK RULE READS NO WINDOW EITHER.
    #
    # Checked up here with the other intrabar rules, before the
    # window guards below, because it has no timeframe at all --
    # being refused for "no window yet" would block a rule that was
    # never going to look at one.
    # THE FUSED-BAR RULE READS NO WINDOW EITHER. Checked up here
    # with the other intrabar rules, before the window guards
    # below: it reads one fused candle and nothing else, and being
    # refused for "no window yet" would block a rule that was never
    # going to look at one.
    if strategy == "together":
        if not fused:
            return "", "no fused bar reading yet"
        side = str(fused.get("entry") or "")
        if side in ("up", "down"):
            return side, ""
        return "", (str(fused.get("why") or "")
                    or "the book and price are not moving together")

    if strategy == "ticks":
        if not fused:
            return "", "no reading from either tick chart yet"
        side = str(fused.get("side") or "")
        if side in ("up", "down"):
            return side, ""
        return "", (str(fused.get("why") or "")
                    or "the two tick charts do not agree")

    if strategy == "fused":
        if not fused:
            return "", "no reading from the tick bar or the OFI yet"
        side = str(fused.get("side") or "")
        if side in ("up", "down"):
            return side, ""
        return "", (str(fused.get("why") or "")
                    or "the tick bar and the OFI do not agree")

    if not win:
        return "", "no window yet"
    into = float(win.get("ts_last") or 0.0) - float(
        win.get("start_ts") or 0.0)
    if into < WARMUP_S:
        return "", (f"the window is {int(into)}s old -- nothing is "
                    f"taken in the first {int(WARMUP_S)}s, that is "
                    "when it is least settled")
    candle = win.get("mid_dir") or ""
    ofi = win.get("ofi_dir") or ""
    cvd = win.get("cvd_dir") or ""
    if candle not in ("up", "down"):
        return "", "the window candle is flat"
    if strategy == "footprint":
        # THE DIAGONAL IMBALANCE, not the delta and not the book.
        # It counts price levels where one side's aggression beat the
        # diagonal it was measured against -- which is a different
        # question from "who traded more" and from "which way is the
        # book leaning", and Chris wants it as the confirmation
        # because it is the one he reads off the footprint by eye.
        if fp not in ("up", "down"):
            return "", "the footprint shows no imbalance either way"
        if fp != candle:
            return "", (f"the candle is {candle} but the footprint "
                        f"imbalance is {fp}")
        return candle, ""
    if strategy == "candle":
        # THE CANDLE STRATEGY. The window's own candle and nothing
        # else -- one trade per direction per window, so a candle
        # that turns inside its window is traded both ways. Chris
        # wants it beside the OFI rule to see which is worth more.
        return candle, ""
    off = []
    if ofi != candle:
        off.append(f"OFI is {ofi or 'flat'}")
    if cvd != candle:
        off.append(f"CVD is {cvd or 'flat'}")
    if off:
        return "", (f"the candle is {candle} but " + " and ".join(off))
    return candle, ""
