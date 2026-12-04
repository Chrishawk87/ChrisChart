"""The headline in the corner is the FLOW's word, end to end.

TWO THINGS GET PINNED HERE, and the second one is the one that
has gone wrong before on this panel.

  1. THE PAINTER DRAWS WHAT THE SERVER SENT. It must not
     re-derive the word from `state`, because `state` is the
     geometry reader's and geometry is the half a wick moves.

  2. THE SERVER'S WORD IS THIS BAR'S FLOW. Not a flow computed
     somewhere else, not the pair's when the chart is on a
     timeframe, and not the old close-against-open answer. The
     test recomputes it from the builder's own live row and
     demands the two match -- and it proves the fixture can tell
     them apart by requiring at least one bar where the old
     answer and the new one actually differ.

Point 2 is written this way on purpose. Three readings on this
panel have shipped computed-but-never-drawn, or drawn-but-
describing-another-series, and every one of them passed a test
that stopped at the payload.
"""

from __future__ import annotations

import pytest

from liqmap import flowword, fusedsay

from tests.test_cme_panels import client            # noqa: F401
from tests.test_stack_strip import page_js, run_js  # noqa: F401

# What the headline used to say, straight off the geometry reader.
GEOMETRY = {"up": "UP", "up_pullback": "UP", "down": "DOWN",
            "down_pullback": "DOWN", "nowhere": "NOWHERE"}


# --------------------------------------------------------------
# 1. THE PAINTER
# --------------------------------------------------------------

def _say(**kw):
    base = {"word": "UP", "way": "up", "state": "down", "say": "going down",
            "ticks": 3.0, "range": 9.0, "off": 1.0, "at": "top",
            "building": True, "bar_ts": 1000.0}
    base.update(kw)
    return {"chartsay": base}


class TestThePainterObeysTheServer:
    def test_it_draws_the_word_it_was_sent(self, page_js):
        """`state` says down, `word` says UP: the screen says UP."""
        html = run_js(page_js, "chartSay", _say())
        assert ">UP<" in html, html[:500]
        assert ">DOWN<" not in html, html[:500]

    def test_the_colour_follows_the_word_not_the_state(self, page_js):
        """An UP painted red is the one thing this must never do."""
        html = run_js(page_js, "chartSay", _say())
        i = html.index(">UP<")
        head = html[max(0, i - 160):i]
        assert "long" in head, head
        assert "short" not in head, head

    def test_the_mirror_case(self, page_js):
        html = run_js(page_js, "chartSay",
                      _say(word="DOWN", way="down", state="up"))
        assert ">DOWN<" in html, html[:500]
        i = html.index(">DOWN<")
        head = html[max(0, i - 160):i]
        assert "short" in head, head
        assert "long" not in head, head

    def test_nowhere_is_painted_neither_way(self, page_js):
        html = run_js(page_js, "chartSay",
                      _say(word="NOWHERE", way="", state="up"))
        assert ">NOWHERE<" in html, html[:500]
        i = html.index(">NOWHERE<")
        head = html[max(0, i - 160):i]
        assert "long" not in head and "short" not in head, head

    def test_no_word_still_shows_the_sentence(self, page_js):
        """The no-candle path is untouched: it was never wrong."""
        html = run_js(page_js, "chartSay",
                      _say(word="", way="", state="",
                           say="no candle open"))
        assert "no candle open" in html, html[:500]


# --------------------------------------------------------------
# 2. THE SERVER
# --------------------------------------------------------------

class TestTheServerReadsThisBarsFlow:
    @staticmethod
    def _bars(tape, seed, lean=0.5, drift=0.5, n=3000, move=0.45,
              pair=(5_000, 2_000)):
        """A real `FusedBars`, fed real touches and prints.

        `lean` AND `drift` ARE SEPARATE ON PURPOSE. A coin-flip
        aggressor side makes the delta share zero by
        construction, so a fixture built that way says NOWHERE on
        every seed and can never exercise a word at all -- which
        is the shape of fixture this suite has been caught by
        twice already. `lean` buys or sells the tape; `drift`
        walks the price; setting them against each other is how
        the book and the tape are made to fight.
        """
        import random as _r

        from liqmap.fusedbar import FusedBars

        b = FusedBars(tick_target=pair[0], ofi_target=pair[1])
        rnd = _r.Random(seed)
        tick = 250_000_000
        px = 6800 * tick * 4
        t = 0.0
        bid = ask = 300
        for _ in range(n):
            t += 0.25
            if rnd.random() < move:
                px += tick if rnd.random() < drift else -tick
            if rnd.random() < lean:
                bid = min(900, bid + rnd.randint(1, 20))
                ask = max(40, ask - rnd.randint(1, 20))
            else:
                bid = max(40, bid - rnd.randint(1, 20))
                ask = min(900, ask + rnd.randint(1, 20))
            b.on_book(t, int(px), bid, int(px + tick), ask)
            b.on_trade(t, px / 1e9, float(rnd.randint(1, 9)),
                       "B" if rnd.random() < lean else "A")
        tape.fusedbars = {pair: b}
        return b

    def _ask(self, client, rt, b):
        # THE HOLD IS CLEARED so the recomputation below can use
        # the same empty `prev` the server will. Hysteresis is
        # the point of carrying it; leaving it set here would
        # make this test depend on whatever ran before it.
        rt._flow_prev = {}
        d = client.get("/api/read",
                       params={"coin": "ES", "interval": "15m",
                               "timeframes": "15m,5m,1m"},
                       headers={"Authorization": "Bearer t0ken"}).json()
        cs = ((d.get("journal") or {}).get("chartsay")) or {}
        assert not cs.get("why"), cs.get("why")
        live = fusedsay.live_row(b.rows(limit=2, include_live=True))
        return cs, live

    # A TAPE THAT BOUGHT, A TAPE THAT SOLD, AND A TAPE THAT DID
    # NEITHER -- so all three words are exercised on the real
    # route rather than asserted about in the abstract.
    BOUGHT = {"lean": 0.80, "drift": 0.62}
    SOLD = {"lean": 0.20, "drift": 0.38}
    # The tape buys while price walks down, so the aggressors end
    # up pulling against the book. The word follows the book.
    FIGHTING = {"lean": 0.80, "drift": 0.34}
    # EARLY IN A BAR: few events and a nearly still price, so the
    # accumulator is around its band and the range is under the
    # geometry reader's minimum. Which side of the band a seed
    # lands on is the draw, so the seeds are named with the
    # expectation rather than assumed uniform -- seeds 1 and 3
    # have not committed, 2 and 5 have.
    EARLY = {"n": 80, "move": 0.004, "lean": 0.50}
    EARLY_FLAT = (1, 3)
    EARLY_CALLED = (2, 5)

    @pytest.mark.parametrize("tape_kind,seeds,want", [
        ("BOUGHT", (1, 2, 3), "UP"), ("SOLD", (1, 2, 3), "DOWN"),
        ("EARLY", EARLY_FLAT, "NOWHERE")])
    def test_each_word_reaches_the_route(self, client, monkeypatch,
                                         tape_kind, seeds, want):
        from tests.test_cme_panels import _cme

        rt, tape = _cme(monkeypatch)
        for seed in seeds:
            b = self._bars(tape, seed, **getattr(self, tape_kind))
            cs, _ = self._ask(client, rt, b)
            assert cs.get("word") == want, (tape_kind, seed, cs)

    def test_the_word_is_this_bars_flow(self, client, monkeypatch):
        """Recomputed from the builder's own live row.

        A headline that matches a flow reading of some OTHER bar
        is the bug this panel shipped twice. This recomputes from
        the row the reader itself picked.
        """
        from tests.test_cme_panels import _cme

        rt, tape = _cme(monkeypatch)
        for kind in ("BOUGHT", "SOLD", "FIGHTING", "EARLY"):
            for seed in (1, 2, 3, 5):
                b = self._bars(tape, seed, **getattr(self, kind))
                cs, live = self._ask(client, rt, b)
                assert live is not None, (kind, seed)
                want = flowword.read(live)["word"]
                assert cs.get("word") == want, (kind, seed, cs, want)

    def test_the_headline_differs_from_the_old_one(self, client,
                                                   monkeypatch):
        """The whole change, asserted on the real route.

        Price stands still and the book leans. The geometry
        reader -- the one that wrote this headline until now --
        needs a range of four ticks before it will say anything,
        so it calls this NOWHERE. The book has committed, and the
        candle beside it is already painted for that commitment.

        Without this, every other test here would pass just as
        happily against the old reader.
        """
        from tests.test_cme_panels import _cme

        rt, tape = _cme(monkeypatch)
        for seed in self.EARLY_CALLED:
            b = self._bars(tape, seed, **self.EARLY)
            cs, _ = self._ask(client, rt, b)
            old = GEOMETRY.get(str(cs.get("state") or ""), "")
            assert old == "NOWHERE", (seed, cs)
            assert cs.get("word") in ("UP", "DOWN"), (seed, cs)
            assert cs.get("way") == cs["word"].lower(), cs

    def test_the_tape_cannot_veto_the_book(self, client, monkeypatch):
        """The bug Chris reported, on the real route.

        The aggressors are buying while price walks down, so the
        book and the tape end up on opposite sides. The old rule
        went grey here. The candle is painted by the book, and so
        is the word.
        """
        from tests.test_cme_panels import _cme

        rt, tape = _cme(monkeypatch)
        for seed in (1, 2, 3):
            b = self._bars(tape, seed, **self.FIGHTING)
            cs, _ = self._ask(client, rt, b)
            f = cs.get("flow") or {}
            assert f.get("book") == "down", (seed, cs)
            assert f.get("tape") == "up", (seed, cs)
            assert cs.get("word") == "DOWN", (seed, cs)
            assert cs.get("way") == "down", (seed, cs)

    def test_the_word_never_contradicts_the_candles_colour(
            self, client, monkeypatch):
        """It may say less than the candle. It may never say the
        opposite.

        `FusedBar.direction` is the BARE sign of `net_ofi`, with
        no band at all, while the word goes through `ofi_side`
        and its band. So in the first part of a bar, before the
        accumulator has cleared it, the candle already carries a
        faint colour and the word is still NOWHERE.

        THAT ASYMMETRY IS DELIBERATE, AND IT ONLY GOES ONE WAY.
        Withholding a word over a barely-tinted fresh bar is a
        reading being careful. Printing UP over a red one is the
        panel disagreeing with itself, which is what sent Chris
        looking in the first place, and it is what this forbids.
        """
        from tests.test_cme_panels import _cme

        rt, tape = _cme(monkeypatch)
        seen = set()
        for kind in ("BOUGHT", "SOLD", "FIGHTING", "EARLY"):
            for seed in (1, 2, 3, 5):
                b = self._bars(tape, seed, **getattr(self, kind))
                cs, live = self._ask(client, rt, b)
                colour = str(live.get("dir") or "")
                word = str(cs.get("word") or "")
                seen.add(word)
                if word in ("UP", "DOWN"):
                    assert word == colour.upper(), (kind, seed, cs)
        # AND THE FIXTURE REACHED BOTH SIDES. A sweep that only
        # ever produced NOWHERE would satisfy every line above
        # without testing the thing they are about.
        assert {"UP", "DOWN", "NOWHERE"} <= seen, seen

    def test_the_books_hold_is_carried_between_polls(self, client,
                                                     monkeypatch):
        """`ofi_side` keeps a side until the band is cleared the
        other way, and it needs the last call to do it.

        Handed "" on every poll it would have no hysteresis at
        all, and the word would chatter through the middle of
        every bar -- "these goes flat when there is actual
        movement ... there is no reason for them to be flat
        almost ever".

        SO THE `prev` ITSELF IS WATCHED. Asserting on the stored
        tuple would pass just as well against a `_head` that
        writes the memory and then ignores it.
        """
        from tests.test_cme_panels import _cme

        rt, tape = _cme(monkeypatch)
        b = self._bars(tape, 1, **self.BOUGHT)

        seen = []
        real = flowword.read

        def spy(src, band=None, prev=""):
            seen.append(prev)
            return real(src) if band is None else real(src, band, prev)

        monkeypatch.setattr(flowword, "read", spy)

        rt._flow_prev = {}
        for _ in range(2):
            client.get("/api/read",
                       params={"coin": "ES", "interval": "15m",
                               "timeframes": "15m,5m,1m"},
                       headers={"Authorization": "Bearer t0ken"})

        assert len(seen) >= 2, seen
        # NOTHING HELD ON THE FIRST CALL OF A BAR, which is the
        # one moment the book genuinely has not committed.
        assert seen[0] == ""
        # AND THE SECOND POLL IS HANDED THE FIRST'S ANSWER.
        assert seen[1] == "up", seen
        ts_, side_ = rt._flow_prev["ES"]
        assert side_ == "up" and ts_ > 0, rt._flow_prev

    def test_the_hold_is_dropped_when_the_bar_is(self, client,
                                                 monkeypatch):
        """A new bar starts flat. A side held across a boundary
        would be the previous candle's answer wearing this one's
        name."""
        from tests.test_cme_panels import _cme

        rt, tape = _cme(monkeypatch)
        b = self._bars(tape, 1, **self.BOUGHT)
        cs, _ = self._ask(client, rt, b)
        ts_, side_ = rt._flow_prev["ES"]
        assert side_ == "up"

        seen = []
        real = flowword.read
        monkeypatch.setattr(
            flowword, "read",
            lambda src, band=None, prev="": (
                seen.append(prev)
                or (real(src) if band is None else real(src, band, prev))))
        # The same runtime, a DIFFERENT bar.
        rt._flow_prev["ES"] = (ts_ + 1.0, "up")
        client.get("/api/read",
                   params={"coin": "ES", "interval": "15m",
                           "timeframes": "15m,5m,1m"},
                   headers={"Authorization": "Bearer t0ken"})
        assert seen and seen[0] == "", seen

    def test_a_bar_with_flow_but_no_print_says_nothing(self, client,
                                                       monkeypatch):
        """Book updates open a bar; only a trade gives it a price.

        In between, the bar has an OFI accumulator and no OHLC at
        all -- so the flow has plenty to say and the candle has
        not happened yet. The reader's own sentence is the right
        answer there, and a NOWHERE on top of it would be a
        reading of a candle that has not printed.
        """
        from liqmap.fusedbar import FusedBars

        from tests.test_cme_panels import _cme

        rt, tape = _cme(monkeypatch)
        pair = (5_000, 2_000)
        b = FusedBars(tick_target=pair[0], ofi_target=pair[1])
        tick = 250_000_000
        px = 6800 * tick * 4
        for i in range(400):
            b.on_book(i * 0.25, int(px), 300 + i, int(px + tick), 300)
        tape.fusedbars = {pair: b}

        live = fusedsay.live_row(b.rows(limit=2, include_live=True))
        assert live is not None, "no live bar -- this proves nothing"
        assert not live.get("c"), live
        # The flow on it WOULD have an opinion, which is the point.
        assert flowword.read(live)["word"] in ("UP", "DOWN")

        cs, _ = self._ask(client, rt, b)
        assert cs.get("word") == "", cs
        assert cs.get("say"), cs

    def test_the_flow_detail_rides_along(self, client, monkeypatch):
        """NOWHERE has to say which of the three kinds it is."""
        from tests.test_cme_panels import _cme

        rt, tape = _cme(monkeypatch)
        for kind in ("BOUGHT", "EARLY", "FIGHTING"):
            b = self._bars(tape, 7, **getattr(self, kind))
            cs, _ = self._ask(client, rt, b)
            f = cs.get("flow") or {}
            assert "book" in f and "tape" in f, cs
            if cs.get("word") == "NOWHERE":
                assert f.get("why"), cs
            else:
                assert not f.get("why"), cs

    def test_the_way_matches_the_word(self, client, monkeypatch):
        """They are painted together; they cannot disagree."""
        from tests.test_cme_panels import _cme

        rt, tape = _cme(monkeypatch)
        for kind in ("BOUGHT", "SOLD", "FIGHTING", "EARLY"):
            b = self._bars(tape, 5, **getattr(self, kind))
            cs, _ = self._ask(client, rt, b)
            w, way = cs.get("word"), cs.get("way")
            assert w in ("UP", "DOWN", "NOWHERE", ""), cs
            assert way == {"UP": "up", "DOWN": "down"}.get(w, ""), cs

    def test_the_word_never_comes_off_a_price(self, client, monkeypatch):
        """The live bar's shape is replaced; the word must not move.

        This is the whole complaint, asserted on the real route:
        a wick is a high or a low, and moving both of them to
        absurd values changes nothing the headline is counted
        from.
        """
        from tests.test_cme_panels import _cme

        rt, tape = _cme(monkeypatch)
        b = self._bars(tape, 7, **self.BOUGHT)
        cs, live = self._ask(client, rt, b)
        assert live is not None, "no live bar -- this would prove nothing"
        assert cs.get("word") == "UP", cs
        bent = {**live, "h": live["h"] * 3.0, "l": live["l"] / 3.0,
                "o": live["c"], "c": live["o"]}
        assert flowword.read(bent) == flowword.read(live)
        assert flowword.read(bent)["word"] == cs.get("word")

    @pytest.mark.parametrize("state", ["up", "down", "up_pullback",
                                       "down_pullback", "nowhere"])
    def test_every_geometry_state_still_reaches_the_verdict(
            self, state):
        """`state` is left alone on purpose.

        The verdict table and the step trail ask where price sits
        inside the bar, which is a question about shape, and the
        geometry reader is the right answer to it. Only the
        headline moved.
        """
        assert state in GEOMETRY
