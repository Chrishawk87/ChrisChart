"""Both CVDs as one row, and only while they agree.

Chris, asked which of the two lines should feed it: "what if we did
both but as a single row and show when they both actually agree".

NOTHING NEW DECIDES THIS. `CVDCross` has been running on the tape
since long before this row existed and its `side` is already that
rule, written once:

    side = book_dir if (book_dir == tape_dir and book_dir != FLAT)
           else FLAT

So the row is a transcription, exactly like the OFI and tick rows
are transcriptions of the renderer. The tests below therefore drive
a REAL `CVDCross` with real book updates and real prints and check
the row against what that engine says -- not against a dict someone
wrote by hand to make the panel look right.

THE BLANK IS THE COMMON CASE HERE, and that is the point rather
than a fault. Two independent measurements of the same market
disagree most of the time; their agreement is worth something
BECAUSE it is rare. What matters is that a blank says which half
disagreed, because a row that goes quiet without saying why is the
state Chris has objected to every single time it has appeared.
"""

from __future__ import annotations

import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from liqmap.cvdcross import BUY, FLAT, SELL, CVDCross  # noqa: E402

SRC = ROOT / "liqmap"
T0 = 1_700_000_000.0


class FakeTape:
    """Only what `_cvd_now` reaches for."""

    def __init__(self, eng=None):
        self.cvdcross = eng


class FakeSvc:
    def __init__(self, tape):
        self.tape = tape


class FakeRt:
    def __init__(self, eng=None, tape=True):
        self.ofi = FakeSvc(FakeTape(eng)) if tape else None


def cvd_now():
    """The helper itself, lifted out of `web.py`'s closure.

    It is defined inside `create_app`, so there is no import that
    reaches it. Executing the source is the honest alternative to
    copying the logic into the test, which would test the copy.
    """
    src = (SRC / "web.py").read_text()
    i = src.index("    def _cvd_now(rt_) -> dict:")
    end = src.index("\n    def ", i + 10)
    body = src[i:end]
    body = "\n".join(ln[4:] if ln.startswith("    ") else ln
                     for ln in body.split("\n"))
    ns: dict = {}
    exec(compile(body, "web.py:_cvd_now", "exec"), ns)  # noqa: S102
    return ns["_cvd_now"]


def push(eng, n: int, book: str, tape: str, t0: float = T0,
         step: float = 1.0) -> None:
    """Drive the engine so each line leans the way asked.

    BOOK leans by SIZE AT THE INSIDE -- bid growing against a
    steady ask is the book leaning up. TAPE leans by aggressor.
    Both are what the engine actually measures; nothing here sets
    a direction directly.
    """
    bid, ask = 5800.00, 5800.25
    bsz = asz = 100.0
    for i in range(1, n + 1):
        t = t0 + i * step
        if book == "up":
            bsz += 25.0
        elif book == "down":
            asz += 25.0
        eng.on_book(bid, bsz, ask, asz, t)
        if tape in ("up", "down"):
            eng.on_trade(t, BUY if tape == "up" else SELL, 50.0, ask)


def engine() -> CVDCross:
    # Short windows so a test does not have to push thousands of
    # updates to get past the warm-up.
    return CVDCross(sample_s=0.0, tau_s=2.0, warm_at=2,
                    stat_window=30)


class TestTheRowIsTheEnginesOwnVerdict:
    def test_it_reports_the_side_the_engine_reports(self):
        fn = cvd_now()
        for book, tape in (("up", "up"), ("down", "down"),
                           ("up", "down"), ("down", "up")):
            eng = engine()
            push(eng, 60, book, tape)
            got = fn(FakeRt(eng))
            want = eng.snapshot().side
            assert got["dir"] == ("" if want in ("", FLAT) else want), \
                f"{book}/{tape}: row {got['dir']!r} engine {want!r}"

    def test_it_recomputes_nothing(self):
        """A SECOND IMPLEMENTATION OF THE AGREEMENT RULE is a
        second chance to disagree with the chart drawing the same
        two lines, which this engine has done three times."""
        import ast as _ast
        src = (SRC / "web.py").read_text()
        i = src.index("    def _cvd_now(rt_) -> dict:")
        fn = src[i:src.index("\n    def ", i + 10)]
        # CODE ONLY. The docstring QUOTES the engine's rule, and an
        # assertion that reads prose passes or fails on a comment --
        # four tests in this suite have done exactly that.
        body = "\n".join(ln[4:] if ln.startswith("    ") else ln
                          for ln in fn.split("\n"))
        tree = _ast.parse(body)
        for node in _ast.walk(tree):
            if isinstance(node, (_ast.FunctionDef, _ast.AsyncFunctionDef,
                                 _ast.ClassDef, _ast.Module)):
                if (node.body and isinstance(node.body[0], _ast.Expr)
                        and isinstance(node.body[0].value, _ast.Constant)
                        and isinstance(node.body[0].value.value, str)):
                    node.body.pop(0)
        code = _ast.unparse(tree)
        assert 'getattr(r, \'side\'' in code or 'getattr(r, "side"' in code
        # The rule itself must not be restated here.
        assert "book_dir ==" not in code
        assert "bk == tp" not in code

    def test_both_lines_ride_along_with_the_verdict(self):
        eng = engine()
        push(eng, 60, "up", "down")
        got = cvd_now()(FakeRt(eng))
        r = eng.snapshot()
        assert got["book"] == r.book_dir
        assert got["tape"] == r.tape_dir

    def test_the_sigmas_come_from_the_engine(self):
        """THE EVIDENCE, NOT A PLACEHOLDER. A constant here draws
        0.0 forever, which reads as two flat lines agreeing --
        the opposite of what a zero sigma means."""
        eng = engine()
        push(eng, 60, "up", "up")
        got = cvd_now()(FakeRt(eng))
        r = eng.snapshot()
        assert got["book_z"] == pytest.approx(round(r.book_z, 2))
        assert got["tape_z"] == pytest.approx(round(r.tape_z, 2))
        assert got["book_z"] != 0.0 or got["tape_z"] != 0.0, \
            "this test no longer tests that"

    def test_the_gate_actually_calls_the_reader(self):
        """A CONSTANT IN THE GATE leaves every test above green,
        the panel drawing, and the row dead -- which is precisely
        the shape of "its currently not doing anything at all"."""
        src = (SRC / "web.py").read_text()
        i = src.index("    def _fused_gate(")
        fn = src[i:src.index("\n    def ", i + 10)]
        assert "_cvd = _cvd_now(rt_)" in fn

    def test_agreement_carries_how_long_it_has_stood(self):
        eng = engine()
        push(eng, 80, "up", "up")
        got = cvd_now()(FakeRt(eng))
        if got["dir"]:
            assert got["held_s"] > 0, \
                "an agreement with no duration behind it"


class TestABlankSaysWhichHalfDisagreed:
    """THE STATE HE HAS OBJECTED TO EVERY TIME. Here the blank is
    the common case, so it needs a sentence more than anywhere
    else on this panel."""

    def test_two_sides_pointing_opposite_ways_names_both(self):
        eng = engine()
        push(eng, 60, "up", "down")
        got = cvd_now()(FakeRt(eng))
        r = eng.snapshot()
        if r.side in ("", FLAT) and FLAT not in (r.book_dir, r.tape_dir):
            assert "the book is" in got["why"]
            assert "the tape is" in got["why"]
            assert got["dir"] == ""

    def test_a_flat_half_is_named_as_flat(self):
        """"flat" IS A READING, not a gap. Leaving it blank in the
        sentence makes a working engine look like a missing one."""
        eng = engine()
        push(eng, 60, "up", "none")
        got = cvd_now()(FakeRt(eng))
        r = eng.snapshot()
        if r.tape_dir == FLAT and r.book_dir != FLAT:
            assert "the tape is flat" in got["why"], got["why"]

    def test_a_cold_engine_says_neither_has_a_side(self):
        got = cvd_now()(FakeRt(engine()))
        assert got["dir"] == ""
        assert got["why"] == "neither line has a side yet"

    def test_no_engine_says_so_rather_than_going_quiet(self):
        got = cvd_now()(FakeRt(None))
        assert got["dir"] == ""
        assert got["why"] == "no CVD engine is running"

    def test_no_tape_at_all_is_the_same_shape(self):
        got = cvd_now()(FakeRt(tape=False))
        assert got["dir"] == ""
        assert "why" in got

    def test_a_raising_engine_is_caught_not_propagated(self):
        """A DISPLAY MUST NEVER STOP THE ENGINE -- the rule this
        file already follows where the CVD reader is created."""
        class Boom:
            def snapshot(self):
                raise RuntimeError("nope")
        got = cvd_now()(FakeRt(Boom()))
        assert got["dir"] == ""
        assert got["why"] == "RuntimeError"

    def test_every_path_returns_the_same_keys(self):
        fn = cvd_now()
        eng = engine()
        push(eng, 60, "up", "up")
        shapes = [fn(FakeRt(eng)), fn(FakeRt(None)),
                  fn(FakeRt(tape=False)), fn(FakeRt(engine()))]
        keys = set(shapes[0])
        for s in shapes[1:]:
            assert set(s) == keys, \
                "a key present on one path and missing on another"
        for k in ("dir", "book", "tape", "agree", "held_s", "flips",
                  "book_z", "tape_z", "why"):
            assert k in keys, k


class TestItIsOneRowNotTwo:
    """His ask, in his words: "what if we did both but as a single
    row and show when they both actually agree"."""

    def test_the_panel_draws_one_row(self):
        src = (SRC / "web.py").read_text()
        i = src.index("function paintFusedGate(")
        fn = src[i:src.index("\nfunction ", i + 10)]
        assert fn.count("leg('cvd'") == 1
        assert "leg('book cvd'" not in fn
        assert "leg('tape cvd'" not in fn

    def test_it_sits_with_the_other_read_rows(self):
        src = (SRC / "web.py").read_text()
        i = src.index("function paintFusedGate(")
        fn = src[i:src.index("\nfunction ", i + 10)]
        assert fn.index("leg('turning'") < fn.index("leg('intent'")
        assert fn.index("leg('intent'") < fn.index("leg('cvd'")

    def test_the_row_is_not_drawn_behind_a_condition(self):
        """A ROW THAT VANISHES WHEN QUIET reads as one that is not
        there -- and quiet is this row's usual state."""
        src = (SRC / "web.py").read_text()
        i = src.index("function paintFusedGate(")
        fn = src[i:src.index("\nfunction ", i + 10)]
        j = fn.index("leg('cvd'")
        line = fn[fn.rindex("\n", 0, j):j]
        assert "?" not in line

    def test_the_payload_carries_it_on_both_paths(self):
        src = (SRC / "web.py").read_text()
        i = src.index("    def _fused_gate(")
        fn = src[i:src.index("\n    def ", i + 10)]
        j = fn.index('return {**out, "pair": list(key), "label"')
        building = fn[j:fn.index('"summary": bld.summary()}', j)]
        assert '"cvd": _cvd,' in building
        k = fn.index("def _nothing(key, why):")
        nothing = fn[k:fn.index('"bar_ts": 0.0, "decides": True}', k)]
        assert '"cvd": _cvd,' in nothing

    def test_it_is_shown_only(self):
        """THE RULE STAYS FOUR-WAY. A row that looks like a voter
        and is not has cost him a day already."""
        src = (SRC / "web.py").read_text()
        i = src.index("    def _fused_gate(")
        fn = src[i:src.index("\n    def ", i + 10)]
        assert "cvd" not in fn[fn.index("out = _fr.state("):
                                fn.index("ofi_dir=_ofi_row")]
        assert "_cvd" not in fn[fn.index("turn_on=bool(src)"):
                                fn.index("tf_dir=_tf_dir")]


class TestItRenders:
    BASE = {"tick_dir": "up", "ofi_dir": "up", "where": "together",
            "agree": True, "side": "up",
            "turning": {"dir": "up", "ticks_off": 3.0, "travel": 6.0,
                        "band": 4.0, "decides": True}}

    def draw(self, page_js, cvd):
        from tests.test_stack_strip import run_js
        from tests.test_fused_gate import TestThePanelActuallyRenders
        return run_js(page_js, "fusedGate",
                      {**TestThePanelActuallyRenders.BAR, **self.BASE,
                       "cvd": cvd})

    def test_an_agreement_says_both_and_how_long(self, page_js):
        html = self.draw(page_js,
                         {"dir": "up", "book": "up", "tape": "up",
                          "agree": True, "held_s": 42.0, "flips": 3,
                          "book_z": 1.8, "tape_z": 1.2, "why": ""})
        assert "BOTH UP" in html
        # THE COLOUR FOLLOWS THE SIDE, like every other row here.
        # An uncoloured word makes an agreement to sell look the
        # same as an agreement to buy at a glance.
        assert '<b class="long">BOTH UP' in html
        assert "book and tape together for 42s" in html
        assert "3 flips" in html
        assert "shown only" in html

    def test_a_disagreement_names_each_line(self, page_js):
        html = self.draw(page_js,
                         {"dir": "", "book": "up", "tape": "down",
                          "agree": False, "held_s": 0.0, "flips": 1,
                          "book_z": 1.1, "tape_z": -0.9,
                          "why": "the book is up and the tape is down"})
        assert "no agreement" in html
        assert "the book is up and the tape is down" in html
        # SCOPED TO THE CVD LINE. "BOTH UP" is the headline's own
        # word for the two fused rows and says nothing about this
        # one -- an unscoped assertion here would have been
        # measuring the wrong part of the panel.
        i = html.index("CVD")
        line = html[i:html.index("</div>", i)]
        assert "BOTH" not in line

    def test_the_sigmas_are_on_screen(self, page_js):
        """THE EVIDENCE BEHIND THE WORD. Both lines are in standard
        deviations of their own recent behaviour, which is the only
        scale on which they can be compared at all."""
        html = self.draw(page_js,
                         {"dir": "down", "book": "down", "tape": "down",
                          "agree": True, "held_s": 9.0, "flips": 0,
                          "book_z": -2.4, "tape_z": -1.7, "why": ""})
        assert '<b class="short">BOTH DOWN' in html
        assert "book -2.4" in html
        assert "tape -1.7" in html
        assert "flips" not in html, "zero flips is noise on the line"

    def test_an_older_server_leaves_it_out_without_breaking(self, page_js):
        from tests.test_stack_strip import run_js
        from tests.test_fused_gate import TestThePanelActuallyRenders
        html = run_js(page_js, "fusedGate",
                      {**TestThePanelActuallyRenders.BAR, **self.BASE})
        assert "CVD &mdash;" not in html and "CVD —" not in html
        assert "BOTH UP" in html or "buy continuation" in html.lower() \
            or "outer (OFI)" in html


from tests.test_stack_strip import page_js  # noqa: E402,F401
