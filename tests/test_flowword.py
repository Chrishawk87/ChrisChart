"""The headline word comes off the flow, and a wick cannot move it."""

from __future__ import annotations

import ast
import pathlib

import pytest

from liqmap import flowword
from liqmap.flowword import (FLAT_BAND, SIDED_MIN, book_side, read,
                             tape_side, unsided)

SRC = pathlib.Path(flowword.__file__)


# --------------------------------------------------------------
# THE STANDING RULE: THIS SUGGESTS, IT DOES NOT EXECUTE.
# --------------------------------------------------------------

def test_module_places_no_orders():
    tree = ast.parse(SRC.read_text())
    named = {n.name for n in ast.walk(tree)
             if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    assert not named & {"submit", "execute", "place", "order"}


def test_module_never_looks_at_a_price():
    """No open, high, low or close is read anywhere in it.

    THIS IS THE WHOLE POINT OF THE MODULE and it is cheap to
    assert directly: a reading that cannot see a price cannot be
    moved by a wick. If a future edit reaches for `row["c"]` to
    break a tie, this fails before anyone has to notice it on a
    chart.
    """
    tree = ast.parse(SRC.read_text())
    reads = {n.value for n in ast.walk(tree)
             if isinstance(n, ast.Constant) and isinstance(n.value, str)}
    assert not reads & {"o", "h", "l", "c", "open", "high", "low", "close"}


# --------------------------------------------------------------
# THE TAPE
# --------------------------------------------------------------

def test_tape_calls_the_dominant_side():
    assert tape_side(buy=800, sell=200) == "up"
    assert tape_side(buy=200, sell=800) == "down"


def test_tape_is_balanced_inside_the_band():
    # share 0.10, under FLAT_BAND
    assert tape_side(buy=550, sell=450) == ""


def test_tape_calls_a_side_exactly_on_the_band():
    # share is exactly FLAT_BAND -- the comparison is inclusive,
    # and a test that only ever probes well past the edge cannot
    # tell `>=` from `>`.
    b = (1.0 + FLAT_BAND) * 500
    s = (1.0 - FLAT_BAND) * 500
    assert abs((b - s) / (b + s) - FLAT_BAND) < 1e-9
    assert tape_side(buy=b, sell=s) == "up"
    assert tape_side(buy=s, sell=b) == "down"


def test_tape_says_nothing_with_no_sided_volume():
    assert tape_side(buy=0, sell=0) == ""
    assert tape_side(buy=0, sell=0, unknown=10_000) == ""


def test_one_sided_print_against_a_wall_of_unknown_is_not_a_reading():
    """Share 1.000 on a single contract is the trap SIDED_MIN is for."""
    assert tape_side(buy=1, sell=0, unknown=10_000) == ""


def test_sided_volume_exactly_on_its_floor_is_allowed():
    sided, total = 250.0, 1000.0
    assert abs(sided / total - SIDED_MIN) < 1e-9
    assert tape_side(buy=sided, sell=0.0,
                     unknown=total - sided) == "up"


def test_unknown_volume_never_votes():
    """It is in the gate's denominator and out of the share."""
    assert tape_side(buy=600, sell=400) == "up"
    # the same sided split, with unknown alongside it, reads the
    # same -- unknown cannot dilute a share it is not in.
    assert tape_side(buy=600, sell=400, unknown=900) == "up"


def test_negative_volume_is_refused():
    assert tape_side(buy=-800, sell=200) == ""


# --------------------------------------------------------------
# WHICH `unknown` IS THE VOLUME
# --------------------------------------------------------------

def test_a_count_bar_reports_unsided_volume_not_a_print_count():
    """`unknown` is a COUNT on a fused or tick bar.

    The size is in `unknown_size`, and they are not the same
    number or even the same unit. Reading the count as a volume
    makes the gate hundreds of times too lenient on a busy bar.
    """
    assert unsided({"unknown": 3, "unknown_size": 9000.0}) == 9000.0


def test_a_clock_window_has_no_count_and_unknown_is_the_size():
    assert unsided({"unknown": 9000.0}) == 9000.0


def test_a_zero_size_still_wins_over_a_count():
    """`unknown_size` of 0.0 is an answer, not a missing value.

    `or` instead of a membership test would fall through to the
    count here and invent volume that is not there.
    """
    assert unsided({"unknown": 7, "unknown_size": 0.0}) == 0.0


def test_no_unsided_volume_at_all():
    assert unsided({}) == 0.0


def test_the_gate_uses_the_size_and_not_the_count():
    """End to end through `read`: the bar the gate exists for.

    One sided contract against nine thousand unsided ones, which
    arrived as three prints. By the count the tape looks almost
    entirely sided and votes; by the volume it has said nothing.
    """
    row = {"net_ofi": 900, "ofi_target": 2000, "delta": 1.0,
           "buy": 1.0, "sell": 0.0, "unknown": 3, "unknown_size": 9000.0}
    assert read(row)["tape"] == ""
    # By the COUNT it would have read "up" -- one sided print
    # against three unsided ones is a share of 0.25.
    assert tape_side(buy=1.0, sell=0.0, unknown=3) == "up"


# --------------------------------------------------------------
# THE BOOK
# --------------------------------------------------------------

def test_book_reads_a_fused_accumulator_against_its_target():
    assert book_side({"net_ofi": 900, "ofi_target": 2000}) == "up"
    assert book_side({"net_ofi": -900, "ofi_target": 2000}) == "down"


def test_book_holds_inside_the_band():
    """Hysteresis is the engine's, and it is carried, not re-made."""
    row = {"net_ofi": 10, "ofi_target": 2000}
    assert book_side(row, prev="up") == "up"
    assert book_side(row, prev="down") == "down"
    assert book_side(row) == ""


def test_a_window_has_no_target_and_reads_the_bare_sign():
    """A 15-minute accumulation has no budget to be a share of."""
    assert book_side({"ofi": 3.0}) == "up"
    assert book_side({"ofi": -3.0}) == "down"
    assert book_side({"ofi": 0.0}) == ""


def test_a_tick_bar_falls_back_to_the_print_path():
    assert book_side({"path_dir": "up"}) == "up"
    assert book_side({"path_dir": "down"}) == "down"
    assert book_side({"path_dir": "flat"}) == ""
    assert book_side({}) == ""


# --------------------------------------------------------------
# THE WORD
# --------------------------------------------------------------

def _row(**kw):
    base = {"net_ofi": 900, "ofi_target": 2000,
            "buy": 800.0, "sell": 200.0, "unknown": 0.0,
            "delta": 600.0}
    base.update(kw)
    return base


def test_both_up_is_up():
    out = read(_row())
    assert out["word"] == "UP"
    assert out["way"] == "up"
    assert out["why"] == ""


def test_both_down_is_down():
    out = read(_row(net_ofi=-900, buy=200.0, sell=800.0, delta=-600.0))
    assert out["word"] == "DOWN"
    assert out["way"] == "down"


def test_the_book_wins_when_the_tape_disagrees():
    """The tape is reported, not obeyed.

    The candle is painted by the OFI sign. A word that went
    NOWHERE here would be contradicting the bar it sits beside.
    """
    out = read(_row(net_ofi=-900))
    assert out["word"] == "DOWN"
    assert out["way"] == "down"
    assert out["book"] == "down"
    assert out["tape"] == "up"
    assert out["why"] == ""


def test_a_balanced_tape_does_not_stop_the_word():
    """The bug Chris hit: grey on a bar the book had called.

    A 10,000x4,000 bar averages over minutes of two-way trade and
    its whole-bar imbalance rarely clears the tape's band -- so
    requiring the tape here greyed out the longest bar, which is
    the one he trades.
    """
    out = read(_row(buy=500.0, sell=500.0))
    assert out["word"] == "UP"
    assert out["tape"] == ""


def test_an_uncommitted_book_is_nowhere_and_says_so():
    out = read(_row(net_ofi=0))
    assert out["word"] == "NOWHERE"
    assert out["why"] == "the book has not committed"
    # AND IT CARRIES NO SIDE. `way` is what colours the headline,
    # so a NOWHERE with a side on it paints green or red -- a
    # direction on the one word that exists to withhold one.
    assert out["way"] == ""


def test_nowhere_is_the_book_and_only_the_book():
    """Whatever the tape is doing, it is the same single reason."""
    for row in (_row(net_ofi=0), _row(net_ofi=0, buy=500.0, sell=500.0),
                _row(net_ofi=0, buy=900.0, sell=100.0),
                _row(net_ofi=0, buy=100.0, sell=900.0)):
        out = read(row)
        assert out["word"] == "NOWHERE"
        assert out["why"] == "the book has not committed"


def test_a_committed_book_is_never_nowhere():
    """No tape at all, inside the band or outside it."""
    for tape in ({"buy": 0.0, "sell": 0.0},
                 {"buy": 500.0, "sell": 500.0},
                 {"buy": 1.0, "sell": 0.0, "unknown_size": 9_000.0}):
        assert read(_row(**tape))["word"] == "UP"


def test_a_word_never_carries_a_reason():
    assert read(_row())["why"] == ""


def test_no_bar_is_no_word():
    out = read(None)
    assert out["word"] == ""
    assert out["why"] == "no bar to read"


def test_the_flow_numbers_come_back_for_the_panel():
    out = read(_row())
    assert out["ofi"] == 900.0
    assert out["delta"] == 600.0
    assert out["book"] == "up" and out["tape"] == "up"


# --------------------------------------------------------------
# THE POINT OF ALL OF IT
# --------------------------------------------------------------

def test_flow_overrules_the_candles_shape():
    """Close below open, flow bought it: the word is UP.

    This is the bar Chris was describing. The old reader had only
    the close to go on, the close landed below the open because
    the bar ended mid-swing, and it printed DOWN on a bar the
    book and the tape both bought.
    """
    row = _row(o=5000.0, h=5000.25, l=4990.0, c=4991.0)
    assert row["c"] < row["o"]
    assert read(row)["word"] == "UP"


def test_flow_overrules_the_candles_shape_the_other_way():
    row = _row(net_ofi=-900, buy=200.0, sell=800.0, delta=-600.0,
               o=4990.0, h=5001.0, l=4989.75, c=5000.0)
    assert row["c"] > row["o"]
    assert read(row)["word"] == "DOWN"


@pytest.mark.parametrize("prices", [
    {},
    {"o": 1.0, "h": 2.0, "l": 0.5, "c": 1.9},
    {"o": 9e9, "h": 9e9, "l": -9e9, "c": -9e9},
    {"o": 0.0, "h": 0.0, "l": 0.0, "c": 0.0},
])
def test_the_wick_cannot_move_the_word(prices):
    """Same flow, any shape at all, same answer.

    A wick is a high or a low. If either could change this, one
    of these four would come back different.
    """
    assert read(_row(**prices)) == read(_row())
