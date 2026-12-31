"""Polymarket window arithmetic and book parsing.

The window epoch rule is pinned to a live-verified listing so a regression in the
slug construction fails loudly rather than silently querying a market that does not
exist.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from poly import polymarket
from poly.polymarket import (
    _best_ask,
    _best_bid,
    _side_from_book,
    market_slug,
    window_bounds,
    window_start_epoch,
)

# Verified live: this slug was listed as "Bitcoin Up or Down - October 6,
# 3:30PM-3:35PM ET" ending 2026-10-06T19:35:00Z.
VERIFIED_EPOCH = 1791315000


def test_verified_epoch_maps_to_the_expected_window():
    start, end = window_bounds(VERIFIED_EPOCH)
    assert start == datetime(2026, 10, 6, 19, 30, tzinfo=timezone.utc)
    assert end == datetime(2026, 10, 6, 19, 35, tzinfo=timezone.utc)
    assert market_slug(VERIFIED_EPOCH) == "btc-updown-5m-1791315000"


def test_epoch_floors_to_the_five_minute_boundary():
    for offset in range(300):
        moment = datetime.fromtimestamp(VERIFIED_EPOCH + offset, tz=timezone.utc)
        assert window_start_epoch(moment) == VERIFIED_EPOCH


def test_window_start_alignment_is_stable_across_a_boundary():
    just_before = datetime.fromtimestamp(VERIFIED_EPOCH - 1, tz=timezone.utc)
    assert window_start_epoch(just_before) == VERIFIED_EPOCH - 300
    at_boundary = datetime.fromtimestamp(VERIFIED_EPOCH, tz=timezone.utc)
    assert window_start_epoch(at_boundary) == VERIFIED_EPOCH


def test_best_ask_takes_the_lowest_offer_and_near_touch_depth():
    # CLOB books arrive sorted worst-to-best on the ask side.
    levels = [
        {"price": "0.62", "size": "100"},
        {"price": "0.58", "size": "50"},
        {"price": "0.57", "size": "200"},
    ]
    ask, depth = _best_ask(levels)
    assert ask == 0.57
    # 0.57*200 plus 0.58*50 fall inside the depth band; the 0.62 level does not.
    assert depth == pytest.approx(0.57 * 200 + 0.58 * 50)


def test_best_bid_takes_the_highest_offer():
    assert _best_bid([{"price": "0.40", "size": "5"}, {"price": "0.55", "size": "5"}]) == 0.55


def test_zero_size_levels_are_ignored():
    levels = [{"price": "0.50", "size": "0"}, {"price": "0.53", "size": "10"}]
    ask, depth = _best_ask(levels)
    assert ask == 0.53
    assert depth == pytest.approx(0.53 * 10)


def test_side_from_book_computes_mid_only_when_both_sides_exist():
    both = _side_from_book(
        {"asks": [{"price": "0.58", "size": "10"}], "bids": [{"price": "0.52", "size": "10"}]}
    )
    assert (both.bid, both.ask) == (0.52, 0.58)
    assert both.mid == pytest.approx(0.55)
    assert both.spread == pytest.approx(0.06)

    asks_only = _side_from_book({"asks": [{"price": "0.58", "size": "10"}], "bids": []})
    assert asks_only.ask == 0.58
    assert asks_only.mid is None

    assert _side_from_book(None).ask is None


def test_price_at_refuses_an_observation_from_after_the_requested_time(monkeypatch):
    """A resolved market's history ends in its settlement value, which is the answer."""
    points = [{"timestamp": 1000, "price": 0.55, "resolution_seconds": 0}]
    monkeypatch.setattr(polymarket, "get_json", lambda *_, **__: {"data": points})
    assert polymarket.price_at("token", when_ts=1000) == 0.55
    assert polymarket.price_at("token", when_ts=999) is None
