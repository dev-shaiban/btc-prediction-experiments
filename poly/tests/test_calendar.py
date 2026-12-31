"""Session, funding and event clocks.

Two behaviours matter here: a release that lands *inside* the window we are about
to trade must mark that window as an event window, and weekend equity sessions must
not fire.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from poly.calendar import CalendarEvent, load_events, status
from tests.conftest import utc

# 2026-10-05 is a Monday, so equity sessions are in play; 2026-10-10 is a Saturday.
MONDAY = (2026, 10, 5)
SATURDAY = (2026, 10, 10)


def _status(moment, **kwargs):
    params = dict(
        events=kwargs.pop("events", []),
        events_seeded=kwargs.pop("events_seeded", False),
        lead_min=kwargs.pop("lead_min", 10),
        linger_min=kwargs.pop("linger_min", 15),
        window_minutes=kwargs.pop("window_minutes", 5.0),
    )
    params.update(kwargs)
    return status(moment, **params)


def test_us_close_marks_a_boundary_after_the_fact():
    # 16:00 ET in October is 20:00 UTC (EDT).
    result = _status(utc(*MONDAY, 20, 5))
    assert result.session_boundary is True
    assert result.session == "US_CLOSE"
    assert result.minutes_since_session == pytest.approx(5.0, abs=0.1)


def test_us_close_marks_a_boundary_before_the_fact_within_the_lead():
    result = _status(utc(*MONDAY, 19, 55))
    assert result.session_boundary is True
    assert result.minutes_to_session == pytest.approx(5.0, abs=0.1)


def test_mid_session_is_not_a_boundary():
    result = _status(utc(*MONDAY, 18, 0))
    assert result.session_boundary is False


def test_weekend_has_no_equity_sessions():
    result = _status(utc(*SATURDAY, 20, 5))
    assert result.session_boundary is False


def test_funding_clock_fires_around_the_hour():
    # Funding settles at 00:00, 08:00 and 16:00 UTC on every day.
    result = _status(utc(*MONDAY, 7, 55))
    assert result.session_boundary is True
    assert result.session == "FUNDING"


def test_event_inside_the_upcoming_window_is_active():
    """A release 3 minutes after the window opens lands inside the window."""
    event = CalendarEvent(
        name="CPI",
        at_utc=utc(*MONDAY, 12, 33),
        linger_minutes=30,
    )
    result = _status(utc(*MONDAY, 12, 30), events=[event], events_seeded=True)
    assert result.active_event == "CPI"
    assert result.minutes_since_event == pytest.approx(-3.0, abs=0.1)


def test_event_lingers_after_the_release_then_clears():
    event = CalendarEvent(name="FOMC", at_utc=utc(*MONDAY, 18, 0), linger_minutes=45)

    lingering = _status(utc(*MONDAY, 18, 30), events=[event], events_seeded=True)
    assert lingering.active_event == "FOMC"
    assert lingering.minutes_since_event == pytest.approx(30.0, abs=0.1)

    cleared = _status(utc(*MONDAY, 19, 30), events=[event], events_seeded=True)
    assert cleared.active_event is None
    assert cleared.minutes_to_event is None


def test_upcoming_event_is_reported_by_its_distance():
    event = CalendarEvent(name="NFP", at_utc=utc(*MONDAY, 12, 30), linger_minutes=30)
    result = _status(utc(*MONDAY, 10, 0), events=[event], events_seeded=True)
    assert result.active_event is None
    assert result.minutes_to_event == pytest.approx(150.0, abs=0.1)


def test_active_event_appears_in_events_today():
    event = CalendarEvent(name="CPI", at_utc=utc(*MONDAY, 12, 30), linger_minutes=30)
    result = _status(utc(*MONDAY, 12, 35), events=[event], events_seeded=True)
    assert result.events_today[0]["name"] == "CPI"


def test_events_file_parses_both_time_zones(tmp_path: Path):
    path = tmp_path / "events.yaml"
    path.write_text(
        """
events:
  - name: CPI
    date: 2026-10-13
    time_et: "08:30"
    linger_minutes: 30
  - name: CUSTOM
    date: 2026-10-13
    time_utc: "12:00"
""",
        encoding="utf-8",
    )
    events, seeded = load_events(path)
    assert seeded is True
    by_name = {event.name: event for event in events}
    # 08:30 ET in October is 12:30 UTC.
    assert by_name["CPI"].at_utc == utc(2026, 10, 13, 12, 30)
    assert by_name["CPI"].linger_minutes == 30
    assert by_name["CUSTOM"].at_utc == utc(2026, 10, 13, 12, 0)
    # Defaults to 30 minutes when the field is omitted.
    assert by_name["CUSTOM"].linger_minutes == 30


def test_empty_events_file_reports_itself_as_unseeded(tmp_path: Path):
    path = tmp_path / "events.yaml"
    path.write_text("events: []\n", encoding="utf-8")
    events, seeded = load_events(path)
    assert events == []
    assert seeded is False


def test_missing_events_file_is_not_an_error(tmp_path: Path):
    events, seeded = load_events(tmp_path / "absent.yaml")
    assert (events, seeded) == ([], False)


def test_malformed_event_raises_with_the_file_name(tmp_path: Path):
    path = tmp_path / "events.yaml"
    path.write_text("events:\n  - name: CPI\n    date: 2026-10-13\n", encoding="utf-8")
    with pytest.raises(ValueError, match="time_et"):
        load_events(path)
