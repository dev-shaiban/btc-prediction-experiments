"""Session and event clocks.

Crypto trades 24/7, so there is no single "daily close".  The clocks that actually
concentrate flow, and therefore widen spread and volatility, are:

  - the US equity open and close (09:30 / 16:00 ET).  16:00 ET is also CME futures
    settlement, which is the closest thing BTC has to a daily close.
  - the perp funding times (00:00 / 08:00 / 16:00 UTC), taken from the exchange
    when available so a venue schedule change cannot silently desync us.
  - scheduled macro releases (CPI 08:30 ET, FOMC 14:00 ET, NFP 08:30 ET), seeded by
    hand in events.yaml because no reliable free automated calendar exists.

These clocks say *when* risk widens, never which way price goes, so they feed the
guard side of the decision rather than the direction call.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, time, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import yaml

ET = ZoneInfo("America/New_York")
UTC = timezone.utc

# The two equity session points, in ET wall-clock terms.
_EQUITY_SESSIONS = (("US_OPEN", 9, 30), ("US_CLOSE", 16, 0))
# Funding settles on this UTC schedule on every major perp venue.
_FUNDING_HOURS_UTC = (0, 8, 16)


@dataclass(frozen=True)
class SessionPoint:
    name: str
    at_utc: datetime


@dataclass(frozen=True)
class CalendarEvent:
    name: str
    at_utc: datetime
    linger_minutes: int


@dataclass(frozen=True)
class CalendarStatus:
    session: str | None
    minutes_to_session: float | None
    minutes_since_session: float | None
    session_boundary: bool
    active_event: str | None
    minutes_since_event: float | None
    minutes_to_event: float | None
    events_today: tuple[dict[str, object], ...]
    events_seeded: bool
    detail: dict[str, object] = field(default_factory=dict)


def _equity_points_near(now_utc: datetime) -> list[SessionPoint]:
    points: list[SessionPoint] = []
    et_now = now_utc.astimezone(ET)
    for offset in (-1, 0, 1):
        day = (et_now + timedelta(days=offset)).date()
        if day.weekday() >= 5:  # equity sessions do not run on weekends
            continue
        for name, hour, minute in _EQUITY_SESSIONS:
            at = datetime.combine(day, time(hour, minute), tzinfo=ET).astimezone(UTC)
            points.append(SessionPoint(name=name, at_utc=at))
    return sorted(points, key=lambda p: p.at_utc)


def _funding_points_near(
    now_utc: datetime, exchange_next_ms: int | None = None
) -> list[SessionPoint]:
    points: list[SessionPoint] = []
    day = now_utc.date()
    for offset in (-1, 0, 1):
        target = day + timedelta(days=offset)
        for hour in _FUNDING_HOURS_UTC:
            points.append(
                SessionPoint(
                    name="FUNDING",
                    at_utc=datetime.combine(target, time(hour, 0), tzinfo=UTC),
                )
            )
    if exchange_next_ms:
        reported = datetime.fromtimestamp(exchange_next_ms / 1000, tz=UTC)
        if all(abs((reported - p.at_utc).total_seconds()) > 30 for p in points):
            points.append(SessionPoint(name="FUNDING", at_utc=reported))
    return sorted(points, key=lambda p: p.at_utc)


def _nearest(
    points: list[SessionPoint], now_utc: datetime
) -> tuple[SessionPoint | None, SessionPoint | None]:
    previous = None
    upcoming = None
    for point in points:
        if point.at_utc <= now_utc:
            previous = point
        elif upcoming is None:
            upcoming = point
    return previous, upcoming


def load_events(path: Path) -> tuple[list[CalendarEvent], bool]:
    """Read events.yaml.  Returns (events, seeded).

    A missing or empty file is not an error: it means the EVENT regime is inert
    until real dates are added, and the state reports that as a gap so an inert
    guard is visible instead of being mistaken for "no events happened".
    """
    if not path.exists():
        return [], False
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise ValueError(f"{path} is not valid YAML: {exc}") from exc

    entries = raw.get("events") or []
    events: list[CalendarEvent] = []
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError(f"{path}: each event must be a mapping, got {entry!r}")
        name = str(entry.get("name", "event"))
        date_text = entry.get("date")
        if not date_text:
            raise ValueError(f"{path}: event {name!r} is missing 'date'")
        day = datetime.fromisoformat(str(date_text)).date()
        linger = int(entry.get("linger_minutes", 30))

        if entry.get("time_et"):
            hour, minute = _parse_hhmm(entry["time_et"], path, name)
            at = datetime.combine(day, time(hour, minute), tzinfo=ET).astimezone(UTC)
        elif entry.get("time_utc"):
            hour, minute = _parse_hhmm(entry["time_utc"], path, name)
            at = datetime.combine(day, time(hour, minute), tzinfo=UTC)
        else:
            raise ValueError(f"{path}: event {name!r} needs 'time_et' or 'time_utc'")

        events.append(CalendarEvent(name=name, at_utc=at, linger_minutes=linger))
    return events, bool(events)


def _parse_hhmm(value: object, path: Path, name: str) -> tuple[int, int]:
    try:
        hour_text, minute_text = str(value).split(":")
        hour, minute = int(hour_text), int(minute_text)
    except (ValueError, AttributeError) as exc:
        raise ValueError(f"{path}: event {name!r} has a bad time {value!r}") from exc
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise ValueError(f"{path}: event {name!r} has an out-of-range time {value!r}")
    return hour, minute


def status(
    now_utc: datetime,
    *,
    events: list[CalendarEvent],
    events_seeded: bool,
    next_funding_ms: int | None = None,
    lead_min: int = 10,
    linger_min: int = 15,
    window_minutes: float = 5.0,
) -> CalendarStatus:
    """Classify the clocks at `now_utc`.

    `window_minutes` matters for events: a release that lands *inside* the window
    we are about to trade makes that whole window an event window, so the check
    reaches one window ahead of the release rather than starting at it.
    """
    points = _equity_points_near(now_utc) + _funding_points_near(now_utc, next_funding_ms)
    points.sort(key=lambda p: p.at_utc)
    previous, upcoming = _nearest(points, now_utc)

    minutes_since = (
        (now_utc - previous.at_utc).total_seconds() / 60 if previous else None
    )
    minutes_to = (
        (upcoming.at_utc - now_utc).total_seconds() / 60 if upcoming else None
    )

    session_boundary = False
    session_name = None
    if previous and minutes_since is not None and minutes_since <= linger_min:
        session_boundary = True
        session_name = previous.name
    if upcoming and minutes_to is not None and minutes_to <= lead_min:
        session_boundary = True
        session_name = session_name or upcoming.name

    active_event = None
    since_event = None
    to_event = None
    for event in sorted(events, key=lambda e: e.at_utc):
        delta_min = (now_utc - event.at_utc).total_seconds() / 60
        if -window_minutes <= delta_min <= event.linger_minutes:
            # Ascending order, so the latest matching event wins.
            active_event = event.name
            since_event = delta_min
        elif delta_min < -window_minutes:
            gap = -delta_min
            to_event = gap if to_event is None else min(to_event, gap)

    today_et = now_utc.astimezone(ET).date()
    events_today = tuple(
        {
            "name": event.name,
            "utc": event.at_utc.strftime("%Y-%m-%d %H:%M"),
            "minutes_from_now": round(
                (event.at_utc - now_utc).total_seconds() / 60, 1
            ),
        }
        for event in sorted(events, key=lambda e: e.at_utc)
        if event.at_utc.astimezone(ET).date() == today_et
    )

    return CalendarStatus(
        session=session_name,
        minutes_to_session=round(minutes_to, 1) if minutes_to is not None else None,
        minutes_since_session=(
            round(minutes_since, 1) if minutes_since is not None else None
        ),
        session_boundary=session_boundary,
        active_event=active_event,
        minutes_since_event=round(since_event, 1) if since_event is not None else None,
        minutes_to_event=round(to_event, 1) if to_event is not None else None,
        events_today=events_today,
        events_seeded=events_seeded,
        detail={
            "lead_min": lead_min,
            "linger_min": linger_min,
            "next_funding_utc": (
                datetime.fromtimestamp(next_funding_ms / 1000, tz=UTC).strftime(
                    "%Y-%m-%d %H:%M"
                )
                if next_funding_ms
                else None
            ),
        },
    )
