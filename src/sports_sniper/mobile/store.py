"""Additive app state. Core offers, paper results and frozen registrations stay separate."""
from datetime import datetime
import json
from sqlalchemy import DateTime, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class Device(Base):
    __tablename__ = 'sniper_mobile_devices'
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    subscription: Mapped[str | None] = mapped_column(Text, nullable=True)
    subscription_key: Mapped[str | None] = mapped_column(String(64), nullable=True, unique=True)
    preferences: Mapped[str] = mapped_column(Text, default='{}')
    enabled_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class Delivery(Base):
    __tablename__ = 'sniper_mobile_deliveries'
    __table_args__ = (UniqueConstraint('device_id', 'bet_id'),)
    id: Mapped[int] = mapped_column(primary_key=True)
    device_id: Mapped[str] = mapped_column(String(64), index=True)
    bet_id: Mapped[int] = mapped_column(Integer, index=True)
    state: Mapped[str] = mapped_column(String(24), default='pending')
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    first_attempt_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    last_attempt_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    accepted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    received_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    opened_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    receipt_token: Mapped[str] = mapped_column(String(64))
    error: Mapped[str | None] = mapped_column(String(80), nullable=True)


class TestPush(Base):
    """Test messages are observable without entering paper-bet delivery evidence."""
    __tablename__ = 'sniper_mobile_push_tests'
    id: Mapped[int] = mapped_column(primary_key=True)
    device_id: Mapped[str] = mapped_column(String(64), index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    state: Mapped[str] = mapped_column(String(24), default='sending')
    accepted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    received_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    opened_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    receipt_token: Mapped[str] = mapped_column(String(64))
    error: Mapped[str | None] = mapped_column(String(80), nullable=True)


class Check(Base):
    __tablename__ = 'sniper_mobile_checks'
    id: Mapped[int] = mapped_column(primary_key=True)
    request_id: Mapped[str] = mapped_column(String(64), unique=True)
    device_id: Mapped[str] = mapped_column(String(64))
    bet_id: Mapped[int] = mapped_column(Integer, index=True)
    checked_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    recorded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    outcome: Mapped[str] = mapped_column(String(20))
    displayed_line: Mapped[float | None] = mapped_column(nullable=True)
    displayed_price: Mapped[int | None] = mapped_column(nullable=True)
    ledger_check_id: Mapped[int] = mapped_column(Integer)


class OddsRefresh(Base):
    __tablename__ = 'sniper_mobile_odds_refreshes'
    id: Mapped[int] = mapped_column(primary_key=True)
    device_id: Mapped[str] = mapped_column(String(64))
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    status: Mapped[str] = mapped_column(String(24), default='running')
    details: Mapped[str] = mapped_column(Text, default='{}')


class OddsSnapshot(Base):
    """Manual display quotes stay outside the frozen pipeline's raw/decision tables."""
    __tablename__ = 'sniper_mobile_odds_snapshots'
    id: Mapped[int] = mapped_column(primary_key=True)
    refresh_id: Mapped[int] = mapped_column(Integer, index=True)
    sport: Mapped[str] = mapped_column(String(12))
    event_id: Mapped[str] = mapped_column(String(80), index=True)
    kind: Mapped[str] = mapped_column(String(12))
    observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    commence_time: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    payload: Mapped[str] = mapped_column(Text)


DEFAULT_PREFS = dict(sports=['nba', 'nfl', 'ncaaf', 'mlb'], books=['fanduel', 'draftkings', 'espnbet'],
                     quiet_start='22:00', quiet_end='08:00', timezone='America/Denver', quiet_enabled=True)


def prefs(device):
    return {**DEFAULT_PREFS, **json.loads(device.preferences or '{}')}


def init(engine):
    Base.metadata.create_all(engine)
