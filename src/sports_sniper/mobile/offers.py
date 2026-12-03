"""Bounded views of existing automatic paper picks. No new selection or scoring."""
from datetime import datetime, timedelta, timezone
from urllib.parse import urlparse
from sqlalchemy import select
from sqlalchemy.orm import Session

from sports_sniper import db
from sports_sniper.markets import book_label, market_label
from sports_sniper.opportunities import describe


def stamp(value):
    return db.as_utc(value).isoformat() if value else None


def expiration(bet, opportunity, settings):
    deadline = min(db.as_utc(bet.commence_time), db.as_utc(bet.price_observed_at)+timedelta(minutes=settings.alert_max_age_minutes))
    if opportunity is not None:
        deadline = min(deadline, db.as_utc(opportunity.last_update)+timedelta(seconds=settings.max_quote_age_seconds))
    return deadline


def query(now):
    return select(db.PaperBet, db.OpportunityRow, db.EventSeen.last_observed_at).outerjoin(
        db.OpportunityRow, db.OpportunityRow.id == db.PaperBet.opportunity_id).outerjoin(
        db.EventSeen, db.EventSeen.event_id == db.PaperBet.event_id).where(
        db.PaperBet.strategy == db.STRATEGY_AUTO, db.PaperBet.data_source != 'sample',
        db.PaperBet.replayed.is_(False), db.PaperBet.created_at >= now-timedelta(hours=36))


def serialize(b, o, seen, settings, now):
    expiry = expiration(b, o, settings)
    superseded = seen is not None and db.as_utc(seen) > db.as_utc(b.price_observed_at)
    current = (o is not None and not superseded and b.status == 'open' and now < expiry
               and db.as_utc(b.price_observed_at) <= now and db.as_utc(o.last_update) <= now)
    link = (b.link or (o.link if o else None) or '').replace('{state}', settings.link_state.lower())
    if urlparse(link).scheme != 'https' or not urlparse(link).hostname:
        link = None
    return dict(id=b.id, opportunity_id=b.opportunity_id, sport=b.sport, book=b.book, book_name=book_label(b.book),
                player=b.player, market=b.market, market_name=market_label(b.market), side=b.side, line=b.line,
                title=f'{b.player} {describe(b.side, b.line)} {market_label(b.market)}', game=b.event_name,
                price=b.price, ev=b.ev, conservative_ev=b.conservative_ev, probability=b.probability,
                model_probability=b.model_probability, model_version=b.model_version, evidence=b.evidence,
                model_prediction=None, model_prediction_note='A stat prediction was not stored with this locked decision. See current forecasts separately.',
                explanation=o.explanation if o else '', link=link, observed_at=stamp(b.price_observed_at),
                quote_updated_at=stamp(o.last_update) if o else None, created_at=stamp(b.created_at),
                starts_at=stamp(b.commence_time), expires_at=stamp(expiry), current=current,
                status='Current paper offer' if current else 'Newer observation saved' if superseded else 'Expired / historical',
                result=b.status, profit=b.profit, research_only=True,
                parlay_identity=(dict(book=b.book, sport=b.sport, event_id=b.event_id, player_key=b.player_key,
                    market=b.market, line=b.line, side=b.side, price=b.price)
                    if b.sport in ('nba','nfl') and b.market.startswith('player_') else None))


def list_offers(engine, settings, now=None):
    now = now or datetime.now(timezone.utc)
    with Session(engine) as session:
        rows = session.execute(query(now).order_by(db.PaperBet.created_at.desc()).limit(250)).all()
        return [serialize(*r, settings, now) for r in rows]


def get_offer(session, settings, bet_id, now):
    # Notification deep links remain reviewable after the 36-hour list window.
    row = session.execute(select(db.PaperBet, db.OpportunityRow, db.EventSeen.last_observed_at).outerjoin(
        db.OpportunityRow, db.OpportunityRow.id == db.PaperBet.opportunity_id).outerjoin(
        db.EventSeen, db.EventSeen.event_id == db.PaperBet.event_id).where(
        db.PaperBet.id == bet_id, db.PaperBet.data_source != 'sample', db.PaperBet.strategy == db.STRATEGY_AUTO)).first()
    return serialize(*row, settings, now) if row else None
