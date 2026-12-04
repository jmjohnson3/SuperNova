"""Display-only manual observations; frozen experiments never read this store."""
from dataclasses import asdict
import json
from sqlalchemy import select, func
from sqlalchemy.orm import Session
from sports_sniper import db
from sports_sniper.normalize import normalize_event, parse_time
from . import store


def snapshots(engine, now, kind, latest_only=True):
    # Keep the slice bounded before parsing raw event JSON.
    from .parlay_catalog import day_bounds
    _,start,end=day_bounds(now)
    s=store.OddsSnapshot
    ranked=select(s.id,func.row_number().over(partition_by=(s.sport,s.event_id),
        order_by=(s.observed_at.desc(),s.id.desc())).label('position')).where(s.kind==kind,
        s.commence_time>=start,s.commence_time<end,s.observed_at<=now).subquery()
    with Session(engine) as session:
        ids=select(ranked.c.id)
        if latest_only:ids=ids.where(ranked.c.position==1)
        return session.scalars(select(s).where(s.id.in_(ids)).order_by(s.observed_at.desc(),s.id.desc())).all()


def latest(engine, now):
    seen,rows,identities={},[],set()
    for snap in snapshots(engine,now,'props',latest_only=False):
        key=(snap.sport,snap.event_id)
        observed=db.as_utc(snap.observed_at);seen.setdefault(key,observed)
        event=json.loads(snap.payload)
        # An invalid market timestamp must not fall back to an unrelated book update.
        for book in event.get('bookmakers') or []:
            book['markets']=[m for m in book.get('markets') or []
                if m.get('last_update') is None or parse_time(m['last_update']) is not None]
        quotes,_=normalize_event(event,snap.sport,observed)
        for q in quotes:
            identity=(q.sport,q.event_id,q.book,q.player_key,q.market,q.line,q.side)
            if identity in identities:continue
            identities.add(identity)
            rows.append(dict(asdict(q),id=-snap.id,scan_id=None,line_key='' if q.line is None else str(q.line),
                             _event_seen=seen[key],_manual=True))
    return rows,seen


def merge(engine,now,rows):
    manual,seen=latest(engine,now)
    if seen:
        with Session(engine) as session:
            for r in session.scalars(select(db.EventSeen).where(db.EventSeen.event_id.in_([event for _,event in seen]))):
                key=(r.sport,r.event_id);at=db.as_utc(r.last_observed_at)
                seen[key]=max(seen.get(key,at),at)
    for row in rows:
        key=(row['sport'],row['event_id']);at=row.get('_event_seen')
        if at:seen[key]=max(seen.get(key,db.as_utc(at)),db.as_utc(at))
    latest_rows={}
    for row in [*rows,*manual]:
        row=dict(row)
        key=tuple(row[k] for k in ('sport','event_id','book','player_key','market','line','side'))
        at=db.as_utc(row['observed_at'])
        if key not in latest_rows or at>=db.as_utc(latest_rows[key]['observed_at']):latest_rows[key]=row
    for row in latest_rows.values():
        observed=seen.get((row['sport'],row['event_id']))
        if observed:row['_event_seen']=max(observed,db.as_utc(row['_event_seen'])) if row.get('_event_seen') else observed
    return list(latest_rows.values())
