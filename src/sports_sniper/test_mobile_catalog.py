"""Whole-day browsing does not grant freshness, probabilities, or betting approval."""
from datetime import datetime, timedelta, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session

from sports_sniper import db, parlay
from sports_sniper.mobile import parlay_catalog as catalog
from sports_sniper.mobile.panels import Panels
from sports_sniper.test_mobile import setup, client
from sports_sniper.test_mobile_parlay import leg


def row(now, **changes):
    return dict(dict(id=1,scan_id=1,sport='nba',event_id='event',event_name='Denver @ Phoenix',
        book='draftkings',player='Fixture player',player_key='fixture player',market='player_points',
        line=20.5,line_key='20.5',side='over',price=-110,decimal=1+100/110,link=None,
        commence_time=now+timedelta(hours=2),observed_at=now,last_update=now,_event_seen=now),**changes)


def test_draftkings_and_unpaired_props_are_browsable_without_model_or_reference(setup,monkeypatch):
    records=[row(setup.now,market='player_points_rebounds_assists',line=35.5),
             row(setup.now,book='fanduel',market='player_anytime_td',sport='nfl',side='yes',line=None)]
    monkeypatch.setattr(catalog,'price_rows',lambda *args:records)
    settings=setup.settings.model_copy(update={'bet_books':['fanduel']})
    result=catalog.catalog(setup.engine,settings,setup.now)
    assert len(result['legs'])==2 and 'draftkings' in result['books']
    assert all(r['current'] and r['probability'] is None and r['model_probability'] is None for r in result['legs'])
    assert all(not r['calculation_supported'] for r in result['legs'])
    assert next(r for r in result['legs'] if r['side']=='yes')['selection_label']=='Yes'


def test_old_superseded_started_and_future_quotes_cannot_become_current(setup,monkeypatch):
    records=[row(setup.now,player_key='old',last_update=setup.now-timedelta(minutes=6)),
             row(setup.now,player_key='missing',_event_seen=setup.now+timedelta(seconds=1)),
             row(setup.now,player_key='started',commence_time=setup.now-timedelta(minutes=1)),
             row(setup.now,player_key='future',last_update=setup.now+timedelta(minutes=1))]
    monkeypatch.setattr(catalog,'price_rows',lambda *args:records)
    result=catalog.catalog(setup.engine,setup.settings,setup.now)
    assert len(result['legs'])==3 and result['current_count']==0
    assert {r['price_status'] for r in result['legs']}=={'Needs fresh price','Not in latest scan','Game started'}
    assert all(r['probability'] is None for r in result['legs'])


def test_reference_needs_same_event_line_and_fresh_both_sides(setup,monkeypatch):
    records=[row(setup.now),row(setup.now,book='pinnacle'),row(setup.now,book='pinnacle',side='under')]
    monkeypatch.setattr(catalog,'price_rows',lambda *args:records)
    def pick():return next(r for r in catalog.catalog(setup.engine,setup.settings,setup.now)['legs'] if r['book']=='draftkings')
    assert abs(pick()['probability']-.5)<1e-8 and pick()['reference_books']==['pinnacle']
    records[2]['last_update']=setup.now-timedelta(minutes=6)
    assert pick()['probability'] is None
    records[2]=row(setup.now,book='pinnacle',side='under',event_id='another game')
    assert pick()['probability'] is None
    records[2]=row(setup.now,book='pinnacle',side='under',line=21.5)
    assert pick()['probability'] is None


def test_integer_line_does_not_claim_unconditional_market_chance(setup,monkeypatch):
    records=[row(setup.now,line=20),row(setup.now,line=20,book='pinnacle'),row(setup.now,line=20,book='pinnacle',side='under')]
    monkeypatch.setattr(catalog,'price_rows',lambda *args:records)
    result=catalog.catalog(setup.engine,setup.settings,setup.now)['legs'][0]
    assert result['probability'] is None and 'pushes' in result['probability_note']
    assert not result['calculation_supported']  # A pushed leg changes the combined sportsbook payout.


def test_denver_day_is_not_utc_day_and_handles_dst():
    day,start,end=catalog.day_bounds(datetime(2026,12,4,2,tzinfo=timezone.utc))
    assert day.isoformat()=='2026-12-03' and start.hour==7 and end.day==4
    assert (catalog.day_bounds(datetime(2026,3,8,12,tzinfo=timezone.utc))[2]-catalog.day_bounds(datetime(2026,3,8,12,tzinfo=timezone.utc))[1]).total_seconds()==23*3600


def test_query_keeps_latest_exact_sides_alternates_and_only_today(setup):
    _,start,end=catalog.day_bounds(setup.now)
    with Session(setup.engine) as session:
        original=session.scalar(select(db.PriceRow))
        base={c.name:getattr(original,c.name) for c in db.PriceRow.__table__.columns if c.name!='id'}
        base.update(book='draftkings',market='player_points',player='Fixture',player_key='fixture',commence_time=start+timedelta(hours=12),
                    observed_at=setup.now-timedelta(minutes=10),last_update=setup.now-timedelta(minutes=10),line=20.5,line_key='20.5',side='over')
        session.add_all([db.PriceRow(**dict(base,event_id='catalog-today')),
            db.PriceRow(**dict(base,event_id='catalog-today',observed_at=setup.now,last_update=setup.now,price=-120)),
            db.PriceRow(**dict(base,event_id='catalog-today',side='under')),
            db.PriceRow(**dict(base,event_id='catalog-today',line=22.5,line_key='22.5')),
            db.PriceRow(**dict(base,event_id='catalog-tomorrow',commence_time=end)),
            db.PriceRow(**dict(base,event_id='catalog-yesterday',commence_time=start-timedelta(seconds=1))),
            db.PriceRow(**dict(base,event_id='catalog-future',observed_at=setup.now+timedelta(minutes=5))),
            db.PriceRow(**dict(base,event_id='catalog-game-market',market='totals'))])
        session.commit()
    result=[r for r in catalog.price_rows(setup.engine,setup.now) if r['event_id'].startswith('catalog-')]
    assert len(result)==3 and {r['event_id'] for r in result}=={'catalog-today'}
    assert next(r for r in result if r['line']==20.5 and r['side']=='over')['price']==-120


def test_missing_reference_allows_handoff_but_not_fabricated_calculation(setup,client,monkeypatch):
    picks=[leg(i,setup.now,probability=None,model_probability=None,calculation_supported=True) for i in (1,2)]
    monkeypatch.setattr(Panels,'parlay_snapshot',lambda *a:dict(status='ready',generated_at='fixture',legs=picks))
    monkeypatch.setattr(parlay,'load',lambda *a:{'nba':{}})
    body=dict(generation='fixture',legs=[1,2])
    assert client.post('/api/parlay/slip',json=body).status_code==200
    assert client.post('/api/parlay/evaluate',json=body).status_code==409
    for pick in picks: pick['model_probability']=.6
    calculated=client.post('/api/parlay/evaluate',json=body)
    assert calculated.status_code==200 and calculated.json()['joint'] is None
    assert calculated.json()['model_estimate']['joint'] is not None
    picks[0]['calculation_supported']=False
    assert client.post('/api/parlay/slip',json=body).status_code==200
    assert client.post('/api/parlay/evaluate',json=body).status_code==409
    picks[0]['current']=False
    assert client.post('/api/parlay/slip',json=body).status_code==409
