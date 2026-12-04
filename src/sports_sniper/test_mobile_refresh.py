"""Real refresh workflow against fake HTTP responses; never spends API credits."""
import asyncio
from datetime import datetime, timedelta, timezone
import json
import threading
from copy import deepcopy

import httpx
from pydantic import SecretStr
from sqlalchemy import select,func
from sqlalchemy.orm import Session

from sports_sniper import db
from sports_sniper.mobile import odds_refresh as refresh, store, game_prices
from sports_sniper.mobile.parlay_catalog import catalog
from sports_sniper.mobile.panels import Panels
from sports_sniper.test_mobile_parlay import leg
from sports_sniper.test_mobile import setup, client


def environment(setup,monkeypatch,*,balance='10000',max_credits=60,fail_props=False,empty_lines=False):
    now=datetime(2026,12,3,18,tzinfo=timezone.utc)
    monkeypatch.setattr(refresh,'utcnow',lambda:now)
    settings=setup.settings.model_copy(update={'odds_api_key':SecretStr('fixture-key'),'max_credits_per_scan':max_credits})
    base=dict(id='refresh-event',sport_key='basketball_nba',commence_time=(now+timedelta(hours=1)).isoformat(),home_team='Phoenix',away_team='Denver')
    def event(kind,old=False):
        market=dict(key='player_points' if kind=='props' else 'totals',last_update=(now-timedelta(minutes=6) if old else now).isoformat(),
            outcomes=[dict(name=s,point=20.5 if kind=='props' else 220.5,price=-110,**({'description':'Fixture Player'} if kind=='props' else {})) for s in ('Over','Under')])
        return dict(base,bookmakers=[dict(key='draftkings',last_update=now.isoformat(),markets=[market])])
    requests=[]
    def handler(request):
        requests.append(request)
        headers={'x-requests-last':'0'} if balance is None else {'x-requests-remaining':balance,'x-requests-last':'0'}
        path=request.url.path
        if path.endswith('/sports'):return httpx.Response(200,json=[dict(key='basketball_nba',active=True)],headers=headers)
        if path.endswith('/events'):return httpx.Response(200,json=[base,dict(base,id='tomorrow',commence_time=(now+timedelta(days=1)).isoformat())],headers=headers)
        if path.endswith('/events/refresh-event/odds'):
            return httpx.Response(503 if fail_props else 200,json=event('props'),headers={**headers,'x-requests-last':'4'})
        if path.endswith('/basketball_nba/odds'):return httpx.Response(200,json=[] if empty_lines else [event('lines')],headers={**headers,'x-requests-last':'2'})
        raise AssertionError(path)
    original=refresh.RefreshClient
    monkeypatch.setattr(refresh,'RefreshClient',lambda *a,**k:original(*a,**k,transport=httpx.MockTransport(handler)))
    manager=refresh.Refreshes(setup.engine,settings)
    with Session(setup.engine) as session,session.begin():
        job=store.OddsRefresh(device_id='fixture',started_at=now,status='running',details='{}');session.add(job);session.flush();identity=job.id
    return manager,identity,now,requests,event


def test_refresh_stores_current_props_and_game_lines_without_paper_bets(setup,monkeypatch):
    manager,identity,now,requests,event=environment(setup,monkeypatch)
    with Session(setup.engine) as session:
        before={table:session.scalar(select(func.count()).select_from(table)) for table in (db.PaperBet,db.PriceRow,db.Scan,db.EventSeen)}
    asyncio.run(manager.collect(identity,['nba','ncaaf']))
    result=manager.latest()
    assert result['status']=='complete' and result['credits_used']==6 and result['completed_requests']==2
    assert len(requests)==4 and not any('tomorrow/odds' in r.url.path for r in requests)
    picks=[p for p in catalog(setup.engine,manager.settings,now)['legs'] if p['event_id']=='refresh-event']
    assert len(picks)==2 and all(p['current'] and p['book']=='draftkings' for p in picks)
    lines=game_prices.rows(setup.engine,manager.settings,now)
    assert len(lines)==2 and lines[0]['Status']=='Current saved price'
    with Session(setup.engine) as session:
        for table,count in before.items():assert session.scalar(select(func.count()).select_from(table))==count
        assert session.scalar(select(func.count()).select_from(store.OddsSnapshot))==2


def test_unknown_balance_and_floor_send_no_paid_requests(setup,monkeypatch):
    for balance in (None,'2000'):
        with monkeypatch.context() as patch:
            manager,identity,now,requests,_=environment(setup,patch,balance=balance)
            asyncio.run(manager.collect(identity,['nba']))
            result=manager.latest()
            assert result['status']=='blocked' and result['credits_used']==0
            assert len(requests)==2 and not any(r.url.path.endswith('/odds') for r in requests)


def test_budget_stop_preserves_partial_game_quotes(setup,monkeypatch):
    manager,identity,now,requests,_=environment(setup,monkeypatch,max_credits=2)
    asyncio.run(manager.collect(identity,['nba']))
    result=manager.latest()
    assert result['status']=='partial' and result['completed_requests']==1 and result['credits_used']==2
    assert len(requests)==3 and game_prices.rows(setup.engine,manager.settings,now)


def test_provider_failure_does_not_retry_or_discard_success(setup,monkeypatch):
    manager,identity,now,requests,_=environment(setup,monkeypatch,fail_props=True)
    asyncio.run(manager.collect(identity,['nba']))
    result=manager.latest()
    assert result['status']=='partial' and result['errors'] and result['credit_reservation']==6
    assert len(requests)==4 and game_prices.rows(setup.engine,manager.settings,now)
    assert 'fixture-key' not in json.dumps(result)


def test_stale_and_empty_responses_do_not_refresh_old_offers(setup,monkeypatch):
    manager,identity,now,_,event=environment(setup,monkeypatch)
    manager.save(identity,'nba','props',event('props'),now)
    later=now+timedelta(seconds=1)
    manager.save(identity,'nba','props',dict(event('props'),bookmakers=[]),later)
    picks=[p for p in catalog(setup.engine,manager.settings,later)['legs'] if p['event_id']=='refresh-event']
    assert picks and not any(p['current'] for p in picks)
    manager.save(identity,'nba','lines',event('lines',old=True),now)
    assert all(r['Status']=='Needs fresh price' for r in game_prices.rows(setup.engine,manager.settings,now))


def test_refresh_routes_deduplicate_across_tabs_and_restart(setup,client,monkeypatch):
    started=threading.Event();finish=threading.Event();runs=[]
    async def collect(self,identity,sports):
        runs.append(sports);started.set();finish.wait(5)
        self.update(identity,'complete',dict(message='Fixture only.'))
    monkeypatch.setattr(refresh.Refreshes,'collect',collect)
    assert client.post('/api/odds-refresh',json={'sports':['bad']}).status_code==422
    assert client.post('/api/odds-refresh',json={'sports':[]}).status_code==422
    one=client.post('/api/odds-refresh',json={'sports':['nba']})
    assert one.status_code==202 and started.wait(2)
    two=client.post('/api/odds-refresh',json={'sports':['nfl']})
    assert one.json()['job']['id']==two.json()['job']['id']
    finish.set();client.app.state.odds_refreshes.thread.join(5)
    another=refresh.Refreshes(setup.engine,setup.settings)
    assert another.start('fixture',['nfl'])['cooldown_seconds']>0
    assert runs==[['nba']] and client.get('/api/odds-refresh').json()['job']['status']=='complete'


def test_interrupted_job_is_recovered_without_starting_collection(setup,monkeypatch):
    with Session(setup.engine) as session,session.begin():
        session.add(store.OddsRefresh(device_id='fixture',started_at=refresh.utcnow()-timedelta(seconds=30),status='running',details='{}'))
    manager=refresh.Refreshes(setup.engine,setup.settings)
    result=manager.status()
    assert result['job']['status']=='interrupted' and result['cooldown_seconds']>0 and manager.thread is None


def test_new_manual_observation_invalidates_an_older_slip(setup,client,monkeypatch):
    picks=[leg(i,setup.now) for i in (1,2)]
    monkeypatch.setattr(Panels,'parlay_snapshot',lambda *a:dict(status='ready',generated_at='fixture',legs=picks))
    with Session(setup.engine) as session,session.begin():
        session.add(store.OddsSnapshot(refresh_id=1,sport=picks[0]['sport'],event_id=picks[0]['event_id'],kind='props',
            observed_at=setup.now+timedelta(microseconds=1),commence_time=setup.now+timedelta(hours=1),payload='{}'))
    assert client.post('/api/parlay/slip',json=dict(generation='fixture',legs=[1,2])).status_code==409


def test_new_scheduled_observation_supersedes_manual_display(setup,monkeypatch):
    manager,identity,now,_,event=environment(setup,monkeypatch)
    manager.save(identity,'nba','props',event('props'),now)
    with Session(setup.engine) as session,session.begin():
        db.touch_events(session,{'refresh-event':('nba',now+timedelta(seconds=1))})
    # The event can have no registered PriceRow yet; its newer observation still matters.
    result=[p for p in catalog(setup.engine,manager.settings,now+timedelta(seconds=2))['legs'] if p['event_id']=='refresh-event']
    assert result and not any(p['current'] for p in result)


def test_manual_opportunity_is_displayed_without_an_experiment_or_paper_entry(setup,monkeypatch):
    manager,identity,now,_,event=environment(setup,monkeypatch)
    payload=event('props');reference=deepcopy(payload['bookmakers'][0]);reference['key']='pinnacle'
    payload['bookmakers'][0]['markets'][0]['outcomes'][0]['price']=120
    payload['bookmakers'].append(reference)
    manager.save(identity,'nba','props',payload,now)
    panels=Panels(setup.engine,manager.settings)
    try:
        rows=panels.board(now)['sections'][0]['rows']
        manual=[r for r in rows if r['Collection']=='Manual refresh']
        assert manual and all(r['_current'] and r['_opportunity_id'] is None for r in manual)
        assert manual[0]['Book']=='DraftKings' and manual[0]['Odds']=='+120'
    finally:panels.close()


def test_empty_bulk_response_cannot_leave_previous_game_odds_current(setup,monkeypatch):
    manager,identity,now,_,event=environment(setup,monkeypatch,empty_lines=True)
    manager.save(identity,'nba','lines',event('lines'),now-timedelta(seconds=1))
    asyncio.run(manager.collect(identity,['nba']))
    assert manager.latest()['empty_responses']==1
    assert game_prices.rows(setup.engine,manager.settings,now)==[]
