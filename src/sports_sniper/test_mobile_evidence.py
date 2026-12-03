"""Read-only overview/evidence contracts; no provider calls, scoring or wagers."""
from datetime import datetime, timedelta, timezone
import json

from sqlalchemy import select
from sqlalchemy.orm import Session

from sports_sniper import db
from sports_sniper.mobile import overview, model_comparison
from sports_sniper.mobile.panels import Panels
from sports_sniper.test_mobile import setup, client


def test_today_distinguishes_waiting_missing_stale_and_fresh():
    now=datetime.now(timezone.utc); start=now+timedelta(hours=2)
    plan=overview.windows('nba',start)
    assert overview.collection_state(now,start,plan,None,300)=='Waiting for planned window'
    active=start-timedelta(minutes=30)
    assert overview.collection_state(active,start,plan,None,300)=='No fresh quote in active window'
    assert overview.collection_state(active,start,plan,active-timedelta(minutes=6),300)=='No fresh quote in active window'
    assert overview.collection_state(active,start,plan,active-timedelta(seconds=30),300)=='Fresh saved quote'
    assert overview.collection_state(active,start,plan,active+timedelta(seconds=30),300)!='Fresh saved quote'
    assert overview.collection_state(start,start,plan,start,300)=='Game started'
    assert overview.windows('mlb',start)=={}


def test_overview_identity_checks_teams_and_time():
    now=datetime.now(timezone.utc)
    game=dict(sport='nba',game_id='native',start=now,away='BRO',home='OKL')
    record=dict(sport='nba',start=now+timedelta(minutes=10),away='Brooklyn Nets',home='Oklahoma City Thunder')
    assert overview.matches(game,record)
    assert not overview.matches(game,dict(record,home='Chicago Bulls'))
    assert not overview.matches(game,dict(record,start=now+timedelta(days=1)))
    assert not overview.matches(game,dict(record,home=record['away'],away=record['home']))
    assert overview.matches(game,dict(record,home=record['away'],away=record['home']),unordered=True)


def test_today_keeps_missing_forecasts_and_failed_health_visible(setup,monkeypatch):
    with Session(setup.engine) as session:
        row=session.scalar(select(db.PriceRow).where(db.PriceRow.sport=='nba'))
        away,home=row.event_name.split(' @ ')
        game=dict(sport='nba',game_id='fixture',start=db.as_utc(row.commence_time),away=away,home=home)
        count=session.query(db.PaperBet).count()
    monkeypatch.setattr(overview,'schedules',lambda *args:([game],[]))
    monkeypatch.setattr(overview,'forecast_times',lambda *args:([],['NBA props forecast read failed']))
    report=dict(source_health=[dict(source='nba_lineups',last_status='failed',last_observed_at=setup.now.isoformat())])
    result=overview.build(setup.engine,setup.settings,setup.now,lambda name:report if name=='nba_role_evidence_latest.json' else None)
    assert result['games'][0]['quote_at'] is not None
    assert result['games'][0]['forecasts']['games']['status']=='No matching saved forecast'
    assert result['health'][-1]['status']=='Failed'
    assert result['issues']==['NBA props forecast read failed']
    with Session(setup.engine) as session: assert session.query(db.PaperBet).count()==count


def test_missing_reports_are_unknown_not_zero_accuracy():
    result=model_comparison.sections(datetime.now(timezone.utc),lambda name:None)
    row=result[0]['rows'][0]
    assert row['Games'] is None and row['Candidate MAE']=='Unknown'
    assert row['Report status']=='Report unavailable'
    assert result[1]['rows'][0]['Offers'] is None


def test_model_cards_keep_paired_samples_books_and_intervals_separate():
    now=datetime.now(timezone.utc)
    metrics=dict(offers=12,games=4,player_games=8,probability={k:dict(brier=v,calibration=[]) for k,v in [('candidate',.23),('production',.25),('market',.24)]},
        brier_gain_vs_production=dict(lower=-.01,upper=.02),brier_gain_vs_market=dict(status='fewer_than_20_games'))
    reports={
        'nba_role_points_latest.json':dict(built_at=now.isoformat(),accuracy_vs_production=dict(games=4,player_games=8,
            candidate=dict(mae=0,rmse=0),parent=dict(mae=1,rmse=2),mse_gain=dict(lower=-1,upper=2))),
        'nba_role_points_linked_offers_latest.json':dict(built_at=now.isoformat(),probabilities_by_production_version={'frozen-v1':{
            book:dict(all_identical_offers=metrics,candidate_selected=dict(metrics,offers=3)) for book in ('fanduel','draftkings')}})}
    result=model_comparison.sections(now,reports.get)
    row=result[0]['rows'][1]
    assert row['Games']==4 and row['Candidate MAE']=='0.000' and row['Baseline']=='Production'
    assert row['95% gain interval']=='-1.000 to +2.000'
    rows=[r for r in result[1]['rows'] if 'Book' in r]
    assert len(rows)==4 and {r['Book'] for r in rows}=={'fanduel','draftkings'}
    assert {r['Offers'] for r in rows}=={3,12} and all(r['Market Brier']=='0.240' for r in rows)
    assert all(r['Production version']=='frozen-v1' for r in rows)


def test_future_report_does_not_become_current_evidence():
    now=datetime.now(timezone.utc)
    result=model_comparison.sections(now,lambda _:dict(built_at=(now+timedelta(days=1)).isoformat(),
        primary=dict(games=100,candidate=dict(mae=0))))
    assert result[0]['rows'][0]['Games'] is None


def test_four_stat_uncertainty_is_not_relabelled_as_95_percent():
    now=datetime.now(timezone.utc)
    report=dict(built_at=now.isoformat(),groups={'pts':dict(primary=dict(games=42),
        paired_mse_gain=dict(game_cluster_98_75_percent=[-.64,1.34]))})
    result=model_comparison.sections(now,lambda name:report if name=='nba_evidence_props_latest.json' else None)
    row=result[0]['rows'][-1]
    assert row['98.75% gain interval']=='-0.640 to +1.340'
    assert '95% gain interval' not in row and row['Games']==42


def test_locked_pick_does_not_invent_mean_from_probability(client,setup):
    value=client.get(f'/api/offers/{setup.bet_id}').json()
    assert value['model_prediction'] is None and 'not stored' in value['model_prediction_note']
    assert 'probability' in value and 'quote_updated_at' in value
    assert client.get('/api/tabs').json()[0]['id']=='today'
