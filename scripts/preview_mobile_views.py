"""Exercise every mobile tab with isolated, hypothetical data. No external sends."""
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import socket
import tempfile
import threading
import time
from unittest.mock import patch

from playwright.sync_api import sync_playwright
import uvicorn

from sports_sniper import db, parlay
from sports_sniper.config import ROOT, Settings
from sports_sniper.mobile.app import create_app
from sports_sniper.mobile.panels import Panels, CATALOG
from sports_sniper.mobile.security import load_config


def fixtures(now):
    stamp=now.isoformat()
    leg=dict(id=1,book='fanduel',sport='nba',event_id='fixture',event_name='Denver @ Phoenix',
        player='Jordan Ellis',player_key='jordanellis',market='player_points',market_label='Points',
        line=24.5,side='over',price=-110,decimal=1+100/110,probability=.52,
        commence_time=(now+timedelta(hours=2)).isoformat(),team='DEN',
        expires_at=(now+timedelta(hours=1)).isoformat(),observed_at=stamp,updated_at=stamp,
        model_prediction=26.8,model_probability=.59,model_at=stamp,model_version='Fixture-v1',
        link='https://sportsbook.fanduel.com/addToBetslip?marketId=42.1&selectionId=1')
    offer={'Offer':'Jordan Ellis over 24.5 points','Sport':'NBA','Book':'FanDuel','Game':'Denver @ Phoenix',
        'Odds':'-110','Model chance':'59.0%','Estimated EV':'5.0%','Conservative EV':'1.0%',
        'Evidence':'moderate','Seen':stamp,'Explanation':'Hypothetical browser fixture.',
        '_link':leg['link'],'_current':True,'_expires_at':leg['expires_at'],'_parlay':dict(leg)}
    prop={'Sport':'NBA','Player':'Jordan Ellis','Team':'DEN','Game':'Denver @ Phoenix','Stat':'Points',
        'Projection':'26.8','Line':'24.5','Model: over':'59%','Market: over':'52%',
        'Over odds':'-110','Under odds':'-105','Line from':'FanDuel','Likely range':'15.0 to 37.0',
        'Model version':'Fixture-v1','Starts':stamp,'Forecast made':stamp}
    game={'Sport':'NBA','Game':'Denver at Phoenix','Model spread':'Denver -2.5','Line':'Phoenix -1.5',
        'Spread lean':'Denver +1.5 (by 4.0)','Model total':'223.2','Total line':'225.5',
        'Total lean':'Under 225.5 (by 2.3)','Line from':'FanDuel','Starts':stamp,'Forecast made':stamp}
    ledger=[{'Pick':f'Fixture pick {i}','Sport':'NBA','Book':'FanDuel','Game':'Denver @ Phoenix',
        'Status':status,'Odds':'-110','Paper stake':'$1.00','Paper profit':None if status=='open' else '$0.91' if status=='won' else '$-1.00' if status=='lost' else '$0.00',
        'Actual stat':None if status=='open' else '24','Strategy':'automatic_v2' if i<4 else 'manual',
        'Replayed':'Yes' if i==5 else 'No','Entered':stamp}
        for i,status in enumerate(['won','lost','open','push','void','unknown'])]
    def section(title,rows,**kw):return dict(title=title,rows=rows,note='Hypothetical UI fixtures, not betting evidence.',**kw)
    results=[{'Group':'FanDuel','Bets':10,'W–L–P':'5-5-0','Pending':2,'Paper profit':'-$0.45','ROI':'-4.5%',
        'Closes':8,'Closing value':'1.5%','ROI standard error (games)':'8.0%'}]
    return {
        'today':dict(sections=[],issues=[],games=[dict(sport='nba',start=leg['commence_time'],away='Denver',home='Phoenix',
            collection='Waiting for planned window',quote_at=stamp,collected_at=stamp,
            forecasts={'games':{'status':'Saved','at':stamp},'props':{'status':'No matching saved forecast'}},
            plan=dict(lines_from=stamp,props_from=stamp,selection_from=stamp,selection_until=leg['commence_time']))],
            health=[dict(source='NBA lineups',status='Failed',at=stamp),dict(source='NBA / NCAA collector',status='Recent heartbeat',at=stamp)]),
        'board':dict(sections=[section('Saved opportunities',[offer],kind='offers')]),
        'longshots':dict(sections=[section('Saved opportunities',[offer],kind='offers'),section('Insufficient pricing evidence',[])]),
        'predictions':dict(sections=[section('Games · spreads & totals',[game],kind='game_forecast'),section('Player props',[prop],kind='prop_forecast')]),
        'paper':dict(sections=[section('Paper ledger',ledger,kind='ledger')]),
        'performance':dict(sections=[section('Original-price paper results',results),section('At personally checked prices',[{**results[0],'Bets':2,'W–L–P':'1-1-0'}])]),
        'movement':dict(sections=[section('Exact-line price movement',[{'Offer':offer['Offer'],'Sport':'NBA','Book':'FanDuel','Game':offer['Game'],
            'First odds':'+105','Latest odds':'-110','Best saved odds':'+100','Best book':'DraftKings','Break-even change':'3.0%','Latest seen':stamp}])]),
        'radar':dict(sections=[section('Recent opportunity changes',[{'Player':'Jordan Ellis','Sport':'NBA','Team':'DEN','Signal':'More minutes',
            'Earlier average':'24.0','Recent average':'32.0','Change':'33.3%','Last game':'2026-12-01','Explanation':'Fixture workload signal.'}])]),
        'arbs':dict(sections=[section('Cross-book prices',[{'Player':'Jordan Ellis','Game':offer['Game'],'Statistic':'Points','Type':'Middle',
            'Over':'23.5 · FanDuel -110','Under':'25.5 · DraftKings -110','Return if miss':'-4.5%','Return if middle':'90.9%',
            'Break-even chance':'4.8%','_link':leg['link'],'_second_link':'https://sportsbook.draftkings.com/'}])]),
        'nfl-report':dict(sections=[section('Dec 6 · DEN @ KC',[{'Book':'FanDuel','Bet':'DEN +3.5','Market':'Spread','Odds':'-110','Seen':stamp}],
            source_at=stamp),section('Dec 6 · BUF @ NE',[{'Book':'FanDuel','Bet':'Under 44.5','Market':'Total','Odds':'-110','Seen':stamp}])]),
        'models':dict(sections=[section('Prospective forecast accuracy',[{'Model':'Fixture points challenger','Stat':'Points','Baseline':'Production','Games':20,'Player-games':100,'Candidate RMSE':'5.100','Baseline RMSE':'5.200','95% gain interval':'-0.100 to +0.400','Interval measures':'Squared error gain','Report status':'collecting','Report saved':stamp}],kind='model_accuracy'), section('Prospective probability accuracy',[{'Model':'Fixture points challenger','Book':'FanDuel','Candidate Brier':'Unknown','Production Brier':'Unknown','Market Brier':'Unknown','Games':0,'Offers':0,'Evidence':'No settled identical offers'}],kind='model_probability'), section('Probability comparison',[{'Model':'Fixture current','Brier':.25,'MAE':4.5,'Rows':100,'Market Brier':.24}]),
            section('Later validation',[{'Model':'Fixture challenger','Brier':.249,'MAE':4.4,'Rows':100}])]),
        'backtest':dict(sections=[section('Rules compared',[{'Rule':'Fixture fixed rule','Settled':100,'W-L-P':'52-48-0','ROI':'-0.7%',
            '95% interval':'-12% to +11%','Closing value':'1.0%','Max drawdown (units)':8}])]),
        'shortlist':dict(sections=[section('Frozen strategy comparison',[{'Market':'Points','Model':'Consensus only','Selected completed':25,
            'W–L':'13-12','Paper profit':'-$0.18','Exact closes':20,'Account checks with exact closes':None,'Review':'Collecting evidence'}])],active_checks=[]),
        'profit':dict(metrics=[dict(label='Data subscription',value='$30 / month'),dict(label='Verified actual net profit',value='Unreconciled')],
            sections=[section('After operating costs',[{'Sport':'NBA','Book':'FanDuel','Checked prices':None,'Actual net profit':None,'Paper scenario profit':'-$25.00'}])]),
        'parlay':dict(legs=[leg,{**leg,'id':2,'side':'under','price':-105,'model_probability':.41,
            'link':'https://sportsbook.fanduel.com/addToBetslip?marketId=42.1&selectionId=2'}],sections=[],correlations_available=True,model_sources_unavailable=[])
    }


def main():
    print('Preparing isolated fixtures for all 15 views',flush=True)
    report=ROOT/'reports/mobile_views_preview';report.mkdir(parents=True,exist_ok=True)
    now=datetime.now(timezone.utc);data=fixtures(now)
    def build(self,key):return dict(**CATALOG[key],generated_at=now.isoformat(),research_only=True,**data[key])
    with tempfile.TemporaryDirectory(prefix='supernova-views-') as temporary:
        path=Path(temporary);settings=Settings(_env_file=None,database_url=f'sqlite:///{(path/"preview.db").as_posix()}')
        engine=db.make_engine(settings.database_url);db.init_db(engine);config=load_config(path/'secrets')
        with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
        config.origin=f'http://127.0.0.1:{port}'
        with patch.object(Panels,'build',build),patch.object(parlay,'load',return_value={'nba':{}}):
            server=uvicorn.Server(uvicorn.Config(create_app(settings,engine,config),host='127.0.0.1',port=port,log_level='warning'))
            thread=threading.Thread(target=server.run,daemon=True);thread.start()
            try:
                deadline=time.monotonic()+120
                while not server.started:
                    if time.monotonic()>deadline:raise RuntimeError('Preview server did not start')
                    time.sleep(.2)
                with sync_playwright() as playwright:
                    browser=playwright.chromium.launch(executable_path='C:/Program Files/Google/Chrome/Application/chrome.exe',headless=True,
                        args=['--disable-gpu','--disable-extensions'])
                    try:
                        context=browser.new_context(viewport={'width':390,'height':844},is_mobile=True,has_touch=True)
                        page=context.new_page();page.set_default_timeout(30000);errors=[]
                        page.on('pageerror',lambda error:errors.append(str(error)))
                        page.goto(config.origin,wait_until='domcontentloaded',timeout=60000)
                        page.get_by_label('Device pairing code').fill(config.pairing_code)
                        page.get_by_role('button',name='Connect this device').click()
                        page.get_by_text('No scans saved yet',exact=True).wait_for()
                        def open_view(key):
                            page.get_by_role('button',name='More',exact=True).click()
                            page.locator('.view-tile').filter(has=page.get_by_text(CATALOG[key]['title'],exact=True)).click()
                            page.locator('#panel-status').filter(has_text='Loaded').wait_for()
                        print('Testing every view and responsive cards',flush=True)
                        for key in CATALOG:
                            open_view(key)
                            target=page.locator('.lab-leg' if key=='parlay' else '.today-game' if key=='today' else '.view-card').first
                            target.wait_for()
                            assert page.evaluate('document.documentElement.scrollWidth <= innerWidth'),key
                            if key!='performance':assert target.locator('h3').inner_text() not in ('NBA','FanDuel'),key
                            print('Checked '+key,flush=True)
                            if key in ('today','models','board','predictions','paper'):page.screenshot(path=str(report/('phone-'+key+'.png')),full_page=True)
                        page.get_by_role('button',name='Today',exact=True).click()
                        page.get_by_text('Waiting for planned window',exact=True).wait_for()
                        assert page.get_by_text('No matching saved forecast',exact=True).is_visible()
                        assert page.get_by_text('Failed',exact=True).is_visible()
                        open_view('models')
                        assert page.get_by_text('Production',exact=True).count() > 0 or 'Production' in page.locator('#panel-content').inner_text()
                        assert '5.100' in page.locator('#panel-content').inner_text()
                        assert 'No settled identical offers' in page.locator('#panel-content').inner_text()
                        page.get_by_role('button',name='More',exact=True).click()
                        assert page.locator('.view-tile').count()==15
                        page.screenshot(path=str(report/'phone-tools.png'),full_page=True)
                        open_view('predictions')
                        assert page.locator('.view-card h3').first.inner_text()=='Jordan Ellis'
                        assert '26.8' in page.locator('.view-card .view-metrics').inner_text()
                        assert '59%' in page.locator('.view-card .view-metrics').inner_text()
                        page.screenshot(path=str(report/'phone-forecast.png'),full_page=True)
                        page.get_by_role('button',name='Find current prices',exact=True).click()
                        page.locator('#lab-search').wait_for()
                        assert page.locator('#lab-search').input_value()=='Jordan Ellis'
                        assert '0 picks' in page.locator('#parlay-slip summary').inner_text()
                        open_view('predictions');page.locator('#panel-section').select_option('0')
                        assert page.locator('.view-card h3').inner_text()=='Denver at Phoenix'
                        assert page.locator('.forecast-comparison').count()==1
                        open_view('paper')
                        assert page.locator('.record-counts strong').all_text_contents()==['1','1','1','1','1','1']
                        page.locator('#panel-filter-details').evaluate('(el)=>el.open=true')
                        page.locator('#panel-result').select_option('won')
                        assert page.locator('.view-card').count()==1
                        assert 'Won' in page.locator('.view-card .result-chip').inner_text()
                        open_view('movement');open_view('paper')
                        assert page.locator('#panel-result').input_value()=='won'
                        page.locator('#panel-filter-details').evaluate('(el)=>el.open=true')
                        page.locator('#panel-reset').click()
                        assert page.locator('.view-card').count()==6
                        page.screenshot(path=str(report/'phone-ledger.png'),full_page=True)
                        page.locator('#panel-search').fill('no such player')
                        page.get_by_text('No matching records',exact=True).wait_for()
                        page.locator('#panel-content').get_by_role('button',name='Reset filters',exact=True).click()
                        assert page.locator('.view-card').count()==6
                        open_view('board')
                        page.get_by_role('button',name='Add to slip',exact=True).click()
                        page.locator('#parlay-slip summary').filter(has_text='1 pick').wait_for()
                        page.locator('#parlay-slip').evaluate('(el)=>el.open=true')
                        page.get_by_role('button',name='Clear',exact=True).click()
                        # A changed current price must not be silently added from an old card.
                        data['parlay']['legs'][0]['price']=-125
                        open_view('board');page.get_by_role('button',name='Add to slip',exact=True).click()
                        page.locator('#message').filter(has_text='odds changed').wait_for()
                        data['parlay']['legs'][0]['price']=-110
                        # Expired offers can be read as history, never added as current picks.
                        data['board']['sections'][0]['rows'][0]['_expires_at']=(now-timedelta(minutes=1)).isoformat()
                        open_view('board');page.locator('#panel-filter-details').evaluate('(el)=>el.open=true')
                        page.locator('#panel-history').check()
                        assert page.locator('.view-card .quote-state').inner_text()=='Expired quote'
                        assert page.get_by_role('button',name='Add to slip',exact=True).count()==0
                        open_view('profit');assert 'Unreconciled' in page.locator('#panel-content').inner_text()
                        assert '—' in page.locator('.view-card').inner_text()
                        page.set_viewport_size({'width':1440,'height':1000});open_view('predictions')
                        page.locator('#panel-section').select_option('1')
                        page.screenshot(path=str(report/'desktop-forecast.png'),full_page=True)
                        open_view('backtest');page.screenshot(path=str(report/'desktop-research.png'),full_page=True)
                        with page.expect_download() as download:page.get_by_role('button',name='Export view',exact=True).click()
                        assert download.value.suggested_filename=='supernova-backtest.json'
                        page.get_by_role('button',name='Notifications & settings',exact=True).click()
                        assert not page.locator('.settings-history').get_attribute('open')
                        page.locator('.settings-history summary').click()
                        assert not errors,errors
                    finally:
                        if errors:print(json.dumps({'page_errors':errors}),flush=True)
                        browser.close()
                (report/'result.json').write_text(json.dumps(dict(status='passed',fixture_only=True,page_errors=errors,
                    checks=['all 15 views','phone and desktop layout','forecast values','game comparison',
                    'forecast to current prices','ledger outcome counts','filters and persistence','reset and empty state',
                    'exact-offer add to slip','changed-price rejection','expired-history guard','unknown profits',
                    'research export','settings history']),indent=2)+'\n')
                print('All dashboard browser checks passed; no external sends or real records.',flush=True)
            finally:
                server.should_exit=True;thread.join(timeout=20);engine.dispose()


if __name__=='__main__':main()
