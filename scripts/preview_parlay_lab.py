"""Isolated Parlay Lab browser QA; no sportsbook requests or real wagers."""
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import socket
import tempfile
import threading
import time
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

from playwright.sync_api import sync_playwright
import uvicorn

from sports_sniper import db, parlay
from sports_sniper.config import ROOT, Settings
from sports_sniper.mobile.app import create_app
from sports_sniper.mobile.panels import CATALOG, Panels
from sports_sniper.mobile.security import load_config


def main():
    report = ROOT/'reports/parlay_lab_preview'
    report.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc)
    picks = []
    for i, (player, market, line, prediction, chance) in enumerate([
        ('Jordan Ellis', 'points', 24.5, 26.8, .59),
        ('Marcus Reed', 'assists', 6.5, 7.2, .56),
        ('Alex Morgan', 'rebounds', 8.5, None, None),
    ], 1):
        for side in ('over', 'under'):
            ident = len(picks)+1
            picks.append(dict(id=ident, sport='nba', book='fanduel', event_id='fixture-game',
                event_name='Denver @ Phoenix', player=player, player_key=f'p{i}',
                market=f'player_{market}', market_label=market.title(), line=line, side=side,
                price=-110 if side=='over' else -105, decimal=1+100/110, probability=.51,
                team='DEN' if i==1 else 'PHX', commence_time=(now+timedelta(hours=1)).isoformat(),
                observed_at=now.isoformat(), updated_at=now.isoformat(),
                expires_at=(now+timedelta(minutes=20)).isoformat(),
                model_prediction=prediction, model_probability=chance if side=='over' or chance is None else 1-chance,
                model_at=(now-timedelta(minutes=25)).isoformat(), model_version='Fixture model',
                link=f'https://sportsbook.fanduel.com/addToBetslip?marketId=42.{i}&selectionId={ident}'))
    picks.append({**picks[0], 'id':7, 'book':'draftkings', 'link':None})

    def build(self, key):
        return dict(**CATALOG[key], generated_at=now.isoformat(), research_only=True,
            legs=picks if key=='parlay' else [], correlations_available=True,
            model_sources_unavailable=[], notice=None, sections=[])

    with tempfile.TemporaryDirectory(prefix='supernova-parlay-') as temporary:
        path = Path(temporary)
        settings = Settings(_env_file=None, database_url=f'sqlite:///{(path/"qa.db").as_posix()}')
        engine = db.make_engine(settings.database_url)
        db.init_db(engine)
        config = load_config(path/'secrets')
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            port = sock.getsockname()[1]
        config.origin = f'http://127.0.0.1:{port}'
        with patch.object(Panels, 'build', build), patch.object(parlay, 'load', return_value={'nba':{}}):
            server = uvicorn.Server(uvicorn.Config(create_app(settings, engine, config),
                host='127.0.0.1', port=port, log_level='warning'))
            thread = threading.Thread(target=server.run, daemon=True)
            thread.start()
            try:
                deadline = time.monotonic()+120
                while not server.started:
                    if time.monotonic()>deadline: raise RuntimeError('Preview did not start')
                    time.sleep(.1)
                print('Checking Parlay Lab on phone and desktop', flush=True)
                with sync_playwright() as playwright:
                    browser = playwright.chromium.launch(
                        executable_path='C:/Program Files/Google/Chrome/Application/chrome.exe',
                        headless=True, args=['--disable-gpu', '--disable-extensions'])
                    context = browser.new_context(viewport={'width':390, 'height':844},
                        is_mobile=True, has_touch=True)
                    page = context.new_page()
                    page.set_default_timeout(20000)
                    errors = []
                    page.on('pageerror', lambda error:errors.append(str(error)))
                    # Record handoff URLs in a fake popup; never visit a sportsbook.
                    context.add_init_script("""window.open=()=>({opener:null,document:{title:'',body:{textContent:''}},
                        location:{replace:url=>{window.__handoff=url;}},close:()=>{}});""")
                    page.goto(config.origin, wait_until='domcontentloaded', timeout=60000)
                    print('Preview loaded; pairing isolated browser', flush=True)
                    page.get_by_label('Device pairing code').fill(config.pairing_code)
                    page.get_by_role('button', name='Connect this device').click()
                    page.get_by_role('button', name='More', exact=True).click()
                    page.locator('.view-tile').filter(has_text='Parlay Lab').click()
                    page.locator('.lab-leg').first.wait_for()
                    print('Parlay cards loaded; checking slip interactions', flush=True)
                    assert page.locator('.lab-leg').count()==7
                    assert page.locator('#lab-book').input_value()==''
                    page.locator('#lab-book').select_option('fanduel')
                    assert page.locator('.lab-leg').count()==6
                    card = page.locator('.lab-leg').first
                    assert card.locator('.leg-metrics').inner_text().splitlines()[:8]==[
                        'Odds', '-110', 'Prediction', '26.8', 'Model chance', '59.0%', 'Market chance', '51.0%']
                    assert 'Quote age' in card.locator('.leg-metrics').inner_text()
                    page.screenshot(path=str(report/'phone-browse.png'), full_page=True)
                    card.get_by_role('button').click()
                    page.locator('#parlay-slip summary').click()
                    page.get_by_role('button', name='Open FanDuel with 1 pick', exact=True).wait_for()
                    # Replacing the same player's other side cannot create two legs.
                    page.locator('#parlay-slip summary').click()
                    page.locator('.lab-leg').nth(1).get_by_role('button').click()
                    assert page.locator('#parlay-slip summary').inner_text().startswith('Your slip · 1 pick')
                    page.locator('.lab-leg').nth(2).get_by_role('button').click()
                    page.locator('#parlay-slip summary').click()
                    page.get_by_role('button', name='Compare parlay probabilities').click()
                    page.get_by_text('Model parlay chance', exact=True).wait_for()
                    assert 'Enter those odds' in page.locator('.slip-results').inner_text()
                    page.get_by_label('Sportsbook combined odds').fill('+350')
                    page.get_by_role('button', name='Compare parlay probabilities').click()
                    page.get_by_text('Model EV', exact=True).wait_for()
                    page.get_by_role('button', name='Open FanDuel with 2 picks', exact=True).click()
                    page.wait_for_function('Boolean(window.__handoff)')
                    selections = parse_qs(urlsplit(page.evaluate('window.__handoff')).query)
                    assert selections['selectionId[0]'] == ['2']
                    assert selections['selectionId[1]'] == ['3']
                    print('Combined sportsbook handoff verified without visiting book', flush=True)
                    assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
                    page.screenshot(path=str(report/'phone-slip.png'), full_page=True)
                    page.locator('#parlay-slip summary').click()
                    page.locator('#lab-book').select_option('draftkings')
                    page.locator('.lab-leg').first.get_by_role('button').click()
                    assert 'Clear it to switch' in page.locator('.parlay-browse .notice').inner_text()
                    page.get_by_role('button', name='All views', exact=True).click()
                    page.locator('.view-tile').filter(has_text='Parlay Lab').click()
                    page.locator('.lab-leg').first.wait_for()
                    assert '2 picks' in page.locator('#parlay-slip summary').inner_text()
                    page.set_viewport_size({'width':1440,'height':1000})
                    page.locator('#parlay-slip').evaluate('(element)=>element.open=true')
                    assert page.locator('.slip-leg').count()==2
                    page.screenshot(path=str(report/'desktop.png'), full_page=True)
                    page.get_by_role('button', name='Clear', exact=True).click()
                    page.locator('#lab-book').select_option('draftkings')
                    page.locator('.lab-leg').first.get_by_role('button').click()
                    page.get_by_role('button', name='Open picks individually', exact=True).click()
                    page.get_by_text('select manually in DraftKings.', exact=False).wait_for()
                    page.get_by_role('button', name='Clear', exact=True).click()
                    page.locator('#lab-book').select_option('fanduel')
                    page.get_by_label('Search players', exact=True).fill('Alex')
                    assert page.locator('.lab-leg').count()==2
                    assert '—' in page.locator('.lab-leg').first.locator('.leg-metrics').inner_text()
                    # A completed scan reaches the open view without Refresh. Keep the
                    # chosen filters/slip, and disable a disappeared or expired quote.
                    page.locator('.lab-leg').first.get_by_role('button').click()
                    old_generation = page.evaluate('() => desk.data.generated_at')
                    fresh = dict(build(None, 'parlay'), generated_at=(now+timedelta(seconds=1)).isoformat(),
                        legs=[dict(p, price=-120 if p['player']=='Alex Morgan' else p['price']) for p in picks])
                    page.route('**/api/panels/parlay*', lambda route:route.fulfill(json=fresh))
                    page.wait_for_function('(old) => desk.data.generated_at !== old', arg=old_generation, timeout=20000)
                    assert page.locator('#lab-search').input_value() == 'Alex'
                    assert page.locator('#lab-book').input_value() == 'fanduel'
                    assert page.locator('.slip-leg').count() == 1
                    assert '-120' in page.locator('.slip-leg').inner_text()
                    assert 'odds changed' in page.locator('.parlay-browse .notice').inner_text()
                    fresh['generated_at'] = (now+timedelta(seconds=2)).isoformat()
                    fresh['legs'] = [dict(p, expires_at=(now-timedelta(seconds=1)).isoformat()) for p in fresh['legs']]
                    page.wait_for_function('(generation) => desk.data.generated_at === generation', arg=fresh['generated_at'], timeout=20000)
                    assert page.locator('.lab-leg').first.get_by_role('button').is_disabled()
                    assert page.locator('.slip-open').is_disabled()
                    assert page.locator('#lab-search').input_value() == 'Alex'
                    print('Automatic scan refresh, filters, slip and expired-price guards passed', flush=True)
                    page.locator('#lab-freshness').select_option('current')
                    assert page.locator('.lab-leg').count()==0
                    page.get_by_role('button',name='Reset filters',exact=True).click()
                    assert page.locator('.lab-leg').count()==7
                    page.locator('#lab-book').select_option('draftkings')
                    assert page.locator('.lab-leg').count()==1 and page.locator('.lab-leg').get_by_role('button').is_disabled()
                    page.screenshot(path=str(report/'draftkings-saved-prices.png'),full_page=True)
                    print('DraftKings and all-day/current-price filters passed',flush=True)
                    assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
                    assert not errors, errors
                    browser.close()
                (report/'result.json').write_text(json.dumps(dict(status='passed', fixture_only=True,
                    checks=['exact model values', 'phone/desktop layout', 'add/remove/replace',
                        'single book', 'draft persists across views', 'same-game quoted price',
                        'combined selection handoff', 'missing-link fallback', 'missing forecasts',
                        'player filter', 'automatic refresh', 'filter/slip preservation',
                        'changed odds notice', 'expired prices disabled', 'all sportsbooks', 'DraftKings filter',
                        'current-price filter', 'reset filters', 'no JavaScript errors']), indent=2)+'\n')
                print('Parlay browser checks passed; all picks were hypothetical fixtures.', flush=True)
            finally:
                server.should_exit = True
                thread.join(timeout=20)
                engine.dispose()


if __name__=='__main__':
    main()
