"""Read-only check of the installed Parlay Lab; never opens a sportsbook."""
from datetime import datetime, timezone
import json
import time

from playwright.sync_api import sync_playwright
from sqlalchemy import select
from sqlalchemy.orm import Session

from sports_sniper import db
from sports_sniper.config import ROOT, get_settings
from sports_sniper.mobile import security, store


def main():
    config = security.load_config()
    engine = db.make_engine(get_settings().database_url)
    with Session(engine) as session:
        device = session.scalar(select(store.Device).order_by(store.Device.created_at.desc()).limit(1))
        if device is None: raise RuntimeError('No paired device exists')
        cookie = security.cookie(config, device.id)
    engine.dispose()
    report = ROOT/'reports/parlay_lab_live'
    report.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            executable_path='C:/Program Files/Google/Chrome/Application/chrome.exe',
            headless=True, args=['--disable-gpu', '--disable-extensions'])
        try:
            context = browser.new_context(viewport={'width':390,'height':844}, is_mobile=True, has_touch=True)
            context.add_cookies([dict(name='supernova_device', value=cookie, url=config.origin,
                httpOnly=True, secure=True, sameSite='Strict')])
            page = context.new_page()
            page.set_default_timeout(30000)
            errors = []
            page.on('pageerror', lambda error:errors.append(str(error)))
            page.goto(config.origin, wait_until='domcontentloaded', timeout=60000)
            page.locator('#odds-refresh-start').wait_for()
            refresh_status=page.request.get(config.origin+'/api/odds-refresh')
            assert refresh_status.status==200
            assert set(refresh_status.json()['sports'])=={'nba','nfl','mlb','ncaaf'}
            assert page.request.get(config.origin+'/parlay.js').status == 200
            assert page.request.get(config.origin+'/parlay.css').status == 200
            page.get_by_role('button', name='More', exact=True).click()
            started = time.monotonic()
            page.locator('.view-tile').filter(has_text='Parlay Lab').click()
            page.locator('.parlay-layout').wait_for(timeout=60000)
            elapsed = round(time.monotonic()-started, 3)
            availability = page.evaluate('() => desk.data.availability || null')
            if not page.locator('.lab-leg').count():
                assert availability and availability['reason'] in ('no_saved_props_today',)
                assert page.get_by_text(availability['message'],exact=True).is_visible()
                assert page.get_by_role('button',name='View predictions',exact=True).is_visible()
                assert page.locator('#parlay-slip').is_hidden()
                page.get_by_role('button',name='View predictions',exact=True).click(trial=True)
            else:
                assert page.get_by_text('Your slip · 0 picks', exact=True).is_visible()
            assert page.locator('#lab-book option[value="draftkings"]').count()==1
            counts=page.evaluate('() => Object.fromEntries((desk.data.books||[]).map(book=>[book,desk.data.legs.filter(l=>l.book===book).length]))')
            page.locator('#lab-book').select_option('draftkings')
            assert page.locator('.lab-leg').count()==min(24,counts.get('draftkings',0))
            if counts.get('draftkings',0):
                current=page.evaluate('() => desk.data.legs.filter(l=>l.book==="draftkings" && l.current && Date.parse(l.expires_at)>Date.now()).length')
                page.locator('#lab-freshness').select_option('current')
                assert page.locator('.lab-leg').count()==min(24,current)
                page.locator('#lab-freshness').select_option('')
            assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
            page.screenshot(path=str(report/'phone.png'), full_page=True)
            page.set_viewport_size({'width':1440,'height':1000})
            page.screenshot(path=str(report/'desktop.png'), full_page=True)
            health = page.request.get(config.origin+'/health').json()
            assert health['notifications_enabled']
            assert not errors, errors
            result = dict(status='passed', checked_at=datetime.now(timezone.utc).isoformat(),
                read_only=True, seconds_to_parlay=elapsed, visible_picks=page.locator('.lab-leg').count(),
                availability=availability, by_book=counts,
                notifications_enabled=health['notifications_enabled'], page_errors=errors)
            result['manual_refresh_control']=True  # Read-only: never press the paid refresh in live QA.
            (report/'result.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
            print(json.dumps(result), flush=True)
        finally:
            browser.close()


if __name__=='__main__':
    main()
