"""Read-only release check of the redesigned private dashboard. No sends or wagers."""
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
    config=security.load_config();engine=db.make_engine(get_settings().database_url)
    with Session(engine) as session:
        device=session.scalar(select(store.Device).order_by(store.Device.created_at.desc()).limit(1))
        if device is None:raise RuntimeError('No paired device exists')
        cookie=security.cookie(config,device.id)
    engine.dispose();folder=ROOT/'reports/mobile_views_live';folder.mkdir(parents=True,exist_ok=True)
    with sync_playwright() as playwright:
        browser=playwright.chromium.launch(executable_path='C:/Program Files/Google/Chrome/Application/chrome.exe',headless=True,
            args=['--disable-gpu','--disable-extensions'])
        try:
            context=browser.new_context(viewport={'width':390,'height':844},is_mobile=True,has_touch=True)
            context.add_cookies([dict(name='supernova_device',value=cookie,url=config.origin,httpOnly=True,secure=True,sameSite='Strict')])
            page=context.new_page();page.set_default_timeout(30000);errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
            page.goto(config.origin,wait_until='domcontentloaded',timeout=60000)
            for asset in ('views.js','views.css','parlay.js','today.js'):
                assert page.request.get(config.origin+'/'+asset).status==200
            results=[]
            for title in ('Today','Model Comparison','Parlay Lab','Predictions','Paper Bets'):
                page.get_by_role('button',name='More',exact=True).click();assert page.locator('.view-tile').count()==15
                start=time.monotonic();page.locator('.view-tile').filter(has=page.get_by_text(title,exact=True)).click()
                page.wait_for_function("() => /Loaded |Showing previous snapshot/.test(document.getElementById('panel-status').textContent)",timeout=120000)
                assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
                if title=='Today':
                    assert page.locator('.today-health').is_visible()
                    assert page.evaluate('() => Array.isArray(desk.data.games) && Array.isArray(desk.data.health)')
                if title=='Model Comparison':
                    assert page.get_by_text('Prospective forecast accuracy',exact=True).is_visible()
                    assert page.get_by_text('Prospective probability accuracy',exact=True).is_visible()
                if title=='Parlay Lab':
                    assert page.locator('.parlay-layout').count()==1
                result=dict(view=title,seconds=round(time.monotonic()-start,3),visible_records=page.locator('.view-card').count())
                results.append(result);print(json.dumps(result),flush=True)
                page.screenshot(path=str(folder/(title.lower().replace(' ','-').replace('&','and')+'.png')),full_page=True)
            page.get_by_role('button',name='More',exact=True).click();page.screenshot(path=str(folder/'tools.png'),full_page=True)
            page.get_by_role('button',name='Notifications & settings',exact=True).click()
            page.locator('.settings-history summary').wait_for()
            health=page.request.get(config.origin+'/health').json();assert health['notifications_enabled'] and health['last_delivery_pass_at']
            assert not errors,errors
            summary=dict(status='passed',checked_at=datetime.now(timezone.utc).isoformat(),read_only=True,
                views=results,page_errors=errors,notifications_enabled=True)
            (folder/'result.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
            print('Private dashboard release checks passed.',flush=True)
        finally:browser.close()


if __name__=='__main__':main()
