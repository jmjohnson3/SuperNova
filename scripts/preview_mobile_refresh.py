"""Browser QA of manual refresh, with isolated fixtures and no external requests."""
import asyncio
from datetime import datetime,timedelta,timezone
import json
from pathlib import Path
import socket
import tempfile
import threading
import time
from unittest.mock import patch

from playwright.sync_api import sync_playwright
import uvicorn

from sports_sniper import db
from sports_sniper.config import ROOT,Settings
from sports_sniper.mobile.app import create_app
from sports_sniper.mobile.odds_refresh import Refreshes
from sports_sniper.mobile.panels import Panels,CATALOG
from sports_sniper.mobile.security import load_config


def main():
    report=ROOT/'reports/mobile_refresh_preview';report.mkdir(parents=True,exist_ok=True)
    now=datetime.now(timezone.utc);done=threading.Event();runs=[]
    leg=dict(id=1,sport='nba',book='draftkings',event_id='fixture-game',event_name='Denver @ Phoenix',
        player='Fixture player',player_key='fixture player',market='player_points',market_label='Points',line=20.5,
        side='over',price=-110,decimal=1+100/110,probability=None,current=True,calculation_supported=True,
        observed_at=now.isoformat(),updated_at=now.isoformat(),expires_at=(now+timedelta(minutes=30)).isoformat(),
        commence_time=(now+timedelta(hours=1)).isoformat(),link=None)
    def build(self,key):
        return dict(**CATALOG[key],generated_at=(now+timedelta(seconds=1 if done.is_set() else 0)).isoformat(),
            sections=[],legs=[dict(leg,price=-120 if done.is_set() else -110)] if key=='parlay' else [],
            books=['fanduel','draftkings'],correlations_available=False,model_sources_unavailable=[],notice=None)
    async def collect(self,identity,sports):
        runs.append(sports)
        while not done.is_set():await asyncio.sleep(.1)
        self.update(identity,'partial',dict(message='Fixture refresh finished with a gap.',completed_requests=1,
            planned_requests=2,credits_used=4,credits_remaining=9996,warnings=['Fixture provider returned an empty market.']))
    with tempfile.TemporaryDirectory(prefix='mobile-refresh-qa-') as temp:
        path=Path(temp);settings=Settings(_env_file=None,database_url=f'sqlite:///{(path/"qa.db").as_posix()}')
        engine=db.make_engine(settings.database_url);config=load_config(path/'secrets')
        with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
        config.origin=f'http://127.0.0.1:{port}'
        with patch.object(Panels,'build',build),patch.object(Refreshes,'collect',collect):
            server=uvicorn.Server(uvicorn.Config(create_app(settings,engine,config),host='127.0.0.1',port=port,log_level='warning'))
            thread=threading.Thread(target=server.run,daemon=True);thread.start()
            try:
                deadline=time.monotonic()+60
                while not server.started:
                    if time.monotonic()>deadline:raise RuntimeError('Preview did not start')
                    time.sleep(.1)
                with sync_playwright() as playwright:
                    browser=playwright.chromium.launch(executable_path='C:/Program Files/Google/Chrome/Application/chrome.exe',
                        headless=True,args=['--disable-gpu','--disable-extensions'])
                    try:
                        page=browser.new_page(viewport={'width':390,'height':844},is_mobile=True,has_touch=True)
                        errors=[];page.on('pageerror',lambda error:errors.append(str(error)));page.set_default_timeout(30000)
                        page.goto(config.origin,wait_until='domcontentloaded')
                        page.get_by_label('Device pairing code').fill(config.pairing_code)
                        page.get_by_role('button',name='Connect this device').click()
                        page.wait_for_function('()=>!document.getElementById("odds-refresh-start").disabled')
                        assert runs==[]  # Page loads, GETs and view switches do not collect odds.
                        for key in CATALOG:
                            page.evaluate('(key)=>openTab(key)',key)
                            page.wait_for_function('(key)=>desk.data?.id===key',arg=key)
                            assert page.locator('#odds-refresh-start').is_visible()
                        print('Refresh control present on all 15 views',flush=True)
                        page.evaluate('()=>openTab("parlay")')
                        page.locator('.lab-leg').wait_for()
                        page.locator('#lab-book').select_option('draftkings')
                        page.get_by_label('Search players',exact=True).fill('Fixture')
                        page.locator('.lab-leg button[data-add]').click()
                        page.locator('#odds-refresh-sport').select_option('nba')
                        page.locator('#odds-refresh-start').click()
                        page.wait_for_function('()=>document.getElementById("odds-refresh-start").textContent==="Refreshing…"')
                        assert runs==[['nba']] and page.locator('#odds-refresh-start').is_disabled()
                        page.get_by_role('button',name='Notifications & settings').click()
                        assert page.locator('#odds-refresh-start').is_visible()
                        page.get_by_role('button',name='Opportunities',exact=True).click()
                        assert page.locator('#odds-refresh-start').is_visible()
                        page.evaluate('()=>openTab("parlay")');page.locator('.lab-leg').wait_for()
                        done.set()
                        page.wait_for_function('()=>document.getElementById("odds-refresh-status").textContent.includes("Partly refreshed")')
                        page.wait_for_function('()=>document.querySelector(".slip-leg")?.textContent.includes("-120")')
                        assert page.locator('#lab-book').input_value()=='draftkings'
                        assert page.get_by_label('Search players',exact=True).input_value()=='Fixture'
                        assert page.locator('.slip-leg').count()==1
                        assert '4 credits' in page.locator('#odds-refresh-status').inner_text()
                        assert page.locator('#odds-refresh-start').is_disabled()
                        assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
                        page.screenshot(path=str(report/'phone.png'),full_page=False)
                        page.set_viewport_size({'width':1440,'height':1000})
                        page.screenshot(path=str(report/'desktop.png'),full_page=False)
                        assert not errors,errors
                        result=dict(status='passed',fixture_only=True,views_checked=len(CATALOG),
                            collection_calls=runs,checks=['explicit POST only','progress across tabs','single job',
                            'partial result and credits','auto-reload','filters and slip preserved','cooldown','phone layout'])
                        (report/'result.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
                        print(json.dumps(result),flush=True)
                    finally:browser.close()
            finally:
                done.set();server.should_exit=True;thread.join(20);engine.dispose()


if __name__=='__main__':main()

