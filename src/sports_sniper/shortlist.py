"""Frozen shortlist capture, first public observations and account price checks.

python -m sports_sniper.shortlist register | once | report | verify
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timedelta, timezone
import json
import hashlib
import math
from pathlib import Path
import time

import numpy as np
import pandas as pd
from sqlalchemy import select

from sports_sniper import db, tournament_data as data
from sports_sniper import shortlist_score as score, shortlist_store as store, shortlist_registration as registration
from sports_sniper.config import ROOT, get_settings
from sports_sniper.providers import results


def now_utc():
    return datetime.now(timezone.utc)


def stamp(value):
    value=pd.Timestamp(value)
    return value.tz_localize("UTC") if value.tzinfo is None else value.tz_convert("UTC")


def load_prices(settings, since, events=None):
    engine=data.readonly_engine(settings.database_url)
    query=select(db.PriceRow).join(db.Scan,db.PriceRow.scan_id==db.Scan.id).where(
        db.Scan.source!="sample",db.PriceRow.observed_at>=since,db.PriceRow.sport=="nba",db.PriceRow.market.in_(score.MARKETS))
    if events is not None:
        query=query.where(db.PriceRow.event_id.in_(events))
    try:
        with engine.connect() as conn:
            frame=pd.read_sql(query,conn)
        return db.utc(frame,["commence_time","observed_at","last_update"])
    finally:
        engine.dispose()


def forecast_record(row,stat):
    payload=dict(created_at=row[0],game_id=str(row[1]),player_id=str(row[2]),team=row[3],opponent=row[4],tip=row[5],
                 mean=float(row[6]),disp_a=float(row[7]),disp_b=float(row[8]),model_version=row[9],stat=stat)
    return hashlib.sha256(store.encode(payload).encode()).hexdigest(),payload


def warm_forecasts(ledger,settings,now):
    """Observe future forecast rows before a later offer, independently of source timestamps."""
    import psycopg2
    from sports_sniper.providers.saved_quotes import default_dsn
    pg=psycopg2.connect(settings.results_dsn or default_dsn(),options="-c timezone=UTC -c statement_timeout=20000")
    pg.set_session(readonly=True)
    try:
        with pg.cursor() as cur:
            cur.execute("""SELECT DISTINCT ON (game_id,player_id,stat)
                run_at_utc,game_id,player_id,team,opponent,tip_utc,mu,disp_a,disp_b,model_version,stat
                FROM nbaprops.projections WHERE tip_utc>%s AND tip_utc<=%s AND run_at_utc<=%s
                AND stat IN ('pts','ast') ORDER BY game_id,player_id,stat,run_at_utc DESC""",(now,now+timedelta(hours=24),now))
            rows=cur.fetchall()
        observed=now_utc()
        with ledger:
            for row in rows:
                digest,payload=forecast_record(row,row[10])
                ledger.execute("INSERT OR IGNORE INTO forecast_seen VALUES(?,?,?)",(digest,observed.isoformat(),store.encode(payload)))
        return len(rows)
    finally: pg.close()


def input_forecast(conn, offer, now, fit_hashes,ledger):
    """Identity and contemporaneous news checks; unknown is never an active status."""
    from nba_props import model
    away,home=offer["event_name"].split(" @ ",1)
    teams=[results.NBA_TEAMS.get(away),results.NBA_TEAMS.get(home)]
    day=stamp(offer["commence_time"]).tz_convert("America/New_York").date()
    stat={"player_points":"pts","player_assists":"ast"}[offer["market"]]
    name=model.match_name(offer["player"])
    with conn.cursor() as cur:
        cur.execute("""SELECT run_at_utc,game_id,player_id,team,opponent,tip_utc,mu,disp_a,disp_b,model_version
            FROM nbaprops.projections WHERE game_date=%s AND name_key=%s AND stat=%s
            AND run_at_utc<%s AND team=ANY(%s) AND opponent=ANY(%s) ORDER BY run_at_utc DESC""",
            (day,name,stat,offer["observed_at"],teams,teams))
        rows=[r for r in cur.fetchall() if abs((stamp(r[5])-stamp(offer["commence_time"])).total_seconds())<=900]
        if not rows or len({(str(r[1]),str(r[2])) for r in rows})!=1:
            return None,"player_game_identity_unverified"
        # Prefer the newest matching forecast that this experiment actually saw
        # before the quote. The source's run timestamp alone is insufficient.
        digests=[forecast_record(r,stat)[0] for r in rows]
        placeholders=",".join("?" for _ in digests)
        seen={d["fingerprint"]:stamp(d["first_seen"]) for d in store.rows(ledger,
            f"SELECT fingerprint,first_seen FROM forecast_seen WHERE first_seen<? AND fingerprint IN ({placeholders})",
            (stamp(offer["observed_at"]).isoformat(),*digests))}
        prior=[r for r in rows if forecast_record(r,stat)[0] in seen]
        r=prior[0] if prior else rows[0]
        if any(x!=r for x in rows if x[0]==r[0]):
            return None,"conflicting_forecasts"
        cur.execute("""SELECT roster_status,captured_at_utc FROM nbaprops.lineup_snapshots
            WHERE game_id=%s AND player_id=%s AND captured_at_utc<=%s ORDER BY captured_at_utc DESC LIMIT 1""",(r[1],r[2],now))
        lineup=cur.fetchone()
        cur.execute("""SELECT status,captured_at_utc FROM nbaprops.injury_snapshots WHERE name_key=%s AND team=%s
            AND captured_at_utc=(SELECT max(captured_at_utc) FROM nbaprops.injury_snapshots WHERE captured_at_utc<=%s)""",(name,r[3],now))
        injuries=cur.fetchall()
    if lineup and str(lineup[0]).lower() in ("inactive","out") or any(str(x[0]).lower()=="out" for x in injuries):
        return None,"known_nonparticipant"
    payload=dict(created_at=r[0],game_id=str(r[1]),player_id=str(r[2]),team=r[3],opponent=r[4],tip=r[5],
                 mean=float(r[6]),disp_a=float(r[7]),disp_b=float(r[8]),model_version=r[9],
                 lineup_status=lineup[0] if lineup else "unknown",injury_status=injuries[0][0] if injuries else "unknown")
    payload["experiment_first_seen"]=seen.get(forecast_record(r,stat)[0])
    path=ROOT/"src/nba_props/models"/f"fits_{day.isoformat()}.joblib"
    if str(path) not in fit_hashes:
        content=path.read_bytes() if path.exists() else None
        fit_hashes[str(path)]=hashlib.sha256(content).hexdigest() if content is not None else None
        if content is not None:
            folder=store.FOLDER/"input_fits";folder.mkdir(parents=True,exist_ok=True)
            target=folder/(fit_hashes[str(path)]+".joblib")
            if not target.exists():
                with target.open("xb") as stream:stream.write(content)
    payload["observed_daily_fit_sha256"]=fit_hashes[str(path)]
    reason=None
    if payload["experiment_first_seen"] is None:
        reason="forecast_not_observed_before_offer"
    elif r[9]!=score.RULES["forecast_version"]:
        reason="forecast_version_mismatch"
    elif (stamp(offer["observed_at"])-stamp(r[0])).total_seconds()>3600*score.RULES["max_forecast_age_hours"]:
        reason="forecast_too_old"
    elif payload["observed_daily_fit_sha256"] is None:
        reason="daily_fit_provenance_missing"
    probability=None if reason else float(model.p_over(np.array([payload["mean"]]),np.array([offer["line"]]),payload["disp_a"],payload["disp_b"])[0])
    payload["probability_over"]=probability
    payload["probability_missing_reason"]=reason
    return payload,None


def eligible(offer, doc, now):
    at,tip=stamp(offer["observed_at"]),stamp(offer["commence_time"])
    if at<stamp(doc["registered_at"]): return "before_registration"
    if not 0<=(stamp(now)-at).total_seconds()<=score.RULES["max_quote_age_seconds"]: return "stale_capture"
    low,high=score.RULES["selection_minutes_before_start"]
    if not low<=(tip-stamp(now)).total_seconds()/60<=high: return "outside_fixed_window"
    if any(not 0<=(stamp(now)-stamp(offer[k])).total_seconds()<=300 for k in ("book_updated_at","reference_updated_at")):
        return "stale_quote_update"
    return None


def capture(conn, doc, settings, *, clock=now_utc):
    import psycopg2
    from sports_sniper.providers.saved_quotes import default_dsn
    now=clock()
    prices=load_prices(settings,now-timedelta(minutes=5))
    if prices.empty: return dict(saved=0,reasons={"no_fresh_quotes":1})
    cuts=data.native_cutoffs(prices,settings.results_dsn)
    offers,excluded=data.build_offers(prices,settings.model_copy(update={"bet_books":["fanduel"]}),cuts)
    if offers.empty: return dict(saved=0,reasons=excluded)
    artifacts=json.loads((store.FOLDER/"artifacts.json").read_text(encoding="utf-8"))
    saved,counts,hashes=0,Counter(excluded),{}
    pg=psycopg2.connect(settings.results_dsn or default_dsn(),options="-c timezone=UTC -c statement_timeout=20000")
    pg.set_session(readonly=True)
    try:
        for offer in offers.sort_values(["observed_at","event_id","player_key","market","line"]).to_dict("records"):
            at=clock()
            reason=eligible(offer,doc,at)
            if reason: counts[reason]+=1; continue
            if conn.execute("SELECT 1 FROM decisions WHERE registration=? AND event_id=? AND player_key=? AND market=?",
                            (doc["sha256"],offer["event_id"],offer["player_key"],offer["market"])).fetchone(): continue
            forecast,reason=input_forecast(pg,offer,at,hashes,conn)
            if reason: counts[reason]+=1; continue
            # These columns are not allowed in a prospective decision even if a
            # later saved snapshot already happens to be present in the database.
            for key in list(offer):
                if key.startswith(("close_","delay_")): offer.pop(key)
            offer.update(model_probability=forecast["probability_over"],forecast=forecast,
                         minutes_to_start=(stamp(offer["commence_time"])-stamp(offer["observed_at"])).total_seconds()/60)
            links=prices[(prices.event_id==offer["event_id"]) & (prices.book=="fanduel") & (prices.market==offer["market"])
                         & (prices.player_key==offer["player_key"]) & (prices.line==offer["line"]) & (prices.observed_at==offer["observed_at"])]
            offer["links"]={r.side:r.link for r in links.itertuples() if r.link is not None and isinstance(r.link,str)}
            decision=score.decisions(offer,artifacts)
            captured=clock()
            if eligible(offer,doc,captured): counts["expired_during_capture"]+=1; continue
            saved+=int(store.append_decision(conn,doc["sha256"],offer,decision,captured) is not None)
    finally:
        pg.close()
    return dict(saved=saved,reasons=dict(counts))


class PassClient:
    """Reuse one contemporaneous page for all players; never retry failures for a better price."""
    def __init__(self, clock=now_utc):
        from nba_props import fanduel_live as legacy
        self.client=legacy.Client("co",clock=clock,folder=store.FOLDER/"receipts")
        self.clock=clock; self.cache={}; self.state="co"

    @property
    def calls(self): return self.client.calls

    def get(self,path,params):
        from nba_props import fanduel_live as legacy
        key=(path,json.dumps(params,sort_keys=True))
        if key not in self.cache:
            try:
                self.cache[key]=self.client.get(path,params)
            except legacy.FeedError as error:
                self.cache[key]=error
        found=self.cache[key]
        if isinstance(found,Exception): raise found
        reason=legacy.receipt_reason(found[1],self.clock())
        if reason: raise legacy.FeedError(reason,found[1])
        return found


def check_public(conn,doc,*,clock=now_utc,client=None):
    import automatic_price_checks as observer
    client=client or PassClient(clock)
    began=time.monotonic(); saved=0; stopped=False
    pending=store.rows(conn,"SELECT * FROM decisions WHERE registration=? ORDER BY id",(doc["sha256"],))
    for row in pending:
        offer=row["payload"]["offer"]
        sides=sorted({a["side"] for a in row["payload"]["arms"].values() if a["selected"]})
        for side in sides:
            attempted=clock()
            claim=store.claim(conn,row["id"],side,attempted)
            if claim is None: continue
            away,home=offer["event_name"].split(" @ ",1)
            alert=dict(sport="nba",market=offer["market"].removeprefix("player_"),player=offer["player"],
                       side=side,line=offer["line"],away_team=away,home_team=home,sent_at=row["captured_at"],
                       commence_time_utc=offer["commence_time"],native_tip=offer["commence_time"])
            if stopped or time.monotonic()-began>90 or client.calls>=16:
                value=dict(status="unknown",reason="public_check_budget_or_access_stop",timely=False)
            else:
                value=observer.finalize(alert,observer.observe(alert,client,clock=clock),clock())
            store.append_observation(conn,claim,clock(),value)
            saved+=1
            stopped=stopped or value.get("reason") in ("access_blocked","rate_limited")
    return dict(attempts=saved,requests=client.calls)


def account_check(decision_id,side,outcome,*,price=None,line=None,clock=now_utc,path=store.DB):
    if side not in ("over","under") or outcome not in ("available","disappeared","suspended","changed_line"):
        raise ValueError("Choose an explicit side and availability result")
    if outcome=="available" and (price is None or abs(int(price))<100 or int(price)!=price or line is None):
        raise ValueError("Available requires the exact displayed line and American odds")
    now=clock()
    conn=store.connect(path)
    try:
        found=store.rows(conn,"SELECT * FROM decisions WHERE id=?",(decision_id,))
        if not found: raise ValueError("Unknown shortlist decision")
        row=found[0];offer=row["payload"]["offer"]
        if stamp(now)<stamp(row["captured_at"]) or stamp(now)>=stamp(offer["commence_time"]):
            raise ValueError("Account checks must be recorded after capture and before the game")
        if not any(a["selected"] and a["side"]==side for a in row["payload"]["arms"].values()):
            raise ValueError("This side was not selected by the frozen shortlist")
        if outcome=="available" and float(line)!=float(offer["line"]): outcome="changed_line"
        payload=dict(status=outcome,price=price,line=line,source="user_account_observation",
                     timely=(stamp(now)-stamp(row["captured_at"])).total_seconds()<=300,wager_placed=False)
        with conn:
            conn.execute("INSERT INTO account_checks(decision_id,side,checked_at,recorded_at,payload) VALUES(?,?,?,?,?)",
                         (decision_id,side,now.isoformat(),now.isoformat(),store.encode(payload)))
        return payload
    finally: conn.close()


def _live_pass(settings=None):
    doc=registration.active()
    if doc is None: return dict(status="not_registered")
    settings=settings or get_settings()
    if settings.database_url!=doc["input_database"]: return dict(status="different_input_database")
    settings=settings.model_copy(update=doc["pricing"])
    conn=store.connect()
    try:
        # Serialize overlapping scheduled passes. A crashed process automatically
        # releases this OS file lock; immutable attempt claims prevent retries.
        import msvcrt
        lock_path=store.FOLDER/"pass.lock"
        with lock_path.open("a+b") as lock:
            lock.seek(0,2)
            if lock.tell()==0: lock.write(b"0"); lock.flush()
            lock.seek(0)
            try: msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
            except OSError: return dict(status="another_pass_running")
            try:
                warmed=warm_forecasts(conn,settings,now_utc())
                result=dict(status="ok",forecast_rows_observed=warmed,capture=capture(conn,doc,settings))
                result["public_checks"]=check_public(conn,doc)
                from sports_sniper import shortlist_report
                shortlist_report.refresh(conn,doc,settings)
                return result
            finally:
                lock.seek(0); msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1)
    finally: conn.close()


def live_pass(settings=None):
    health=ROOT/"reports/shortlist_health_latest.json"
    try:
        result=_live_pass(settings)
    except Exception as error:
        health.write_text(store.encode(dict(at=now_utc(),status="paused",reason=str(error),betting_authorized=False)),encoding="utf-8")
        raise
    health.write_text(store.encode(dict(at=now_utc(),**result,betting_authorized=False)),encoding="utf-8")
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("register","verify","once","report"))
    args=parser.parse_args()
    if args.command=="register": result=registration.register(); result={k:result[k] for k in ("name","registered_at","sha256")}
    elif args.command=="verify": result=dict(status="verified" if registration.active() else "not_registered")
    elif args.command=="once": result=live_pass()
    else:
        from sports_sniper import shortlist_report
        doc=registration.active()
        if doc is None: raise ValueError("No frozen shortlist registration")
        conn=store.connect()
        try: result=shortlist_report.refresh(conn,doc,get_settings().model_copy(update=doc["pricing"]))
        finally: conn.close()
    print(store.encode(result))


if __name__=="__main__": main()
