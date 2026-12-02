"""Evidence and review for the frozen shortlist. Counts never authorize a wager."""
from __future__ import annotations

from collections import Counter
from datetime import timedelta
import json
import math

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from sports_sniper import shortlist_store as store, shortlist_score as score
from sports_sniper.config import ROOT

REPORT=ROOT/"reports/shortlist_trial_latest.json"


def interval(values, groups):
    pairs=[(float(v),g) for v,g in zip(values,groups) if v is not None and math.isfinite(float(v))]
    if not pairs: return dict(n=0,games=0,mean=None,lower=None,upper=None)
    x=pd.DataFrame(pairs,columns=["value","game"])
    mean=float(x.value.mean()); n=len(x); g=x.game.nunique()
    out=dict(n=n,games=int(g),mean=mean,lower=None,upper=None)
    if g>=20:
        sums=(x.value-mean).groupby(x.game).sum()
        se=float(np.sqrt(g/(g-1)*np.square(sums).sum())/n)
        # Three arms across two markets: simultaneous six-comparison bound.
        width=float(student_t.ppf(1-0.05/(2*6),g-1))*se
        out.update(lower=mean-width,upper=mean+width)
    return out


def evidence_value(decision, arm, check, result, close):
    a=decision["payload"]["arms"][arm]; offer=decision["payload"]["offer"]
    if not a["selected"]:
        return dict(profit=0.0,close_ev=0.0,executed=False,known=True,reason="not_selected") if a.get("probability_over") is not None else dict(profit=None,close_ev=None,executed=False,known=False,reason="missing_probability")
    if not check or not check.get("timely"):
        return dict(profit=None,close_ev=None,executed=False,known=False,reason="missing_or_late_check")
    status=check.get("status")
    if status in ("disappeared","not_listed","suspended","changed_line"):
        return dict(profit=0.0,close_ev=0.0,executed=False,known=True,reason=status)
    if status!="available" or check.get("line")!=offer["line"] or check.get("price") is None:
        return dict(profit=None,close_ev=None,executed=False,known=False,reason="unknown_check")
    price=float(check["price"])
    if not math.isfinite(price) or abs(price)<100:
        return dict(profit=None,close_ev=None,executed=False,known=False,reason="invalid_price")
    decimal=1+(price/100 if price>0 else 100/-price)
    if a["probability"]*decimal-1<score.RULES["min_ev"]:
        return dict(profit=0.0,close_ev=0.0,executed=False,known=True,reason="price_no_longer_qualifies")
    profit=None
    if result and result.get("status") in ("won","lost"):
        win=(result["status"]=="won")== (a["side"]=="over")
        profit=decimal-1 if win else -1.0
    p=close.get("probability_over") if close else None
    cv=None if p is None else (p if a["side"]=="over" else 1-p)*decimal-1
    return dict(profit=profit,close_ev=cv,executed=True,known=True,reason="available",decimal=decimal)


def finalize(conn,doc,settings,now):
    from sports_sniper import shortlist as live, tournament_data as data
    from sports_sniper.providers import results, saved_quotes
    import psycopg2
    decisions=store.rows(conn,"SELECT * FROM decisions WHERE registration=?",(doc["sha256"],))
    closed={r[0] for r in conn.execute("SELECT decision_id FROM closes")}
    graded={r[0] for r in conn.execute("SELECT decision_id FROM results")}
    due=[d for d in decisions if live.stamp(d["payload"]["offer"]["commence_time"])+timedelta(minutes=15)<=now and d["id"] not in closed]
    if due:
        since=min(live.stamp(d["payload"]["offer"]["observed_at"]) for d in due)
        prices=live.load_prices(settings,since,events=sorted({d["event_id"] for d in due}))
        evidence={}
        if not prices.empty:
            cuts=data.native_cutoffs(prices,settings.results_dsn)
            frame,_=data.build_offers(prices,settings.model_copy(update={"bet_books":["fanduel"]}),cuts)
            if not frame.empty:
                evidence={(r.event_id,r.player_key,r.market,float(r.line)):r for r in frame.itertuples()}
        for d in due:
            o=d["payload"]["offer"]
            row=evidence.get((d["event_id"],d["player_key"],d["market"],float(o["line"])))
            valid=row is not None and pd.notna(row.close_probability) and live.stamp(d["captured_at"])<live.stamp(row.close_observed_at)<live.stamp(o["commence_time"])
            value=dict(method="observed_exact" if valid else "missing",probability_over=float(row.close_probability) if valid else None,
                       observed_at=row.close_observed_at if valid else None,line=o["line"],estimated=False)
            store.append_final(conn,"closes",d["id"],now,value)
    pending=[d for d in decisions if d["id"] not in graded and live.stamp(d["payload"]["offer"]["commence_time"])<now]
    if not pending: return
    games={}
    for d in pending:
        o=d["payload"]["offer"]; away,home=o["event_name"].split(" @ ",1)
        games[d["event_id"]]=results.Game("nba",d["event_id"],home,away,live.stamp(o["commence_time"]).to_pydatetime())
    finals=results.load(settings.results_dsn,list(games.values()))
    pg=psycopg2.connect(settings.results_dsn or saved_quotes.default_dsn(),options="-c timezone=UTC -c statement_timeout=20000")
    pg.set_session(readonly=True)
    try:
        with pg.cursor() as cur:
            for d in pending:
                official=finals.get(d["event_id"])
                if not official or not official.complete: continue
                o=d["payload"]["offer"]; f=o["forecast"]
                cur.execute("SELECT minutes,pts,ast FROM nbaprops.player_games WHERE game_id=%s AND player_id=%s",(f["game_id"],f["player_id"]))
                rows=cur.fetchall()
                if len(rows)!=1 or rows[0][0] is None or float(rows[0][0])<=0: continue
                actual=rows[0][1 if d["market"]=="player_points" else 2]
                if actual is None or not math.isfinite(float(actual)): continue
                store.append_final(conn,"results",d["id"],now,dict(status="won" if float(actual)>o["line"] else "lost",
                    actual=float(actual),participation="verified_played",source="nbaprops.player_games_complete_game"))
    finally: pg.close()


def build(conn,doc,now):
    from sports_sniper.shortlist import stamp
    decisions=store.rows(conn,"SELECT * FROM decisions WHERE registration=? ORDER BY id",(doc["sha256"],))
    closes={r["decision_id"]:r["payload"] for r in store.rows(conn,"SELECT * FROM closes")}
    results={r["decision_id"]:r["payload"] for r in store.rows(conn,"SELECT * FROM results")}
    public={}
    for r in store.rows(conn,"SELECT a.decision_id,a.side,o.payload FROM attempts a LEFT JOIN observations o ON a.id=o.attempt_id"):
        public[(r["decision_id"],r["side"])]=r["payload"] or dict(status="unknown",reason="attempt_incomplete",timely=False)
    account={}
    for r in store.rows(conn,"SELECT * FROM account_checks ORDER BY id"):
        account.setdefault((r["decision_id"],r["side"]),r["payload"])
    groups=[]
    for market in score.MARKETS:
        group=[d for d in decisions if d["market"]==market]
        elapsed=(now-stamp(group[0]["captured_at"])).total_seconds()/86400 if group else 0.0
        completed=[d for d in group if stamp(d["payload"]["offer"]["commence_time"])<now]
        arms=[]
        for arm in score.ARMS:
            selected=[d for d in completed if d["payload"]["arms"][arm]["selected"]]
            paper=[]; brier=[]; brier_delta=[]; brier_games=[]
            for d in completed:
                a=d["payload"]["arms"][arm]; r=results.get(d["id"]); o=d["payload"]["offer"]
                if r and a.get("probability_over") is not None:
                    error=(a["probability_over"]-int(r["status"]=="won"))**2
                    brier.append(error); brier_games.append(d["event_id"])
                    brier_delta.append(error-(d["payload"]["arms"]["consensus"]["probability_over"]-int(r["status"]=="won"))**2)
                if r and a["selected"]:
                    win=(r["status"]=="won")== (a["side"]=="over")
                    paper.append((o[f"{a['side']}_decimal"]-1 if win else -1,d["event_id"],win))
            row=dict(arm=arm,selected=len(selected),upcoming_selected=sum(d["payload"]["arms"][arm]["selected"] for d in group if stamp(d["payload"]["offer"]["commence_time"])>=now),
                     pending=sum(d["id"] not in results for d in selected),
                     probability_rows=len(brier),brier=float(np.mean(brier)) if brier else None,
                     brier_difference_vs_consensus=interval(brier_delta,brier_games),
                     paper_wins=sum(p[2] for p in paper),paper_losses=sum(not p[2] for p in paper),
                     paper_profit=sum(p[0] for p in paper),paper_roi=interval([p[0] for p in paper],[p[1] for p in paper]),
                     exact_closes=sum(closes.get(d["id"],{}).get("method")=="observed_exact" for d in selected),
                     execution={})
            for source,checks in (("public_feed",public),("account",account)):
                statuses=Counter(); profits=[]; close_values=[]; games=[]; retained=0; paired_exact=0; worse=0; timely=0
                for d in selected:
                    a=d["payload"]["arms"][arm]; check=checks.get((d["id"],a["side"]))
                    status=check.get("status","unknown") if check else "not_checked"
                    statuses[status]+=1
                    if check and check.get("timely"):
                        timely+=1
                        if status=="available" and check.get("price") is not None and check.get("line")==d["payload"]["offer"]["line"]:
                            price=check["price"];decimal=1+(price/100 if price>0 else 100/-price)
                            worse+=decimal<d["payload"]["offer"][f"{a['side']}_decimal"]
                            paired_exact+=closes.get(d["id"],{}).get("method")=="observed_exact"
                    v=evidence_value(d,arm,check,results.get(d["id"]),closes.get(d["id"]))
                    profits.append(v["profit"]);close_values.append(v["close_ev"]);games.append(d["event_id"]);retained+=v["executed"]
                deltas=[];delta_games=[]
                for d in completed:
                    aa=d["payload"]["arms"]
                    if not (aa[arm]["selected"] or aa["consensus"]["selected"]): continue
                    one=evidence_value(d,arm,checks.get((d["id"],aa[arm].get("side"))),results.get(d["id"]),closes.get(d["id"]))
                    control=evidence_value(d,"consensus",checks.get((d["id"],aa["consensus"].get("side"))),results.get(d["id"]),closes.get(d["id"]))
                    deltas.append(one["profit"]-control["profit"] if one["profit"] is not None and control["profit"] is not None else None)
                    delta_games.append(d["event_id"])
                row["execution"][source]=dict(statuses=dict(statuses),timely_checks=timely,worse_prices=int(worse),
                    retained_at_checked_price=int(retained),checked_prices_with_exact_closes=int(paired_exact),
                    opportunity_profit=interval(profits,games),close_ev=interval(close_values,games),
                    incremental_profit_vs_consensus=interval(deltas,delta_games))
            account_ev=row["execution"]["account"]; n=len(selected); rules=doc["rules"]
            sufficient=(elapsed>=rules["min_days"] and len({d["event_id"] for d in selected})>=rules["min_games"]
                and account_ev["checked_prices_with_exact_closes"]>=rules["min_checked_exact_closes"]
                and n>0 and row["exact_closes"]/n>=rules["min_exact_close_coverage"] and account_ev["timely_checks"]/n>=rules["min_check_coverage"]
                and account_ev["retained_at_checked_price"]/n>=rules["min_available_fraction"])
            positive=lambda x:x.get("lower") is not None and x["lower"]>0
            supported=positive(account_ev["close_ev"]) and positive(account_ev["opportunity_profit"])
            if arm!="consensus":
                supported=supported and positive(account_ev["incremental_profit_vs_consensus"]) and row["brier_difference_vs_consensus"]["upper"] is not None and row["brier_difference_vs_consensus"]["upper"]<0
            row.update(review_status="eligible_for_human_review" if sufficient and supported else "collecting",betting_authorized=False)
            arms.append(row)
        missing=Counter(d["payload"]["offer"].get("forecast",{}).get("probability_missing_reason") or "unexplained_missing"
                        for d in group if d["payload"]["offer"].get("model_probability") is None)
        groups.append(dict(sport="nba",book="fanduel",market=market,player_games=len(group),elapsed_days=elapsed,arms=arms,missing_model_inputs=dict(missing)))
    active=[]
    for d in decisions:
        o=d["payload"]["offer"]
        if stamp(o["commence_time"])<=now or (now-stamp(d["captured_at"])).total_seconds()>300: continue
        for side in sorted({a["side"] for a in d["payload"]["arms"].values() if a["selected"]}):
            active.append(dict(decision_id=d["id"],side=side,player=o["player"],market=o["market"],line=o["line"],
                               decimal=o[f"{side}_decimal"],captured_at=d["captured_at"],event=o["event_name"],link=o.get("links",{}).get(side)))
    return dict(built_at=now,experiment=doc["name"],registration_sha256=doc["sha256"],registered_at=doc["registered_at"],
                captured=len(decisions),groups=groups,active_checks=active,betting_authorized=False,actual_net_profit=None,
                monthly_cost=30,source="frozen prospective decisions only; first checks retained")


def markdown(report):
    lines=["# Frozen FanDuel NBA shortlist", "",f"Registered {report['registered_at']}. Updated {report['built_at']}.",
           "Paper research only. Three fixed arms: consensus, 75/25 market/model blend, and C=0.05 logistic model. Each uses 4% EV.",
           "", "| Market | Arm | Player-games | Selected completed | W–L | Paper profit | Exact closes | Account checks + exact closes | Review |",
           "|---|---|---:|---:|---|---:|---:|---:|---|"]
    for g in report["groups"]:
        for a in g["arms"]:
            lines.append(f"| {g['market']} | {a['arm']} | {g['player_games']} | {a['selected']} | {a['paper_wins']}–{a['paper_losses']} | ${a['paper_profit']:+.2f} | {a['exact_closes']} | {a['execution']['account']['checked_prices_with_exact_closes']} | {a['review_status']} |")
    lines += ["", "- Only observations captured after registration enter this ledger. No historical backfill or later replacement of decisions.",
              "- Paper returns at original quotes are separate from results at checked prices. Public-feed observations cannot establish account availability.",
              "- At checking time, the same side must still clear 4% EV at the actual price; otherwise its opportunity return is zero. Unknown/late checks stay unknown.",
              "- First account checks are primary; later corrections remain in the ledger. Missing results/participation stay pending. Missing exact closes remain missing.",
              "- Review requires 21 days, 20 games and 50 checked prices paired with exact closes per market/arm, 90% close/check coverage, 80% retained availability, and positive game-clustered uncertainty bounds. Challengers also need better paired probability and checked-price results than consensus.",
              "- Model coefficients and selection rules are frozen. Daily upstream stat forecasts follow the pinned recipe; their inputs and current fit digests are saved. A source mismatch pauses collection.",
              "- Review never authorizes wagering. The $30 monthly cost applies once to the operation; actual net profit is unknown.", ""]
    return "\n".join(lines)


def refresh(conn,doc,settings,now=None):
    from sports_sniper.shortlist import now_utc
    now=now or now_utc()
    finalize(conn,doc,settings,now)
    report=build(conn,doc,now)
    REPORT.parent.mkdir(parents=True,exist_ok=True)
    temporary=REPORT.with_suffix(".json.tmp")
    temporary.write_text(store.encode(report),encoding="utf-8");temporary.replace(REPORT)
    REPORT.with_suffix(".md").write_text(markdown(report),encoding="utf-8")
    return dict(status="ok",captured=report["captured"],active_checks=len(report["active_checks"]),report=str(REPORT))
