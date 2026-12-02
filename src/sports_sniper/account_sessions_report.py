"""Read-only evaluation of the separate, registered account checking schedule."""
from collections import Counter
from contextlib import closing
from datetime import timedelta
import json

from sports_sniper import account_sessions as session, shortlist_store as parent_store
from sports_sniper.shortlist_report import evidence_value, interval
from sports_sniper.profit_audit import number, decimal, calibration, average, total
from nfl_pipeline.integrity import atomic_json

ARMS = ('consensus', 'blend25', 'logistic005')


def exact_close(d, close):
    o = d['payload']['offer']; p = number((close or {}).get('probability_over'))
    at = session.stamp((close or {}).get('observed_at'))
    return close if (close and close.get('method') == 'observed_exact' and close.get('estimated') is False
        and close.get('line') == o['line'] and p is not None and 0 <= p <= 1 and at
        and session.stamp(d['captured_at']) < at < session.stamp(o['commence_time'])) else None


def verified_result(result):
    return result if (result and result.get('status') in ('won','lost')
        and result.get('participation') == 'verified_played' and number(result.get('actual')) is not None) else None


def validate_check(r, entry):
    """Revalidate first observation, including persisted row clocks, without editing it."""
    if not entry: return None
    p = dict(entry['payload']); saved = r['payload']; d = saved['parent_decision']; o = d['payload']['offer']
    at, recorded, seen = map(session.stamp, (entry['checked_at'], entry['recorded_at'], r['first_seen_at']))
    reasons = []
    if not at or not recorded or not seen or saved['late_discovery']:
        reasons.append('not_prospectively_queued')
    elif not (session.stamp(d['captured_at']) <= seen <= at < session.stamp(saved['deadline'])
              and 0 <= (recorded-at).total_seconds() <= session.SPEC['max_recording_delay_seconds']
              and recorded < session.stamp(o['commence_time'])):
        reasons.append('late_or_invalid_clock')
    if p.get('source') != session.SPEC['source'] or p.get('account_confirmed') is not True:
        reasons.append('not_an_account_observation')
    if p.get('status') == 'available' and (p.get('line') != o['line'] or decimal(p.get('price')) is None):
        reasons.append('invalid_exact_price')
    if p.get('status') == 'changed_line' and (number(p.get('line')) is None or p['line'] == o['line']):
        reasons.append('invalid_changed_line')
    p.update(timely=not reasons, audit_errors=reasons)
    return p


def bounds(values, games, days):
    return dict(game=interval(values, games), day=interval(values, days))


def positive(value):
    return all(value[k]['lower'] is not None and value[k]['lower'] > 0 for k in ('game','day'))


def build(offers, checks, closes, results, doc, now, *, missing_enrollments=0):
    first = {}
    for c in sorted(checks, key=lambda x:x['id']): first.setdefault((c['offer_id'],c['side']),c)
    observations = []
    for r in offers:
        saved = r['payload']; d = saved['parent_decision']; o = d['payload']['offer']
        if r['registration'] != doc['sha256'] or saved['parent_payload_sha256'] != session.digest(d):
            raise ValueError('Session evidence identity or parent digest changed')
        checks_by_side = {s:validate_check(r,first.get((r['id'],s))) for s in session.selected_sides(d)}
        close = exact_close(d, closes.get(d['id'])); result = verified_result(results.get(d['id']))
        vals = {a:evidence_value(d,a,checks_by_side.get(d['payload']['arms'][a].get('side')),result,close) for a in ARMS}
        observations.append(dict(row=r,decision=d,checks=checks_by_side,close=close,result=result,values=vals,
            check_due=now >= session.stamp(saved['deadline']),
            close_due=now >= session.stamp(o['commence_time'])+timedelta(minutes=15),
            day=saved['session']['local_day']))
    elapsed = max(0, (now-session.stamp(doc['registered_at'])).total_seconds()/86400)
    # Only complete local calendar days enter the opportunity pace; omit the partial registration day.
    first_full_day = session.stamp(doc['registered_at']).astimezone(session.DENVER).date()+timedelta(days=1)
    today = now.astimezone(session.DENVER).date()
    full_days = max(0,(today-first_full_day).days)
    groups = []
    for market in session.SPEC['markets']:
        population = [x for x in observations if x['decision']['market'] == market]
        for arm in ARMS:
            selected = [x for x in population if x['decision']['payload']['arms'][arm]['selected']]
            due = [x for x in selected if x['check_due']]
            completed = [x for x in selected if x['close_due']]
            known = [x for x in due if x['values'][arm]['known']]
            available = [x for x in known if (x['checks'].get(x['decision']['payload']['arms'][arm]['side']) or {}).get('status') == 'available']
            paired = [x for x in completed if x in available and x['close']]
            exact = sum(x['close'] is not None for x in completed)
            retained = sum(x['values'][arm]['executed'] for x in due)
            outcomes = []; selected_outcomes = []; brier_delta = []; brier_games = []; brier_days = []
            # All arms' probability errors use the same offer population with all three predictions and a verified label.
            for x in population:
                aa = x['decision']['payload']['arms']
                if not x['result'] or any(number(aa[a].get('probability_over')) is None for a in ARMS): continue
                y = int(x['result']['status']=='won'); p = aa[arm]['probability_over']; base = aa['consensus']['probability_over']
                v = dict(event_id=x['decision']['event_id'],probability=p,outcome=y)
                outcomes.append(v)
                if aa[arm]['selected']: selected_outcomes.append(v)
                brier_delta.append((p-y)**2-(base-y)**2); brier_games.append(v['event_id']); brier_days.append(x['day'])
            paper = []; paired_original = []; paired_checked = []; checked = []; close_ev = []; games = []; days = []
            worse = 0; checked_ev = []
            for x in completed:
                d=x['decision']; a=d['payload']['arms'][arm]; o=d['payload']['offer']; v=x['values'][arm]
                original=None
                if x['result']:
                    win=(x['result']['status']=='won') == (a['side']=='over')
                    original=o[a['side']+'_decimal']-1 if win else -1.0
                paper.append(original); checked.append(v['profit']); close_ev.append(v['close_ev'])
                games.append(d['event_id']); days.append(x['day'])
                if original is not None and v['profit'] is not None:
                    paired_original.append(original); paired_checked.append(v['profit'])
            for x in available:
                d=x['decision']; a=d['payload']['arms'][arm]; p=x['checks'][a['side']]
                dec=decimal(p['price']); worse+=dec<d['payload']['offer'][a['side']+'_decimal']
                checked_ev.append(a['probability']*dec-1)
            deltas=[]; delta_games=[]; delta_days=[]
            for x in population:
                if not x['close_due']: continue
                aa=x['decision']['payload']['arms']
                if not (aa[arm]['selected'] or aa['consensus']['selected']): continue
                v=x['values'][arm]['profit']; base=x['values']['consensus']['profit']
                deltas.append(v-base if v is not None and base is not None else None)
                delta_games.append(x['decision']['event_id']); delta_days.append(x['day'])
            profit_bounds=bounds(checked,games,days); close_bounds=bounds(close_ev,games,days)
            incremental=bounds(deltas,delta_games,delta_days); brier_bounds=bounds(brier_delta,brier_games,brier_days)
            rules=doc['config']['review_requirements']; n=len(due); nc=len(completed)
            check_coverage=len(known)/n if n else None; close_coverage=exact/nc if nc else None
            availability=retained/n if n else None; games_count=len({x['decision']['event_id'] for x in completed})
            gates=dict(days=elapsed>=rules['min_days'], games=games_count>=rules['min_games'],
                paired_checks=len(paired)>=rules['min_checked_exact_closes'],
                check_coverage=check_coverage is not None and check_coverage>=rules['min_check_coverage'],
                close_coverage=close_coverage is not None and close_coverage>=rules['min_exact_close_coverage'],
                retained_availability=availability is not None and availability>=rules['min_available_fraction'],
                profit_bounds=positive(profit_bounds),close_bounds=positive(close_bounds))
            if arm!='consensus':
                gates.update(incremental_profit=positive(incremental), probability_improvement=all(
                    brier_bounds[k]['upper'] is not None and brier_bounds[k]['upper']<0 for k in ('game','day')))
            pace_count=sum(str(first_full_day)<=x['day']<str(today) for x in selected)
            pace=pace_count/full_days*30 if full_days else None
            groups.append(dict(sport='nba',book='fanduel',market=market,arm=arm,offers=len(population),selected=len(selected),
                due=n,selected_completed=nc,games=games_count,known=len(known),unknown=n-len(known),
                available=len(available),worse_prices=worse,retained=retained,
                statuses=dict(Counter((x['checks'].get(x['decision']['payload']['arms'][arm]['side']) or {}).get('status','missing') for x in due)),
                exact_closes=exact,checked_prices_with_exact_closes=len(paired),check_coverage=check_coverage,
                exact_close_coverage=close_coverage,retained_fraction=availability,
                original_paper_profit=total(paper),original_paper_settled=sum(p is not None for p in paper),
                checked_paper_profit=total(checked),checked_known_outcomes=sum(p is not None for p in checked),
                paired_original_profit=total(paired_original),paired_checked_profit=total(paired_checked),
                paired_profit_change=total([b-a for a,b in zip(paired_original,paired_checked)]),
                opportunity_profit=profit_bounds,close_ev=close_bounds,incremental_profit=incremental,
                paired_comparison_unknown=sum(v is None for v in deltas),calibration=calibration(outcomes),
                selected_calibration=calibration(selected_outcomes),brier_difference=brier_bounds,
                mean_model_ev_at_available_price=average(checked_ev),gates=gates,
                review_status='eligible_for_human_review' if all(gates.values()) else 'collecting',betting_authorized=False,
                economics=dict(complete_calendar_days=full_days,selected_in_complete_days=pace_count,monthly_opportunities=pace,
                    hypothetical_three_percent_gross=None if pace is None else pace*.03,
                    hypothetical_three_percent_net=None if pace is None else pace*.03-session.SPEC['monthly_cost'],
                    measured_monthly_net_profit=None,
                    note='3% is an unverified scenario assuming all offers available, not a measured edge. Alternatives overlap; do not add them.')))
    detail=[]
    for x in observations:
        r=x['row']; d=x['decision']; o=d['payload']['offer']
        for side in session.selected_sides(d):
            c=first.get((r['id'],side)); p=x['checks'].get(side)
            detail.append(dict(offer_id=r['id'],decision_id=d['id'],session_id=r['session_id'],market=d['market'],player=o['player'],
                side=side,line=o['line'],original_decimal=o[side+'_decimal'],captured_at=d['captured_at'],
                quote_collected_at=o.get('observed_at'),book_quote_updated_at=o.get('book_updated_at'),
                reference_quote_updated_at=o.get('reference_updated_at'),queue_first_seen_at=r['first_seen_at'],
                alert_delivery_at=None,deadline=r['payload']['deadline'],late_discovery=r['payload']['late_discovery'],
                check_due=x['check_due'],checked_at=(c or {}).get('checked_at'),recorded_at=(c or {}).get('recorded_at'),
                check=p,exact_close=x['close'],result=x['result']))
    return dict(status='collecting',built_at=now.isoformat(),experiment=session.NAME,registration_sha256=doc['sha256'],
        registered_at=doc['registered_at'],elapsed_days=elapsed,offers=len(offers),groups=groups,records=detail,
        missing_enrollments=missing_enrollments,next_sessions=session.next_sessions(now),
        monthly_operating_cost=session.SPEC['monthly_cost'],actual_wager_profit=None,actual_net_profit=None,betting_authorized=False,
        original_trial_modified=False,notes=[
            'Separate account-session cohort. No records are written to the original five-minute ledger.',
            'Each arm and market is evaluated separately. Same-side checks are shared, not independent observations.',
            'Missing or invalid checks remain unknown. Known unavailable or below-threshold prices are zero opportunities.',
            'Paper profits apply $1 stakes. Actual wagers and paid invoices have not been reconciled.',
            'Game and day uncertainty bounds retain the six-comparison adjustment. Counts only permit review.',
            'The $30 monthly charge applies once to the operation. Historical quotes do not prove account availability.'])


def run(now=None):
    now=now or session.utcnow(); doc=session.active()
    with closing(parent_store.connect(readonly=True)) as p:
        p.execute('BEGIN')
        parents=parent_store.rows(p,'SELECT * FROM decisions WHERE registration=? ORDER BY id',(doc['config']['parent_sha256'],))
        closes={r['decision_id']:r['payload'] for r in parent_store.rows(p,'SELECT * FROM closes')}
        results={r['decision_id']:r['payload'] for r in parent_store.rows(p,'SELECT * FROM results')}
    saved=[]; checks=[]; requests=[]
    if (session.FOLDER/'sessions.db').exists():
        with closing(session.connect(readonly=True)) as c:
            c.execute('BEGIN')
            saved=session.rows(c,'SELECT * FROM offers WHERE registration=?',(doc['sha256'],))
            checks=session.rows(c,'SELECT * FROM checks ORDER BY id')
            requests=session.rows(c,'SELECT * FROM queue_requests ORDER BY id')
    expected={r['id']:r for r in session.eligible_offers(parents,doc,now,discovered=False)}
    missing=len(expected.keys()-{r['id'] for r in saved})
    for r in saved:
        if r['id'] not in expected or r['payload']['parent_decision'] != expected[r['id']]['payload']['parent_decision']:
            raise ValueError('Session offer no longer matches the frozen parent population')
        expected[r['id']]=r
    report=build(list(expected.values()),checks,closes,results,doc,now,missing_enrollments=missing)
    report['queue_requests']=requests
    atomic_json(session.REPORT,report)
    lines=['# Scheduled FanDuel account checks','',f"Registered {doc['registered_at']}. Updated {now.isoformat()}.",
        'Daily Denver time: 4:15–4:45 PM and 6:15–6:45 PM. First 20 minutes enroll offers; check within 10 minutes.',
        '', '| Market | Arm | Due | Known | Unknown | Exact closes | Checked + close | Paper profit | Checked profit |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for g in report['groups']:
        lines.append(f"| {g['market']} | {g['arm']} | {g['due']} | {g['known']} | {g['unknown']} | {g['exact_closes']} | {g['checked_prices_with_exact_closes']} | {g['original_paper_profit']} | {g['checked_paper_profit']} |")
    lines+=['',*['- '+n for n in report['notes']]]
    session.REPORT.with_suffix('.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return report


if __name__=='__main__':
    r=run(); print(json.dumps({k:r[k] for k in ('status','built_at','offers','missing_enrollments')}))
