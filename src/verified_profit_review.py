"""Economics at user-verified account prices. No model fitting or wager authorization."""
from datetime import datetime, timezone
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
REPORT=ROOT/'reports/verified_profit_review_latest.json'


def stamp(value):
    try:
        at=datetime.fromisoformat(str(value).replace('Z','+00:00'))
        return at.astimezone(timezone.utc) if at.tzinfo else None
    except (ValueError,TypeError): return None


def build(source,health,now):
    built=stamp(source.get('built_at')); began=stamp(source.get('registered_at')); receipt=stamp(health.get('built_at'))
    fresh=bool(built and 0 <= (now-built).total_seconds() <= 3600)
    runtime_ok=bool(health.get('status')=='ok' and receipt and 0 <= (now-receipt).total_seconds() <= 3600)
    days=max(0,(built-began).total_seconds()/86400) if built and began else None
    cost=source.get('monthly_operating_cost',30)
    allocation=days*cost/30 if days is not None else None
    groups=[]
    for g in source.get('groups',[]):
        n=g['selected_completed']; resolved=g['checked_known_outcomes']; gross=g['checked_paper_profit']
        incomplete=max(0,n-resolved)
        full=bool(n and resolved==n and gross is not None)
        pace=g['economics']['monthly_opportunities']
        roi=g['opportunity_profit']['game']['mean']
        lower=[g['opportunity_profit'][k]['lower'] for k in ('game','day')]
        conservative=min(lower) if all(v is not None for v in lower) else None
        projected=pace*roi-cost if full and pace is not None and roi is not None else None
        # A pessimistic sensitivity calculation lets old missing checks remain
        # visible without forcing a fresh trial. It is not an imputed result or
        # a confidence interval for the unobserved prices.
        sensitivity=(resolved*conservative-incomplete)/n if n and conservative is not None else None
        lower_net=pace*sensitivity-cost if pace is not None and sensitivity is not None else None
        blockers=[]
        if not fresh: blockers.append('account_report_stale_or_missing')
        if not runtime_ok: blockers.append('runtime_not_currently_verified')
        if not n: blockers.append('no_completed_selected_offers')
        if incomplete: blockers.append('unknown_execution_or_unsettled_outcomes')
        if g['review_status']!='eligible_for_human_review': blockers.append('frozen_evidence_requirements_not_met')
        if lower_net is None or lower_net<=0: blockers.append('positive_cost_adjusted_bound_not_established')
        status='eligible_for_economics_review' if not blockers else 'not_established'
        if blockers==['unknown_execution_or_unsettled_outcomes']:
            status='eligible_for_missing_data_review'
        groups.append(dict(market=g['market'],book=g['book'],sport=g['sport'],arm=g['arm'],
            selected_completed=n,known_checked_outcomes=resolved,unknown_or_unsettled=incomplete,
            due_checks=g['due'],unknown_checks=g['unknown'],worse_prices=g['worse_prices'],
            checked_prices_with_exact_closes=g['checked_prices_with_exact_closes'],
            check_coverage=g['check_coverage'],exact_close_coverage=g['exact_close_coverage'],
            original_paper_profit=g['original_paper_profit'],observed_subset_profit=gross,
            original_profit_on_same_subset=g['paired_original_profit'],
            estimated_period_cost=allocation,
            observed_subset_net_after_full_cost=gross-allocation if gross is not None and allocation is not None else None,
            worst_case_completed_net=(gross or 0)-incomplete-allocation if n and allocation is not None else None,
            full_cohort_simulated_net=gross-allocation if full and allocation is not None else None,
            monthly_opportunities=pace,break_even_roi_at_one_dollar=cost/pace if pace and pace>0 else None,
            conditional_monthly_simulated_net=projected,conditional_monthly_net_lower_bound=lower_net,
            review_status=status,blockers=blockers,
            betting_authorized=False))
    return dict(status='collecting' if fresh and runtime_ok else 'blocked',built_at=now.isoformat(),
        source_built_at=source.get('built_at'),registration=source.get('registration_sha256'),
        cohort='scheduled_account_checks',registered_at=source.get('registered_at'),
        report_fresh=fresh,runtime_verified=runtime_ok,elapsed_period_days=days,
        monthly_cost=cost,groups=groups,actual_profit=None,actual_net_profit=None,betting_authorized=False,
        notes=[
            'Only attested account checks enter this report. Public feeds are excluded from execution evidence.',
            'Unknown checks are never zero-profit trades. Full-cohort net stays unknown if any completed outcome is unresolved.',
            'Observed-subset profit is not full-strategy profit. Original profit on that same subset provides a fair price comparison.',
            'Worst-case completed net assumes a $1 loss for each unresolved selected offer as a sensitivity bound, not a recorded outcome. It does not establish future expected returns.',
            'Cost allocation is elapsed days × $30 / 30, a planning allocation of the user-reported subscription, not a paid invoice.',
            'Each row is an alternative strategy charged the full operating cost. Overlapping arms/markets must not be summed.',
            'Monthly projections extrapolate measured complete-calendar-day opportunity pace; they are conditional, not income forecasts.',
            'Monthly sensitivity uses the lower game/day bound for known outcomes and a $1 loss for each unknown. It is not a confidence interval for missing prices. A positive sensitivity result with missing data only permits manual review.',
            'Actual wagers and invoices are not inferred from paper checks. No bankroll or stake increase is authorized.'])


def read(path):
    try:return json.loads(path.read_text(encoding='utf-8'))
    except (OSError,ValueError):return {}


def run(now=None):
    now=now or datetime.now(timezone.utc)
    source=read(ROOT/'reports/account_price_sessions_latest.json')
    health=read(ROOT/'reports/shortlist_runtime_health_latest.json')
    registered=read(ROOT/'data/sports_account_sessions/registrations/fanduel-nba-account-sessions-v1/registration.json')
    if not registered or source.get('registration_sha256')!=registered.get('sha256'):
        health=dict(health,status='paused',reason='account_report_registration_mismatch')
    result=build(source,health,now)
    from nfl_pipeline.integrity import atomic_json
    atomic_json(REPORT,result)
    lines=['# Verified-price profit after costs','',f"Updated {result['built_at']}; status {result['status']}.",
        'Actual net profit: unknown. Paper research only.', '',
        '| Market | Arm | Completed | Known checked outcomes | Unknown/pending | Checked subset profit | Estimated cost | Full-cohort simulated net |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    fmt=lambda x:'Unknown' if x is None else f'${x:+.2f}'
    for g in result['groups']:
        lines.append(f"| {g['market']} | {g['arm']} | {g['selected_completed']} | {g['known_checked_outcomes']} | {g['unknown_or_unsettled']} | {fmt(g['observed_subset_profit'])} | {fmt(g['estimated_period_cost'])} | {fmt(g['full_cohort_simulated_net'])} |")
    lines+=['',*['- '+note for note in result['notes']]]
    REPORT.with_suffix('.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return result


if __name__=='__main__':
    r=run(); print(json.dumps({k:r[k] for k in ('status','built_at','report_fresh','runtime_verified')}))
