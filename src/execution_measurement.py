"""Read-only execution trace. Preserve frozen failures and never invent alert delivery."""
from collections import Counter
from datetime import datetime, timezone
from statistics import median
import json

from sports_sniper import shortlist_store as store, shortlist_registration as registration
from sports_sniper.profit_audit import stamp, seconds, number, audit_check, receipt_diagnostics
from sports_sniper.config import ROOT
from nfl_pipeline.integrity import atomic_json

REPORT = ROOT/'reports/execution_measurement_latest.json'


def classify(payload, timing, *, due):
    reason = str(payload.get('reason') or '')
    errors = timing.get('audit_errors', [])
    status = payload.get('status')
    labels = []
    if any(word in reason for word in ('stale', 'expired', 'slow_response')) or any('stale' in e or 'expired' in e for e in errors):
        labels.append('stale_or_expired_response')
    if 'conflict' in reason or 'ambiguous' in reason:
        labels.append('conflicting_quotes_or_identity')
    queue = timing.get('queue_seconds')
    if queue is not None and queue > 300:
        labels.append('late_check_start')
    if 'window_missed' in reason or (timing.get('check_delay_seconds') is not None and timing['check_delay_seconds'] > 300):
        labels.append('late_check_completion')
    if timing.get('recording_seconds') is not None and timing['recording_seconds'] > 300:
        labels.append('late_recording')
    if errors:
        labels.append('invalid_measurement')
    if not labels and payload.get('timely'):
        labels.append({'available': 'available', 'disappeared': 'observed_disappeared',
            'not_listed': 'observed_not_listed', 'suspended': 'observed_suspended',
            'changed_line': 'observed_line_changed'}.get(status, 'unknown_response'))
    if not labels:
        labels.append('missing_or_incomplete' if due else 'not_due')
    return labels


def summarize(rows):
    due = [r for r in rows if r['due']]
    known = [r for r in due if r['measurement_known']]
    def middle(key):
        vals = [r[key] for r in rows if r.get(key) is not None]
        return median(vals) if vals else None
    return dict(selected_sides=len(rows), due=len(due), known=len(known), unknown=len(due)-len(known),
        known_coverage=len(known)/len(due) if due else None,
        delivery_timestamps_known=sum(r['alert_delivery_at'] is not None for r in rows),
        failure_labels=dict(Counter(label for r in due for label in r['classification'])),
        median_capture_delay_seconds=middle('collection_to_decision_seconds'),
        median_queue_seconds=middle('queue_seconds'), median_check_seconds=middle('check_delay_seconds'),
        median_network_seconds=middle('network_seconds'), worse_prices=sum(r['worse_price'] for r in known))


def build(conn, doc, now):
    decisions = store.rows(conn, 'SELECT * FROM decisions WHERE registration=? ORDER BY id', (doc['sha256'],))
    attempts = store.rows(conn, '''SELECT a.*,o.recorded_at,o.payload FROM attempts a
        LEFT JOIN observations o ON o.attempt_id=a.id ORDER BY a.id''')
    public = {(r['decision_id'], r['side']): r for r in attempts}
    account = {}
    for r in store.rows(conn, 'SELECT * FROM account_checks ORDER BY id'):
        account.setdefault((r['decision_id'], r['side']), r)
    rows = []
    for d in decisions:
        o = d['payload']['offer']
        selected = d['payload']['arms']
        for side in sorted({v['side'] for v in selected.values() if v['selected']}):
            arms = sorted(k for k, v in selected.items() if v['selected'] and v['side'] == side)
            for channel, checks in [('public_feed', public), ('account', account)]:
                entry = checks.get((d['id'], side))
                p, timing = audit_check(d, selected[arms[0]], entry, channel)
                receipts = p.get('receipts', [])
                started = [stamp(r.get('requested_at')) for r in receipts if stamp(r.get('requested_at'))]
                finished = [stamp(r.get('received_at')) for r in receipts if stamp(r.get('received_at'))]
                due = (now-stamp(d['captured_at'])).total_seconds() >= 300
                labels = classify(p, timing, due=due)
                known = bool(p.get('timely') and not timing['audit_errors'] and p.get('status') in
                             ('available', 'not_listed', 'disappeared', 'suspended', 'changed_line'))
                price = number(p.get('price'))
                dec = 1+(price/100 if price > 0 else 100/-price) if price is not None and abs(price) >= 100 else None
                if p.get('status') == 'available' and (dec is None or p.get('line') != o['line']):
                    known = False
                    labels = [label for label in labels if label != 'available']
                    labels.append('invalid_exact_price')
                rows.append(dict(cohort=doc['name'], decision_id=d['id'], book='fanduel', sport='nba',
                    market=d['market'], player=o['player'], event_id=d['event_id'], side=side, line=o['line'], arms=arms,
                    channel=channel, book_quote_updated_at=o.get('book_updated_at'), reference_quote_updated_at=o.get('reference_updated_at'),
                    quote_collected_at=o.get('observed_at'), decision_ready_at=d['captured_at'],
                    alert_delivery_at=None, delivery_clock_status='not_recorded_for_shortlist',
                    observer_clock_origin='decision_ready_at; frozen observer sent_at is not a delivery receipt',
                    check_started_at=(entry or {}).get('attempted_at'), check_completed_at=timing['check_at'],
                    recorded_at=(entry or {}).get('recorded_at'),
                    book_update_to_collection_seconds=seconds(o.get('observed_at'), o.get('book_updated_at')),
                    reference_update_to_collection_seconds=seconds(o.get('observed_at'), o.get('reference_updated_at')),
                    collection_to_decision_seconds=seconds(d['captured_at'], o.get('observed_at')),
                    network_seconds=(max(finished)-min(started)).total_seconds() if started and finished else None,
                    original_decimal=o[f'{side}_decimal'], checked_decimal=dec,
                    worse_price=bool(known and dec is not None and dec < o[f'{side}_decimal']),
                    due=due, measurement_known=known, raw_status=p.get('status'), raw_reason=p.get('reason'),
                    classification=labels, receipt_files=[r.get('snapshot_file') for r in receipts], **timing))
    groups = []
    for market in sorted({r['market'] for r in rows}):
        for channel in ('public_feed', 'account'):
            part = [r for r in rows if r['market'] == market and r['channel'] == channel]
            groups.append(dict(market=market, channel=channel, **summarize(part)))
    receipts = receipt_diagnostics(attempts)
    stale = [r for r in receipts['receipts'] if r['stale']]
    ages = [r['server_age_seconds'] for r in stale if r['server_age_seconds'] is not None]
    network = [r['request_seconds'] for r in stale if r['request_seconds'] is not None]
    return dict(built_at=now.isoformat(), status='ok', registration=doc['sha256'], groups=groups, records=rows,
        receipts=receipts, stale_source_diagnosis=dict(affected_unique_receipts=len(stale),
            min_server_age_seconds=min(ages) if ages else None, max_server_age_seconds=max(ages) if ages else None,
            median_stale_request_seconds=median(network) if network else None,
            conclusion='Saved HTTP Date/Age values exceed the frozen threshold. This is not proof of disappearance or account unavailability.'),
        original_evidence_modified=False, frozen_rules_modified=False, betting_authorized=False,
        notes=['Denominator is every selected decision/side. Arms sharing a side reuse the same observation and are not independent.',
               'Failure labels may overlap; category counts must not be summed to obtain the denominator.',
               'No alert-delivery time exists for this shortlist. The observer uses capture time as its clock origin.',
               'No fresh response is inferred from quick HTTP completion. Unknown checks stay unknown.',
               'Earlier Discord-alert cohorts and scheduled account sessions are separate, never pooled.'])


def run(now=None):
    now = now or datetime.now(timezone.utc)
    doc = registration.active()
    if doc is None:
        return dict(status='not_registered')
    c = store.connect(readonly=True)
    try:
        c.execute('BEGIN')
        result = build(c, doc, now)
    finally:
        c.close()
    # Preserve existing legacy delivery measurements, without inventing absolute clocks from durations.
    legacy = ROOT/'reports/price_survival_review_latest.json'
    result['legacy'] = []
    if legacy.exists():
        old = json.loads(legacy.read_text(encoding='utf-8'))
        for name, block in old.get('cohorts', {}).items():
            for r in block.get('records', []):
                result['legacy'].append(dict(cohort=name, **{k: r.get(k) for k in
                    ('alert_key','sport','book','market','player','status','reason','delivery_seconds','queue_seconds',
                     'check_delay_seconds','recording_seconds','receipt_errors','timely','available','unavailable')}))
    atomic_json(REPORT, result)
    lines = ['# Execution measurement trace', '', f"Built {result['built_at']}. Read-only; frozen records unchanged.", '',
        '| Market | Source | Due sides | Known | Unknown | Median check delay |', '|---|---|---:|---:|---:|---:|']
    for g in result['groups']:
        lines.append(f"| {g['market']} | {g['channel']} | {g['due']} | {g['known']} | {g['unknown']} | {g['median_check_seconds']} |")
    lines += ['', json.dumps(result['stale_source_diagnosis']), '', *['- '+s for s in result['notes']]]
    REPORT.with_suffix('.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    return result


if __name__ == '__main__':
    r = run()
    print(json.dumps({k: r.get(k) for k in ('status','built_at','stale_source_diagnosis')}))
