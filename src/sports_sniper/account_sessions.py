"""Separate prospective account-price sessions. No sportsbook login, notifications or wagers."""
from contextlib import closing
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
import sqlite3
from zoneinfo import ZoneInfo

from sports_sniper import shortlist_store as parent_store, shortlist_registration as parent_registration, shortlist_score
from sports_sniper.config import ROOT
from nfl_pipeline import experiment_registry as registry

NAME = 'fanduel-nba-account-sessions-v1'
FOLDER = ROOT/'data/sports_account_sessions'/NAME
STORE = ROOT/'data/sports_account_sessions/registrations'
REPORT = ROOT/'reports/account_price_sessions_latest.json'
DENVER = ZoneInfo('America/Denver')
SPEC = dict(name=NAME, timezone='America/Denver', weekdays=list(range(7)),
    sessions=[dict(name='early', start='16:15'), dict(name='late', start='18:15')],
    enrollment_minutes=20, completion_minutes=30, max_check_delay_seconds=600, max_recording_delay_seconds=300,
    sports=['nba'], books=['fanduel'], markets=['player_points','player_assists'],
    source='explicit_user_account_observation', hypothetical_stake=1, monthly_cost=30,
    selection='All immutable parent decisions captured in each enrollment window after registration, including all three arms.',
    queue='One check per selected decision/side, shared by arms; no favorable-offer sampling.',
    unknown_policy='Missed sessions, late discovery, missing checks and failed checks remain unknown in the denominator.',
    first_check_policy='First account check is primary. Corrections append and never replace it.',
    delivery_policy='User-requested queue timestamp is not proof of alert delivery; account observation is separately attested.',
    separate_from_original_five_minute_trial=True, automatic_wagering=False,
    account_checks_do_not_record_wagers=True, comparison='Same parent probabilities, sides and 4% EV rules; new execution protocol only.',
    review_keys=['min_days','min_games','min_checked_exact_closes','min_exact_close_coverage','min_check_coverage','min_available_fraction'],
    review='Counts permit human review only; retain positive adjusted game-cluster bounds and add day-cluster checks.',
    betting_authorized=False)


def utcnow(): return datetime.now(timezone.utc)


def stamp(value):
    try:
        at = value if isinstance(value, datetime) else datetime.fromisoformat(str(value).replace('Z','+00:00'))
        return at.astimezone(timezone.utc) if at.tzinfo else None
    except (ValueError, TypeError): return None


def encode(value): return json.dumps(value, sort_keys=True, separators=(',',':'), allow_nan=False, default=str)


def digest(value): return hashlib.sha256(encode(value).encode()).hexdigest()


def configuration(parent):
    return dict(SPEC, parent_sha256=parent['sha256'], parent_rules=parent['rules'],
                review_requirements={k: parent['rules'][k] for k in SPEC['review_keys']})


def register():
    parent = parent_registration.active()
    if not parent: raise ValueError('Frozen shortlist must exist first')
    return registry.register_experiment(NAME, configuration(parent),
        dict(protocol=ROOT/'src/sports_sniper/account_sessions.py',
             report=ROOT/'src/sports_sniper/account_sessions_report.py',
             parent_registration=parent_store.REGISTRATION,
             calibration=ROOT/'src/sports_sniper/profit_audit.py'), root=ROOT, store=STORE)


def active():
    doc = registry.check_experiment(NAME, root=ROOT, store=STORE)
    if doc['config'] != configuration(parent_registration.active()):
        raise ValueError('Session protocol or parent changed; create a new prospective version')
    return doc


def session_at(captured_at, *, spec=SPEC):
    at = stamp(captured_at)
    if at is None: return None
    local = at.astimezone(DENVER)
    if local.weekday() not in spec['weekdays']: return None
    for slot in spec['sessions']:
        hour, minute = map(int, slot['start'].split(':'))
        start = datetime(local.year, local.month, local.day, hour, minute, tzinfo=DENVER)
        enrollment_end = start+timedelta(minutes=spec['enrollment_minutes'])
        if start <= local < enrollment_end:
            return dict(id=f'{local.date()}:{slot["name"]}', local_day=str(local.date()), name=slot['name'],
                        start=start.astimezone(timezone.utc).isoformat(),
                        enrollment_end=enrollment_end.astimezone(timezone.utc).isoformat(),
                        end=(start+timedelta(minutes=spec['completion_minutes'])).astimezone(timezone.utc).isoformat())
    return None


def next_sessions(now, count=4):
    result = []
    local = now.astimezone(DENVER)
    for offset in range(8):
        day = local.date()+timedelta(days=offset)
        for slot in SPEC['sessions']:
            h, m = map(int, slot['start'].split(':'))
            start = datetime(day.year, day.month, day.day, h, m, tzinfo=DENVER)
            if start+timedelta(minutes=30) > local:
                result.append(session_at(start))
    return result[:count]


def connect(folder=FOLDER, *, readonly=False):
    path = folder/'sessions.db'
    if readonly:
        c = sqlite3.connect(path.resolve().as_uri()+'?mode=ro', uri=True, timeout=10)
    else:
        folder.mkdir(parents=True, exist_ok=True)
        c = sqlite3.connect(path, timeout=10)
    c.row_factory = sqlite3.Row
    c.execute('PRAGMA foreign_keys=ON')
    if not readonly:
        c.execute('PRAGMA journal_mode=WAL')
        c.executescript('''
            CREATE TABLE IF NOT EXISTS offers(id TEXT PRIMARY KEY,registration TEXT NOT NULL,parent_id INTEGER NOT NULL,
                session_id TEXT NOT NULL,first_seen_at TEXT NOT NULL,payload TEXT NOT NULL,UNIQUE(registration,parent_id));
            CREATE TABLE IF NOT EXISTS checks(id INTEGER PRIMARY KEY,offer_id TEXT NOT NULL REFERENCES offers(id),side TEXT NOT NULL,
                checked_at TEXT NOT NULL,recorded_at TEXT NOT NULL,payload TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS queue_requests(id INTEGER PRIMARY KEY,offer_id TEXT NOT NULL REFERENCES offers(id),
                side TEXT NOT NULL,requested_at TEXT NOT NULL,payload TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS runs(id TEXT PRIMARY KEY,completed_at TEXT NOT NULL,payload TEXT NOT NULL);
        ''')
        for table in ('offers','checks','queue_requests','runs'):
            for op in ('UPDATE','DELETE'):
                c.execute(f"CREATE TRIGGER IF NOT EXISTS {table}_no_{op} BEFORE {op} ON {table} BEGIN SELECT RAISE(ABORT,'append only'); END")
        c.commit()
    return c


def rows(c, sql, params=()):
    result = [dict(r) for r in c.execute(sql, params)]
    for r in result:
        if 'payload' in r: r['payload'] = json.loads(r['payload'])
    return result


def selected_sides(decision):
    return sorted({a['side'] for a in decision['payload']['arms'].values() if a['selected']})


def eligible_offers(parent_rows, doc, now, *, discovered=True):
    """The preregistered denominator exists even if the queue worker missed a session."""
    for d in parent_rows:
        at = stamp(d.get('captured_at'))
        if d.get('registration') != doc['config']['parent_sha256'] or not at or not stamp(doc['registered_at']) <= at <= now:
            continue
        session = session_at(at)
        if session is None or d.get('market') not in SPEC['markets']: continue
        o = d['payload']['offer']
        if not stamp(o.get('commence_time')) or at >= stamp(o['commence_time']): continue
        if o.get('book', 'fanduel') != 'fanduel' or o.get('sport', 'nba') != 'nba': continue
        deadline = min(at+timedelta(seconds=SPEC['max_check_delay_seconds']), stamp(session['end']), stamp(o['commence_time']))
        seen = now.isoformat() if discovered else None
        payload = dict(parent_decision=d, parent_payload_sha256=digest(d), session=session,
                       deadline=deadline.isoformat(), first_seen_at=seen,
                       late_discovery=not discovered or now >= deadline, source='immutable_parent_ledger', historical_backfill=False)
        key = digest(dict(registration=doc['sha256'], parent_id=d['id']))
        yield dict(id=key, registration=doc['sha256'], parent_id=d['id'], session_id=session['id'],
                   first_seen_at=seen, payload=payload)


def enroll(c, parent_rows, doc, now):
    saved = 0
    for r in eligible_offers(parent_rows, doc, now):
        with c:
            saved += c.execute('INSERT OR IGNORE INTO offers VALUES (?,?,?,?,?,?)',
                (r['id'], r['registration'], r['parent_id'], r['session_id'], r['first_seen_at'], encode(r['payload']))).rowcount
    return saved


def sync():
    doc = active()
    with closing(parent_store.connect(readonly=True)) as p:
        p.execute('BEGIN')
        # Parent rows use both ISO T and space separators. Compare parsed instants
        # in eligible_offers, never lexicographic timestamp strings in SQLite.
        parents = parent_store.rows(p, 'SELECT * FROM decisions WHERE registration=? ORDER BY id',
                                   (doc['config']['parent_sha256'],))
    now = utcnow()
    with closing(connect()) as c:
        saved = enroll(c, parents, doc, now)
        result = dict(status='collecting', completed_at=utcnow().isoformat(), new_offers=saved,
                      examined_parent_offers=len(parents), registration=doc['sha256'], betting_authorized=False)
        with c: c.execute('INSERT INTO runs VALUES (?,?,?)', (digest(result), result['completed_at'], encode(result)))
    return result


def queue(c, now):
    checked = {(r['offer_id'], r['side']) for r in rows(c, 'SELECT offer_id,side FROM checks')}
    result = []
    for r in rows(c, 'SELECT * FROM offers ORDER BY first_seen_at,id'):
        p = r['payload']; d = p['parent_decision']; o = d['payload']['offer']
        if p['late_discovery'] or not stamp(r['first_seen_at']) <= now < stamp(p['deadline']): continue
        for side in selected_sides(d):
            if (r['id'], side) in checked: continue
            result.append(dict(offer_id=r['id'], decision_id=d['id'], side=side, market=d['market'], player=o['player'],
                event=o['event_name'], line=o['line'], original_decimal=o[f'{side}_decimal'],
                captured_at=d['captured_at'], deadline=p['deadline'], session=p['session'],
                arms=[k for k,a in d['payload']['arms'].items() if a['selected'] and a['side']==side],
                link=o.get('links',{}).get(side)))
    return result


def acknowledge_queue(offer_sides, *, now=None, folder=FOLDER):
    active()
    now = now or utcnow()
    with closing(connect(folder)) as c:
        eligible = {(r['offer_id'], r['side']) for r in queue(c, now)}
        for pair in offer_sides:
            if tuple(pair) not in eligible: raise ValueError('Queue entry is no longer available for a timely check')
        with c:
            for key, side in offer_sides:
                c.execute('INSERT INTO queue_requests(offer_id,side,requested_at,payload) VALUES(?,?,?,?)',
                    (key, side, now.isoformat(), encode(dict(source='user_requested_queue', proves_alert_delivery=False))))
    return len(offer_sides)


def record_check(offer_id, side, status, *, checked_at, price=None, line=None, account_confirmed=False,
                 note='', folder=FOLDER, now=None):
    doc = active()
    now = now or utcnow()
    at = stamp(checked_at)
    if not account_confirmed: raise ValueError('Confirm that this was observed in your logged-in FanDuel account')
    if side not in ('over','under') or status not in ('available','disappeared','suspended','changed_line','unknown'):
        raise ValueError('Choose a valid side and observed status')
    if not at or at > now: raise ValueError('Supply the actual checking time with a timezone, not a future time')
    if line is not None and (isinstance(line,bool) or not math.isfinite(float(line)) or float(line)<0):
        raise ValueError('Displayed line must be finite and nonnegative')
    if price is not None and (isinstance(price,bool) or not math.isfinite(float(price)) or abs(float(price))<100 or int(price)!=float(price)):
        raise ValueError('Displayed American odds must be an integer such as -110 or +105')
    if status=='available' and (line is None or price is None): raise ValueError('Available requires the displayed line and odds')
    if status=='changed_line' and line is None: raise ValueError('Record the displayed replacement line')
    with closing(connect(folder)) as c:
        found = rows(c, 'SELECT * FROM offers WHERE id=?', (offer_id,))
        if not found: raise ValueError('Unknown session offer')
        r=found[0]; p=r['payload']; d=p['parent_decision']; o=d['payload']['offer']
        if r['registration'] != doc['sha256'] or p['parent_payload_sha256'] != digest(d):
            raise ValueError('Session evidence identity changed')
        if side not in selected_sides(d): raise ValueError('No frozen arm selected this side')
        if not stamp(d['captured_at']) <= at < stamp(o['commence_time']): raise ValueError('Observation must follow the decision and precede tipoff')
        if status=='available' and float(line)!=float(o['line']): status='changed_line'
        if status=='changed_line' and float(line)==float(o['line']): raise ValueError('Replacement line must differ from the selected line')
        reasons=[]
        if p['late_discovery'] or at < stamp(r['first_seen_at']): reasons.append('not_prospectively_queued_before_check')
        if at >= stamp(p['deadline']): reasons.append('check_deadline_missed')
        if (now-at).total_seconds()>SPEC['max_recording_delay_seconds']: reasons.append('recorded_over_five_minutes_late')
        if now>=stamp(o['commence_time']): reasons.append('recorded_after_tip')
        payload=dict(status=status, price=price, line=line, source=SPEC['source'], account_confirmed=True,
            checked_at=at.isoformat(), recorded_at=now.isoformat(), timely=not reasons, timing_issues=reasons,
            note=str(note), wager_placed=False, original_trial_check_created=False)
        with c:
            cur=c.execute('INSERT INTO checks(offer_id,side,checked_at,recorded_at,payload) VALUES(?,?,?,?,?)',
                          (offer_id,side,at.isoformat(),now.isoformat(),encode(payload)))
        return dict(check_id=cur.lastrowid, **payload)


def main():
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['register','verify','sync','report','check'])
    p.add_argument('--offer');p.add_argument('--side');p.add_argument('--status');p.add_argument('--checked-at')
    p.add_argument('--price',type=int);p.add_argument('--line',type=float);p.add_argument('--account-confirmed',action='store_true')
    a=p.parse_args()
    if a.action=='register': r=register()
    elif a.action=='verify': r=active()
    elif a.action=='sync': r=sync()
    elif a.action=='report':
        from sports_sniper.account_sessions_report import run
        r=run()
    else:
        if not all((a.offer,a.side,a.status,a.checked_at)): p.error('Supply offer, side, status and actual checking time')
        r=record_check(a.offer,a.side,a.status,checked_at=a.checked_at,price=a.price,line=a.line,account_confirmed=a.account_confirmed)
    print(json.dumps({k:v for k,v in r.items() if k not in ('files','config','runtime_versions','records','groups')},default=str))


if __name__=='__main__': main()
