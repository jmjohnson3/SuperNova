"""Independent delivery retries. Push acceptance, device receipt and opening are distinct."""
from datetime import datetime, timedelta, timezone
import json
import logging
import secrets
from urllib.parse import urlparse
from zoneinfo import ZoneInfo

from sqlalchemy import select
from sqlalchemy.orm import Session
from sports_sniper import alerts, db
from sports_sniper.delivery_lock import delivery_lock
from . import offers, store

log = logging.getLogger(__name__)


def quiet(preferences, now):
    if not preferences['quiet_enabled']:
        return False
    value = now.astimezone(ZoneInfo(preferences['timezone'])).strftime('%H:%M')
    start, end = preferences['quiet_start'], preferences['quiet_end']
    return start <= value < end if start < end else value >= start or value < end if start != end else False


def transmit(config, subscription, payload, ttl):
    from pywebpush import webpush
    origin = urlparse(config.origin)
    if origin.scheme != 'https' or not origin.hostname:
        raise ValueError('Configure the private HTTPS app address before sending push')
    # py-vapid's strict subject validator rejects ports (including our :8443).
    # The subject is a contact URI, not the app origin or push-service audience.
    subject = 'https://' + origin.hostname
    return webpush(subscription_info=subscription, data=json.dumps(payload),
                   vapid_private_key=str(config.private_key), vapid_claims={'sub': subject},
                   ttl=max(0, int(ttl)), timeout=8, headers={'Urgency': 'high'})


def failure_code(exc):
    """Never persist exception text: it can contain a private push endpoint."""
    status = getattr(getattr(exc, 'response', None), 'status_code', None)
    return f'HTTP {status}' if isinstance(status, int) else type(exc).__name__


def push_tick(engine, settings, config, *, now=None, send=None):
    now = now or datetime.now(timezone.utc)
    send = send or transmit
    counts = dict(accepted=0, failed=0, suppressed=0)
    with delivery_lock(engine, 'push') as locked:
        if not locked:
            return {'busy': True}
        candidates = [o for o in offers.list_offers(engine, settings, now) if o['current'] and (o['ev'] or 0) >= settings.alert_min_ev]
        with Session(engine) as session:
            devices = list(session.scalars(select(store.Device).where(store.Device.subscription.is_not(None))))
            for device in devices:
                preferences = store.prefs(device)
                candidates_for_device = [o for o in candidates if o['sport'] in preferences['sports'] and o['book'] in preferences['books']
                    and device.enabled_at and datetime.fromisoformat(o['created_at']) >= db.as_utc(device.enabled_at)]
                attempted = 0
                for offer in candidates_for_device:
                    row = session.scalar(select(store.Delivery).where(store.Delivery.device_id == device.id, store.Delivery.bet_id == offer['id']))
                    if row and row.state in ('accepted', 'suppressed', 'expired'):
                        continue
                    if row and (now-db.as_utc(row.last_attempt_at)).total_seconds() < min(60, 10*2**min(row.attempts, 3)):
                        continue
                    if attempted >= settings.alert_max_per_pass:
                        break
                    if row is None:
                        row = store.Delivery(device_id=device.id, bet_id=offer['id'], first_attempt_at=now,
                            last_attempt_at=now, receipt_token=secrets.token_urlsafe(24), attempts=0)
                        session.add(row)
                    if quiet(preferences, now):
                        row.state = 'suppressed'
                        row.error = 'quiet_hours'
                        counts['suppressed'] += 1
                        session.commit()
                        continue
                    attempted += 1
                    row.attempts += 1
                    row.last_attempt_at = now
                    row.state = 'sending'
                    session.commit()  # Do not hold a write transaction during network calls.
                    # Recheck before every send, including after a slow preceding request.
                    clock = datetime.now(timezone.utc) if send is transmit else now
                    current = offers.get_offer(session, settings, offer['id'], clock)
                    if not current or not current['current']:
                        row.state = 'expired'
                        session.commit()
                        continue
                    ttl = (datetime.fromisoformat(offer['expires_at'])-clock).total_seconds()
                    payload = dict(title='PAPER PRICE CHECK · '+offer['sport'].upper(),
                        body=f"{offer['title']} · {offer['book_name']} {offer['price']:+d}. Seen {datetime.fromisoformat(offer['observed_at']).astimezone(ZoneInfo(preferences['timezone'])):%I:%M %p}. Research only.",
                        tag=f"supernova-bet-{offer['id']}", url=f"/?bet={offer['id']}", expires_at=offer['expires_at'],
                        delivery_id=row.id, receipt_token=row.receipt_token)
                    try:
                        send(config, json.loads(device.subscription), payload, ttl)
                    except Exception as exc:
                        status = getattr(getattr(exc, 'response', None), 'status_code', None)
                        row.state, row.error = 'failed', failure_code(exc)
                        if status in (404, 410):
                            device.subscription = device.subscription_key = device.enabled_at = None
                        counts['failed'] += 1
                    else:
                        row.state, row.error, row.accepted_at = 'accepted', None, clock
                        counts['accepted'] += 1
                    session.commit()
                    if device.subscription is None:
                        break
            # Keep failures in the log even after they can no longer be retried.
            for row in session.scalars(select(store.Delivery).where(store.Delivery.state.in_(['pending', 'sending', 'failed']))):
                current = offers.get_offer(session, settings, row.bet_id, now)
                if not current or not current['current']:
                    row.state = 'expired'
            session.commit()
    return counts


def run(stop, engine, settings, config, health):
    while not stop.is_set():
        for channel, action in (('discord', lambda: alerts.send(engine, settings)),
                                ('push', lambda: push_tick(engine, settings, config))):
            try:
                health[channel] = action()
            except Exception as exc:
                health[channel] = {'error': type(exc).__name__}
                log.warning('%s delivery failed: %s', channel, type(exc).__name__)
        health['last_pass_at'] = datetime.now(timezone.utc).isoformat()
        stop.wait(10)
