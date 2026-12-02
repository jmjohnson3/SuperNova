"""Read-only timing of price loading under concurrent report requests. No API credits."""
import argparse
from datetime import datetime, timezone
import json
import time

import requests
from sqlalchemy import select
from sqlalchemy.orm import Session

from sports_sniper import db
from sports_sniper.config import ROOT, get_settings
from sports_sniper.mobile import security, store


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--label', default='latest')
    args = parser.parse_args()
    if not args.label.replace('-', '').isalnum(): raise ValueError('Use a simple label')
    config = security.load_config()
    engine = db.make_engine(get_settings().database_url)
    with Session(engine) as session:
        device = session.scalar(select(store.Device).order_by(store.Device.created_at.desc()).limit(1))
        if device is None: raise RuntimeError('Pair a device first')
    engine.dispose()
    with requests.Session() as client:
        client.cookies.set('supernova_device', security.cookie(config, device.id))
        def read(key, force=False):
            response = client.get('http://127.0.0.1:8518/api/panels/'+key+('?refresh=true' if force else ''), timeout=20)
            response.raise_for_status()
            return response.json()
        for key in ('arbs', 'models'): read(key, True)
        started = time.perf_counter()
        value = read('parlay', True)
        polls = 1
        while value['status'] == 'loading' and time.perf_counter()-started < 60:
            time.sleep(.25)
            value = read('parlay'); polls += 1
        result = dict(label=args.label, checked_at=datetime.now(timezone.utc).isoformat(),
            seconds_to_prices=round(time.perf_counter()-started, 3), polls=polls,
            status=value['status'], legs=len(value.get('legs', [])), timings=value.get('timings'),
            enrichment_pending=value.get('enrichment_pending'), read_only=True)
        path = ROOT/'reports'/f'mobile_prices_{args.label}.json'
        path.write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
        print(json.dumps(result), flush=True)


if __name__ == '__main__': main()
