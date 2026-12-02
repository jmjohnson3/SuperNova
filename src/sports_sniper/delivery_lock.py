"""A nonblocking process lock so the watcher and notifier do not deliver together."""
from contextlib import contextmanager
import hashlib
import os
from pathlib import Path

from sports_sniper.config import ROOT


@contextmanager
def delivery_lock(engine, channel='discord'):
    identity = hashlib.sha256(str(engine.url).encode()).hexdigest()[:20]
    folder = Path(engine.url.database).parent if engine.dialect.name == 'sqlite' and engine.url.database != ':memory:' else ROOT/'data/sniper'
    folder.mkdir(parents=True, exist_ok=True)
    handle = (folder/f'.{channel}-{identity}.lock').open('a+b')
    locked = False
    try:
        handle.seek(0, 2)
        if handle.tell() == 0:
            handle.write(b'0')
            handle.flush()
        handle.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            locked = True
        except OSError:
            pass
        yield locked
    finally:
        if locked:
            if os.name == 'nt':
                import msvcrt
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        handle.close()
