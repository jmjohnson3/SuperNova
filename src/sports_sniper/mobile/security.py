"""Local pairing and scoped device cookies. Secrets never enter source or URLs."""
import base64
from dataclasses import dataclass
import hashlib
import hmac
import json
from pathlib import Path
import secrets
import time
from urllib.parse import urlparse

from sports_sniper.config import ROOT


@dataclass
class MobileConfig:
    origin: str
    secret: str
    pairing_code: str
    private_key: Path
    public_key: str


def load_config(folder=None):
    folder = Path(folder or ROOT/'data/sniper/mobile')
    folder.mkdir(parents=True, exist_ok=True)
    path = folder/'settings.json'
    if not path.exists():
        from cryptography.hazmat.primitives import serialization
        from cryptography.hazmat.primitives.asymmetric import ec
        key = ec.generate_private_key(ec.SECP256R1())
        (folder/'vapid.pem').write_bytes(key.private_bytes(serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
        public = key.public_key().public_bytes(serialization.Encoding.X962, serialization.PublicFormat.UncompressedPoint)
        value = dict(origin='http://127.0.0.1:8518', secret=secrets.token_hex(32),
                     pairing_code=secrets.token_urlsafe(18), public_key=base64.urlsafe_b64encode(public).decode().rstrip('='))
        with path.open('x', encoding='utf-8') as f:
            json.dump(value, f, indent=2)
    value = json.loads(path.read_text(encoding='utf-8'))
    return MobileConfig(**value, private_key=folder/'vapid.pem')


def cookie(config, device_id):
    text = f'{device_id}.{int(time.time())+180*86400}'
    return text+'.'+hmac.new(config.secret.encode(), text.encode(), hashlib.sha256).hexdigest()


def verify_cookie(config, value):
    try:
        device, expires, signature = value.split('.')
        expected = hmac.new(config.secret.encode(), f'{device}.{expires}'.encode(), hashlib.sha256).hexdigest()
        if int(expires) > time.time() and hmac.compare_digest(signature, expected):
            return device
    except (ValueError, AttributeError):
        pass
    return None


def valid_subscription(value):
    """Allow only browser push services, never an arbitrary server-side request target."""
    endpoint = value.get('endpoint', '')
    url = urlparse(endpoint)
    host = url.hostname or ''
    allowed = (host == 'fcm.googleapis.com' or host.endswith('.push.apple.com')
               or host == 'updates.push.services.mozilla.com' or host.endswith('.notify.windows.com'))
    if not allowed or url.scheme != 'https' or url.port not in (None, 443) or url.username or url.password or len(endpoint) > 4096:
        raise ValueError('Unsupported browser push endpoint')
    keys = value.get('keys', {})
    try:
        def decoded(s):
            return base64.b64decode(s+'='*(-len(s)%4), altchars=b'-_', validate=True)
        public, auth = decoded(keys['p256dh']), decoded(keys['auth'])
        if len(public) != 65 or public[0] != 4 or len(auth) != 16:
            raise ValueError()
    except (ValueError, KeyError, TypeError):
        raise ValueError('Invalid browser subscription keys') from None
    return dict(endpoint=endpoint, keys=dict(p256dh=keys['p256dh'], auth=keys['auth']))
