"""Set the private phone app URL without printing or replacing existing pairing secrets."""
import argparse
import json
from urllib.parse import urlparse
from sports_sniper.config import ROOT
from sports_sniper.mobile.security import load_config

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--origin', required=True)
args=parser.parse_args()
url=urlparse(args.origin)
if url.scheme!='https' or not url.hostname or url.path not in ('','/') or url.query or url.fragment or url.username:
    parser.error('Use the private HTTPS origin, without a path or credentials')
load_config()
path=ROOT/'data/sniper/mobile/settings.json'
value=json.loads(path.read_text(encoding='utf-8'))
value['origin']=args.origin.rstrip('/')
temporary=path.with_suffix('.tmp')
temporary.write_text(json.dumps(value,indent=2)+'\n',encoding='utf-8')
temporary.replace(path)
print('Mobile URL configured. Pairing code is available in the dashboard; secrets were not printed.')
