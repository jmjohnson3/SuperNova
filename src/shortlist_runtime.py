"""Execute the registered shortlist sources in a fresh, isolated interpreter.

Only source selection is isolated. Resources, observations and reports continue to
use their original workspace paths. No registration, decision or scoring rule is
rewritten. The current shared observer remains available to its other consumers.
"""
from contextlib import closing
from datetime import datetime, timezone
import hashlib
import importlib.abc
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT/'data/sniper_shortlist'
RUNTIME = FOLDER/'registered_runtime'
HEALTH = ROOT/'reports/shortlist_runtime_health_latest.json'
MARKER = 'SHORTLIST_RUNTIME_RESULT='
# Forecasts are produced by another process and consumed from shared tables. A
# source snapshot cannot certify that that producer still uses the same recipe.
UPSTREAM_SOURCES = {f'nba_props/{name}.py' for name in ('model','live','availability','ingest','games')}


def digest(content): return hashlib.sha256(content).hexdigest()


def manifest(root=ROOT):
    folder=root/'data/sniper_shortlist'
    d=json.loads((folder/'registration.json').read_text(encoding='utf-8'))
    body={k:v for k,v in d.items() if k!='sha256'}
    if digest(json.dumps(body,sort_keys=True,allow_nan=False).encode())!=d['sha256']:
        raise ValueError('Shortlist registration fingerprint mismatch')
    if digest((folder/'artifacts.json').read_bytes())!=d['artifact_sha256']:
        raise ValueError('Shortlist artifact mismatch')
    for package,expected in d['libraries'].items():
        if importlib.metadata.version(package)!=expected:
            raise ValueError('Shortlist dependency changed: '+package)
    for name,sha in d['source_hashes'].items():
        path=Path(name)
        if path.is_absolute() or '..' in path.parts or path.suffix!='.py':
            raise ValueError('Invalid registered source path')
        if digest((folder/'sources'/path).read_bytes())!=sha:
            raise ValueError('Registered snapshot changed: '+name)
        if name in UPSTREAM_SOURCES and digest((root/'src'/path).read_bytes())!=sha:
            raise ValueError('Shared upstream forecast recipe changed: '+name)
    return d


def prepare(root=ROOT):
    """Materialize byte-identical sources once; subsequent drift stops execution."""
    d=manifest(root); runtime=root/'data/sniper_shortlist/registered_runtime'
    for name,sha in d['source_hashes'].items():
        target=runtime/'src'/name
        if not target.exists():
            target.parent.mkdir(parents=True,exist_ok=True)
            content=(root/'data/sniper_shortlist/sources'/name).read_bytes()
            # Concurrent preparation is safe; validate whichever writer won.
            try:
                with target.open('xb') as stream: stream.write(content)
            except FileExistsError: pass
        if digest(target.read_bytes())!=sha:
            raise ValueError('Materialized frozen source changed: '+name)
    return d,runtime


class SnapshotLoader(importlib.abc.Loader):
    def __init__(self,name,relative,sha,root,runtime):
        self.name,self.relative,self.sha,self.root,self.runtime=name,relative,sha,root,runtime

    def create_module(self,spec): return None

    def exec_module(self,module):
        source=self.runtime/'src'/self.relative
        content=source.read_bytes()
        if digest(content)!=self.sha: raise ValueError('Frozen import changed: '+self.name)
        # The original modules locate fits/data via __file__. Retain those resource
        # paths while making the actual code origin explicit in the spec/traceback.
        module.__file__=str(self.root/'src'/self.relative)
        module.__frozen_source__=str(source)
        module.__frozen_sha256__=self.sha
        exec(compile(content,str(source),'exec'),module.__dict__)
        if self.name=='sports_sniper.shortlist_registration':
            # Its unchanged verifier must hash the sources actually being executed.
            # Store.REGISTRATION and artifact/data paths still point to the live
            # append-only ledger. This does not skip any hash or library check.
            module.ROOT=self.runtime


class SnapshotFinder(importlib.abc.MetaPathFinder):
    def __init__(self,doc,root,runtime):
        self.sources={str(Path(n).with_suffix('')).replace('\\','.').replace('/','.'): (n,h)
                      for n,h in doc['source_hashes'].items()}
        self.root,self.runtime=root,runtime

    def find_spec(self,fullname,path=None,target=None):
        if fullname not in self.sources: return None
        relative,sha=self.sources[fullname]
        loader=SnapshotLoader(fullname,relative,sha,self.root,self.runtime)
        return importlib.util.spec_from_loader(fullname,loader,origin=str(self.runtime/'src'/relative))


def activate(root=ROOT):
    doc,runtime=prepare(root)
    finder=SnapshotFinder(doc,root,runtime)
    loaded=set(finder.sources).intersection(sys.modules)
    if loaded: raise ValueError('Frozen runtime requires a fresh interpreter: '+', '.join(sorted(loaded)))
    sys.meta_path.insert(0,finder)
    from sports_sniper import shortlist_registration as registration
    verified=registration.active()
    if verified['sha256']!=doc['sha256']: raise ValueError('Runtime registration identity changed')
    return doc


def clean(value):
    if hasattr(value,'isoformat'): return value.isoformat()
    if hasattr(value,'item'): return value.item()
    raise TypeError(type(value).__name__)


def execute(action, arguments, doc=None):
    doc=doc or activate()
    if action=='verify':
        return dict(status='verified',registration=doc['sha256'],source_count=len(doc['source_hashes']),
            workspace_drift=[n for n,h in doc['source_hashes'].items() if digest((ROOT/'src'/n).read_bytes())!=h],
            source_root=str(RUNTIME/'src'),betting_authorized=False)
    from sports_sniper import account_sessions as sessions
    if action=='session-active': return sessions.active()
    if action=='session-sync': return sessions.sync()
    if action=='session-queue':
        sessions.sync()
        with closing(sessions.connect(readonly=True)) as c:
            pending=sessions.queue(c,sessions.utcnow())
        sessions.acknowledge_queue([(r['offer_id'],r['side']) for r in pending])
        return dict(pending=len(pending))
    if action=='session-check':
        result=sessions.record_check(**arguments)
        try:
            from sports_sniper.account_sessions_report import run as refresh_sessions
            refresh_sessions()
            from verified_profit_review import run as refresh_profit
            refresh_profit()
        except Exception as error:
            # The observation is already committed. Never tell the UI it was lost.
            result['report_refresh_error']=str(error)
        return result
    if action=='queue-request': return sessions.acknowledge_queue(**arguments)
    if action=='account-check':
        from sports_sniper.shortlist import account_check
        return account_check(**arguments)
    if action not in ('cycle','reports','audit'): raise ValueError('Unknown runtime action')
    out={}
    if action=='cycle':
        from sports_sniper.shortlist import live_pass
        out['collection']=live_pass()
    if action=='reports':
        from sports_sniper import shortlist_report,shortlist_store
        from sports_sniper.config import get_settings
        with closing(shortlist_store.connect()) as c:
            out['settlement']=shortlist_report.refresh(c,doc,get_settings().model_copy(update=doc['pricing']))
    if action!='audit': out['sessions']=sessions.sync()
    from sports_sniper.account_sessions_report import run as session_report
    from sports_sniper.profit_audit import run as profit_report
    from execution_measurement import run as execution_report
    for name,run in [('session_report',session_report),('profit_report',profit_report),('execution_report',execution_report)]:
        result=run(); out[name]={k:result[k] for k in ('status','built_at','offers','captured') if k in result}
    return dict(status='ok',registration=doc['sha256'],steps=out,betting_authorized=False)


def health(status,action,**fields):
    d=dict(built_at=datetime.now(timezone.utc).isoformat(),status=status,action=action,betting_authorized=False,**fields)
    HEALTH.parent.mkdir(parents=True,exist_ok=True)
    temp=HEALTH.with_name(HEALTH.name+f'.{os.getpid()}.tmp')
    temp.write_text(json.dumps(d,default=clean),encoding='utf-8'); temp.replace(HEALTH)
    return d


def call(action, **arguments):
    """Safe bridge for the scheduler/UI. Arguments use stdin, never shell quoting."""
    try:
        result=subprocess.run([sys.executable,'-B','-u',str(Path(__file__).resolve()),action,'--stdin'],
            input=json.dumps(arguments,default=clean),capture_output=True,text=True,encoding='utf-8',
            timeout=240,cwd=ROOT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        lines=[line[len(MARKER):] for line in result.stdout.splitlines() if line.startswith(MARKER)]
        if result.returncode or not lines:
            failure=json.loads(lines[-1]) if lines else dict(error='No completed runtime receipt',error_kind='integrity')
            detail=failure.get('error')
            if failure.get('where'): detail+=' ['+' → '.join(failure['where'])+']'
            if failure.get('error_kind')=='validation':
                raise UserInputError(detail)
            raise ValueError(detail)
        payload=json.loads(lines[-1])
        if action in ('cycle','reports','audit','verify'): health('ok',action,result=payload)
        return payload
    except UserInputError:
        raise
    except (ValueError,OSError,subprocess.TimeoutExpired) as error:
        health('paused',action,reason=str(error)); raise


def main():
    action=sys.argv[1] if len(sys.argv)>1 else 'verify'
    activated=False
    try:
        text=sys.stdin.read() if '--stdin' in sys.argv else ''
        doc=activate(); activated=True
        result=execute(action,json.loads(text) if text.strip() else {},doc)
        if action in ('cycle','reports','audit','verify'): health('ok',action,result=result)
        print(MARKER+json.dumps(result,default=clean,allow_nan=False),flush=True)
    except Exception as error:
        kind='validation' if activated and action in ('session-check','queue-request','account-check') else 'integrity'
        where=[f'{Path(t.filename).name}:{t.name}:{t.lineno}' for t in traceback.extract_tb(error.__traceback__)[-4:]]
        if kind=='integrity': health('paused',action,reason=str(error),where=where)
        print(MARKER+json.dumps(dict(error=str(error),error_kind=kind,where=where,betting_authorized=False)),flush=True)
        raise SystemExit(1)


class UserInputError(ValueError):
    """A rejected observation is not a collection outage."""


if __name__=='__main__': main()
