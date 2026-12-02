"""Register once; freeze the shortlist, learned coefficients and upstream input recipe."""
from __future__ import annotations

from datetime import datetime, timezone
import gzip
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from sports_sniper.config import ROOT, get_settings
from sports_sniper import shortlist_score as score, shortlist_store as store

NAME = "fanduel-nba-shortlist-v1"
SOURCES = [f"sports_sniper/{p}.py" for p in (
    "shortlist_score", "shortlist_store", "shortlist_registration", "shortlist", "shortlist_report",
    "tournament_data", "backtest", "consensus", "normalize", "odds_math", "settlement", "providers/results")]
SOURCES += [f"nba_props/{p}.py" for p in ("model", "live", "availability", "ingest", "games", "fanduel_live")]
SOURCES += ["automatic_price_checks.py", "nfl_pipeline/markets.py", "nfl_pipeline/sharp_math.py"]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fingerprint(doc):
    return hashlib.sha256(store.encode({k:v for k,v in doc.items() if k!="sha256"}).encode()).hexdigest()


def active(*, verify=True, path=store.REGISTRATION):
    if not Path(path).exists():
        return None
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    if fingerprint(doc)!=doc.get("sha256"):
        raise ValueError("Shortlist registration fingerprint mismatch; capture is paused")
    if verify:
        for package,expected in doc.get("libraries",{}).items():
            if version(package)!=expected:raise ValueError(f"Shortlist dependency changed: {package}; capture is paused")
        for name, digest in doc["source_hashes"].items():
            if sha(ROOT/"src"/name)!=digest:
                raise ValueError(f"Shortlist source changed: {name}; capture is paused")
        if sha(Path(path).parent/"artifacts.json")!=doc["artifact_sha256"]:
            raise ValueError("Shortlist artifact changed; capture is paused")
    return doc


def register():
    if store.REGISTRATION.exists():
        return active()
    from sports_sniper import tournament as t
    report_path = ROOT/"reports/model_tournament_latest.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    input_path = Path(report["source"]["input_snapshot"])
    raw = gzip.decompress(input_path.read_bytes())
    if hashlib.sha256(raw).hexdigest()!=report["source"]["input_hash"]:
        raise ValueError("Tournament input snapshot fingerprint mismatch")
    frame = t.prepare(pd.DataFrame(json.loads(raw)))
    frame = frame[(frame.sport=="nba") & (frame.book=="fanduel") & frame.model_probability.notna()]
    # Fixed, explicitly developmental refit. Nov 7 is an embargo day. No results
    # from the registration day or any prospective game enter these coefficients.
    artifacts, audit = {}, {}
    for market in score.MARKETS:
        g = frame[frame.market==market]
        train = g[g.day < pd.Timestamp("2026-11-07")]
        cal = g[(g.day>=pd.Timestamp("2026-11-08")) & (g.day<pd.Timestamp("2026-11-11"))]
        if t.player_count(train)<100 or t.player_count(cal)<40:
            raise ValueError(f"Insufficient disjoint fitting/calibration players for {market}")
        model = t.estimator(dict(family="logistic", C=0.05), 5197)
        model.fit(t.features(train), (train.status=="won").astype(int), logisticregression__sample_weight=t.weights(train))
        before_cal = model.predict_proba(t.features(cal))[:,1]
        calibrator = LogisticRegression(C=1.0,max_iter=500,random_state=5197)
        calibrator.fit(t.logit(before_cal)[:,None], (cal.status=="won").astype(int), sample_weight=t.weights(cal))
        imputer, scaler, clf = model.steps[0][1],model.steps[1][1],model.steps[2][1]
        artifacts[market] = dict(medians=imputer.statistics_.tolist(),mean=scaler.mean_.tolist(),scale=scaler.scale_.tolist(),
            coefficient=clf.coef_[0].tolist(),intercept=float(clf.intercept_[0]),
            calibration_coefficient=float(calibrator.coef_[0,0]),calibration_intercept=float(calibrator.intercept_[0]))
        predicted = []
        for r in cal.to_dict("records"):
            r["minutes_to_start"]=(r["commence_time"]-r["observed_at"]).total_seconds()/60
            predicted.append(score.probabilities(r,artifacts)["logistic005"])
        if not np.allclose(predicted,calibrator.predict_proba(t.logit(before_cal)[:,None])[:,1],atol=1e-12,rtol=0):
            raise ValueError("Frozen coefficient export differs from the fitted model")
        audit[market] = dict(training_players=t.player_count(train), calibration_players=t.player_count(cal),
                            training_rows=len(train),calibration_rows=len(cal))
    store.FOLDER.mkdir(parents=True,exist_ok=True)
    artifact_path = store.FOLDER/"artifacts.json"
    with artifact_path.open("x",encoding="utf-8") as f:
        f.write(store.encode(artifacts))
    source_hashes = {name:sha(ROOT/"src"/name) for name in SOURCES}
    for name in SOURCES:
        target = store.FOLDER/"sources"/name
        target.parent.mkdir(parents=True,exist_ok=True)
        with target.open("xb") as f:
            f.write((ROOT/"src"/name).read_bytes())
    now = datetime.now(timezone.utc).isoformat()
    doc = dict(name=NAME,registered_at=now,rules=score.RULES,pricing=score.PRICING,features=score.FEATURES,
               input_database=get_settings().database_url,
               libraries={p:version(p) for p in ("numpy","scipy","pandas","scikit-learn","lightgbm")},
               artifact_sha256=sha(artifact_path),source_hashes=source_hashes,
               development_input_sha256=report["source"]["input_hash"],development_report_sha256=sha(report_path),
               development_audit=audit,fit_through="2026-11-06",calibration_dates=["2026-11-08","2026-11-10"],
               selection_rationale="Consensus control; simple 25% blend and C=0.05 logistic challengers, chosen after development inspection. Fixed 4% EV for every arm; no historical rows are prospective evidence.",
               auto_retrain_shortlist=False,betting_authorized=False)
    doc["sha256"]=fingerprint(doc)
    with store.REGISTRATION.open("x",encoding="utf-8") as f:
        f.write(store.encode(doc))
    return active()
