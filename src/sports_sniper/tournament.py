"""Bounded model search, with chronological fitting/calibration/selection/test blocks.

    python -m sports_sniper.tournament

Research only. No model deployment, scanner changes, database writes or API spend.
These are probability/selection models over saved market and forecast inputs, not
an exhaustive search of every possible player-stat model or architecture.
"""
from __future__ import annotations

import argparse
import gzip
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
from importlib.metadata import version as package_version
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from sports_sniper import tournament_data
from sports_sniper.config import ROOT, get_settings

VERSION = "model-tournament-development-v1"
FEATURES = ("consensus_logit", "book_logit", "model_logit", "model_present", "line", "minutes_to_start", "over_decimal", "under_decimal")


@dataclass(frozen=True)
class Protocol:
    train_days: int = 7
    calibration_days: int = 3
    selection_days: int = 4
    test_days: int = 3
    embargo_days: int = 1
    min_train_players: int = 100
    min_calibration_players: int = 40
    min_selection_bets: int = 20
    min_selection_games: int = 5
    thresholds: tuple[float, ...] = (0.02, 0.04, 0.06)
    monthly_cost: float = 30.0
    stake: float = 1.0
    seed: int = 5197


def registry():
    candidates = [(name, {"family": name}) for name in ("consensus", "book", "raw_model")]
    candidates += [(f"blend_{w:g}", {"family": "blend", "weight": w}) for w in (0.1, 0.25, 0.5)]
    for family, values, param in (("logistic", (0.05, 0.5, 5.0), "C"), ("forest", (3, 6), "depth"),
                                  ("extra_trees", (3, 6), "depth"), ("hist_boost", (7, 15), "leaves"),
                                  ("lightgbm", (7, 15), "leaves"), ("xgboost", (2, 4), "depth")):
        candidates += [(f"{family}_{value:g}", {"family": family, param: value}) for value in values]
    return dict(candidates)


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-5, 1 - 1e-5)
    return np.log(p / (1 - p))


def features(frame):
    market = pd.to_numeric(frame.consensus_probability)
    model = pd.to_numeric(frame.model_probability, errors="coerce")
    return pd.DataFrame(dict(consensus_logit=logit(market), book_logit=logit(frame.book_probability),
                             model_logit=logit(model.fillna(market)), model_present=model.notna().astype(float),
                             line=frame.line.astype(float),
                             minutes_to_start=(frame.commence_time - frame.observed_at).dt.total_seconds() / 60,
                             over_decimal=frame.over_decimal, under_decimal=frame.under_decimal), index=frame.index)[list(FEATURES)]


def estimator(spec, seed):
    family = spec["family"]
    if family == "logistic":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             LogisticRegression(C=spec["C"], max_iter=500, random_state=seed))
    if family in ("forest", "extra_trees"):
        cls = RandomForestClassifier if family == "forest" else ExtraTreesClassifier
        return cls(n_estimators=100, max_depth=spec["depth"], min_samples_leaf=20, n_jobs=1, random_state=seed)
    if family == "hist_boost":
        return HistGradientBoostingClassifier(max_iter=80, max_leaf_nodes=spec["leaves"], min_samples_leaf=20,
                                               l2_regularization=5, early_stopping=False, random_state=seed)
    if family == "lightgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=80, num_leaves=spec["leaves"], min_child_samples=20,
                             learning_rate=0.04, reg_lambda=5, n_jobs=1, verbosity=-1, random_state=seed)
    if family == "xgboost":
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=80, max_depth=spec["depth"], learning_rate=0.04, reg_lambda=5,
                             min_child_weight=10, n_jobs=1, random_state=seed, tree_method="hist")
    raise ValueError(family)


def player_count(frame):
    return len(frame[["event_id", "player_key"]].drop_duplicates())


def weights(frame):
    # Alternate lines for one player-game are not independent training examples.
    return 1 / frame.groupby(["event_id", "player_key"])["event_id"].transform("size").to_numpy()


def fit_predict(spec, train, calibrate, evaluate, protocol):
    family = spec["family"]
    if family in ("consensus", "book", "raw_model", "blend"):
        market = evaluate.consensus_probability.to_numpy(float)
        model = pd.to_numeric(evaluate.model_probability, errors="coerce").fillna(evaluate.consensus_probability).to_numpy(float)
        if family == "consensus":
            return market
        if family == "book":
            return evaluate.book_probability.to_numpy(float)
        if family == "raw_model":
            return model
        return (1 - spec["weight"]) * market + spec["weight"] * model
    if player_count(train) < protocol.min_train_players or player_count(calibrate) < protocol.min_calibration_players:
        raise ValueError("insufficient_disjoint_training_or_calibration_players")
    if train.status.nunique() < 2 or calibrate.status.nunique() < 2:
        raise ValueError("both_outcomes_required_in_training_and_calibration")
    m = estimator(spec, protocol.seed)
    kwargs = {"logisticregression__sample_weight" if family == "logistic" else "sample_weight": weights(train)}
    m.fit(features(train), (train.status == "won").astype(int), **kwargs)
    p_cal = m.predict_proba(features(calibrate))[:, 1]
    calibrator = LogisticRegression(C=1.0, max_iter=500, random_state=protocol.seed)
    calibrator.fit(logit(p_cal)[:, None], (calibrate.status == "won").astype(int), sample_weight=weights(calibrate))
    return calibrator.predict_proba(logit(m.predict_proba(features(evaluate))[:, 1])[:, None])[:, 1]


def split_dates(first, last, protocol):
    """Calendar boundaries are fixed before examining any outcomes. Test blocks never overlap."""
    p = protocol
    first_test = first + pd.Timedelta(days=p.train_days + p.calibration_days + p.selection_days + 3 * p.embargo_days)
    test_start = first_test
    while test_start + pd.Timedelta(days=p.test_days - 1) <= last:
        selection_end = test_start - pd.Timedelta(days=p.embargo_days)
        selection_start = selection_end - pd.Timedelta(days=p.selection_days)
        cal_end = selection_start - pd.Timedelta(days=p.embargo_days)
        cal_start = cal_end - pd.Timedelta(days=p.calibration_days)
        train_end = cal_start - pd.Timedelta(days=p.embargo_days)
        yield dict(train_start=first, train_end=train_end, calibration_start=cal_start, calibration_end=cal_end,
                   selection_start=selection_start, selection_end=selection_end, test_start=test_start,
                   test_end=test_start + pd.Timedelta(days=p.test_days))
        test_start += pd.Timedelta(days=p.test_days)


def pick(frame, probabilities, threshold, protocol):
    """Choose before inspecting outcomes, one first qualifying player-market per game/book."""
    x = frame.copy()
    p = np.asarray(probabilities)
    over_ev, under_ev = p * x.over_decimal.to_numpy() - 1, (1 - p) * x.under_decimal.to_numpy() - 1
    over = over_ev >= under_ev
    x["side"] = np.where(over, "over", "under")
    x["probability"] = np.where(over, p, 1 - p)
    x["decimal"] = np.where(over, x.over_decimal, x.under_decimal)
    x["ev"] = np.maximum(over_ev, under_ev)
    x = x[x.ev >= threshold].sort_values(["observed_at", "event_id", "player_key", "line"])
    x = x.drop_duplicates(["event_id", "player_key", "market", "book"], keep="first")
    x["result"] = np.where(x.side == "over", x.status == "won", x.status == "lost")
    x["profit"] = np.where(x.result, x.decimal - 1, -1) * protocol.stake
    x["delayed_decimal"] = np.where(x.side == "over", x.delay_over_decimal, x.delay_under_decimal)
    x["delayed_profit"] = np.where(x.delayed_decimal.notna(), np.where(x.result, x.delayed_decimal - 1, -1) * protocol.stake, np.nan)
    close = np.where(x.side == "over", x.close_probability, 1 - x.close_probability)
    x["close_value"] = close * x.decimal - 1
    return x


def metrics(bets, protocol, comparisons=1):
    n = len(bets)
    result = dict(bets=n, games=int(bets.event_id.nunique()) if n else 0,
                  won=int(bets.result.sum()) if n else 0, lost=int((~bets.result).sum()) if n else 0,
                  profit=float(bets.profit.sum()) if n else 0.0, roi=None, roi_interval=None,
                  simultaneous_roi_interval=None, max_drawdown=0.0, exact_closes=0,
                  mean_close_value=None, delayed_quotes=0, worse_prices=0, unknown_delayed_quotes=n,
                  verified_disappeared=None, delayed_profit_observed_subset=None, account_availability_verified=False)
    if not n:
        return result
    roi = bets.profit.to_numpy() / protocol.stake
    result["roi"] = float(roi.mean())
    game_sums = pd.Series(roi - roi.mean(), index=bets.index).groupby(bets.event_id).sum()
    g = len(game_sums)
    if g >= 10:
        se = float(np.sqrt(g / (g - 1) * np.square(game_sums).sum()) / n)
        for name, alpha in (("roi_interval", 0.05), ("simultaneous_roi_interval", 0.05 / comparisons)):
            delta = float(student_t.ppf(1 - alpha / 2, g - 1)) * se
            result[name] = [float(roi.mean() - delta), float(roi.mean() + delta)]
    cumulative = np.r_[0.0, bets.sort_values(["observed_at", "event_id"]).profit.cumsum().to_numpy()]
    result["max_drawdown"] = float((np.maximum.accumulate(cumulative) - cumulative).max())
    result["exact_closes"] = int(bets.close_value.notna().sum())
    result["mean_close_value"] = float(bets.close_value.mean()) if result["exact_closes"] else None
    known = bets.delayed_decimal.notna()
    result.update(delayed_quotes=int(known.sum()), unknown_delayed_quotes=int((~known).sum()),
                  worse_prices=int((known & (bets.delayed_decimal < bets.decimal)).sum()),
                  delayed_profit_observed_subset=float(bets.loc[known, "delayed_profit"].sum()) if known.any() else None)
    return result


def probability_metrics(frame, p):
    y = (frame.status == "won").to_numpy(float)
    p = np.clip(np.asarray(p), 1e-5, 1 - 1e-5)
    w = weights(frame)
    return dict(brier=float(np.average((p - y) ** 2, weights=w)),
                log_loss=float(np.average(-y * np.log(p) - (1 - y) * np.log(1 - p), weights=w)))


def prepare(offers):
    x = offers.copy()
    for c in ("observed_at", "commence_time"):
        x[c] = pd.to_datetime(x[c], utc=True)
    x["day"] = x.commence_time.dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()
    valid = (x.status.isin(["won", "lost"]) & (x.observed_at < x.commence_time)
             & x.line.mod(1).sub(0.5).abs().lt(1e-8))
    for c in ("consensus_probability", "book_probability"):
        valid &= x[c].between(0, 1, inclusive="neither") & np.isfinite(x[c])
    for c in ("over_decimal", "under_decimal"):
        valid &= x[c].gt(1) & np.isfinite(x[c])
    return x[valid].sort_values(["observed_at", "event_id", "book", "market", "player_key", "line"]).reset_index(drop=True)


def evaluate(offers, protocol=Protocol(), progress=None, specs=None):
    specs = registry() if specs is None else specs
    if offers.empty:
        return dict(groups=[], folds=[], candidate_count=len(specs), rule_count=len(specs) * len(protocol.thresholds))
    frame = prepare(offers)
    if frame.empty:
        return dict(groups=[], folds=[], candidate_count=len(specs), rule_count=len(specs) * len(protocol.thresholds))
    splits = list(split_dates(frame.day.min(), frame.day.max(), protocol))
    groups = []
    count_comparisons = max(1, frame.groupby(["sport", "market", "book"]).ngroups * len(specs) * len(protocol.thresholds))
    for key, group in frame.groupby(["sport", "market", "book"], sort=True):
        if progress:
            progress(f"Evaluating {' / '.join(key)}: {len(group)} settled offers")
        group_result = dict(sport=key[0], market=key[1], book=key[2], offers=len(group), games=group.event_id.nunique(),
                            model_covered=int(group.model_probability.notna().sum()), folds=[], trials=[], leaderboard=[],
                            status="insufficient_chronological_span", betting_authorized=False, expansion_authorized=False)
        collected, selected = {}, []
        for fold_index, boundaries in enumerate(splits):
            parts = {}
            for part in ("train", "calibration", "selection", "test"):
                parts[part] = group[(group.day >= boundaries[part + "_start"]) & (group.day < boundaries[part + "_end"])]
            test, select = parts["test"], parts["selection"]
            if test.empty or select.empty:
                continue
            check = pd.concat([select, test])
            trials = []
            predictions = {}
            for name, spec in specs.items():
                try:
                    with warnings.catch_warnings(), threadpool_limits(limits=1):
                        warnings.simplefilter("ignore", UserWarning)
                        predictions[name] = fit_predict(spec, parts["train"], parts["calibration"], check, protocol)
                except (ImportError, ValueError, ArithmeticError) as error:
                    group_result["trials"].append(dict(fold=fold_index, candidate=name, status="unavailable", reason=str(error)))
                    continue
                p_select = predictions[name][:len(select)]
                for threshold in protocol.thresholds:
                    ident = f"{name}/ev{threshold:g}"
                    m = metrics(pick(select, p_select, threshold, protocol), protocol)
                    trial = dict(fold=fold_index, candidate=name, threshold=threshold, rule=ident,
                                 status="evaluated", selection=m, probability=probability_metrics(select, p_select))
                    trials.append(trial)
                    group_result["trials"].append(trial)
            # This decision uses only the earlier selection block. Later test
            # outcomes cannot select the model, threshold, calibrator or features.
            eligible = [r for r in trials if r["selection"]["bets"] >= protocol.min_selection_bets
                        and r["selection"]["games"] >= protocol.min_selection_games and r["selection"]["profit"] > 0]
            winner = min(eligible, key=lambda r: (-r["selection"]["profit"], r["probability"]["brier"], r["rule"])) if eligible else None
            detail = dict(fold=fold_index, boundaries=boundaries, rows={k: len(v) for k, v in parts.items()},
                          selected_rule=winner["rule"] if winner else "no_bet", selection_profit=winner["selection"]["profit"] if winner else 0)
            for trial in trials:
                p_test = predictions[trial["candidate"]][len(select):]
                bets = pick(test, p_test, trial["threshold"], protocol)
                collected.setdefault(trial["rule"], []).append(bets)
                trial["test"] = metrics(bets, protocol, count_comparisons)
                trial["test_probability"] = probability_metrics(test, p_test)
                if winner is trial:
                    selected.append(bets)
                    detail["test"] = trial["test"]
            if winner is None:
                detail["test"] = metrics(test.iloc[:0], protocol)
            group_result["folds"].append(detail)
        for rule, bets in collected.items():
            joined = pd.concat(bets)
            group_result["leaderboard"].append(dict(rule=rule, test_blocks=len(bets), **metrics(joined, protocol, count_comparisons)))
        group_result["leaderboard"].sort(key=lambda r: (-r["profit"], r["rule"]))
        group_result["selected_walk_forward"] = metrics(pd.concat(selected) if selected else group.iloc[:0], protocol, count_comparisons)
        if group_result["folds"]:
            group_result["status"] = "development_only_no_execution_proof"
        groups.append(group_result)
    return dict(groups=groups, folds=splits, candidate_count=len(specs), rule_count=len(specs) * len(protocol.thresholds),
                simultaneous_comparisons=count_comparisons, usable_settled_offers=len(frame))


def pct(value):
    return "unknown" if value is None else f"{value:+.1%}"


def markdown(report):
    lines = ["# Model tournament — development research", "", f"Built {report['built_at']}. Protocol `{report['protocol_hash'][:12]}`.", "",
             f"{report['results']['candidate_count']} probability candidates × {len(report['protocol']['thresholds'])} EV thresholds = "
             f"{report['results']['rule_count']} rules per sport/market/book. Flat $1 comparisons; never deployed automatically.", "",
             "Chronological blocks: fit → embargo → calibrate → embargo → select → embargo → test. All dates are game dates in Eastern time.",
             "Model and threshold selected by greatest earlier selection-block dollar profit, subject to minimum bets/games; ties use probability error. No positive eligible result means no bet.", "",
             "**This history was previously inspected. These are reconstructed development results, not an untouched final test or evidence of account-level execution.**", "",
             "## Selection procedure on later games", "",
             "| Sport | Market | Book | Test blocks | Selected test bets | W–L | Paper profit | ROI | Status |",
             "|---|---|---|---:|---:|---|---:|---:|---|"]
    for g in report["results"]["groups"]:
        m = g["selected_walk_forward"]
        lines.append(f"| {g['sport']} | {g['market']} | {g['book']} | {len(g['folds'])} | {m['bets']} | {m['won']}–{m['lost']} | ${m['profit']:+.2f} | {pct(m['roi'])} | {g['status']} |")
    lines += ["", "## Exploratory leaders", "", "These leaders were identified after looking at test results. They are hypotheses for a NEW future test, not winners eligible for deployment.", ""]
    for g in report["results"]["groups"]:
        if not g["leaderboard"]:
            continue
        lines.append(f"### {g['sport']} / {g['market']} / {g['book']}")
        lines += ["", "| Rule | Test blocks | Bets | Profit | ROI | Exact closes | Later quotes | Worse | Unknown later quote |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for r in g["leaderboard"][:3]:
            lines.append(f"| {r['rule']} | {r['test_blocks']} | {r['bets']} | ${r['profit']:+.2f} | {pct(r['roi'])} | {r['exact_closes']} | {r['delayed_quotes']} | {r['worse_prices']} | {r['unknown_delayed_quotes']} |")
        lines.append("")
    lines += ["## Limits and economics", "", "- All candidates, failures, splits, metrics and thresholds are recorded in the JSON; nothing disappears because it performed badly.",
              "- The model families learn from saved probabilities, line and price inputs. This does not retrain every underlying player-stat model. Missing model probabilities fall back to consensus and coverage is recorded.",
              "- Only exact two-sided half-integer player lines with a sharp reference and a unique native game are eligible. Each sportsbook is evaluated separately. This version does not cover game spreads/totals or NCAA.",
              "- Late or conflicting quotes are excluded. Exact closes use the latest saved family snapshot before the earlier native/provider start. No estimated line conversions.",
              "- A later saved quote is only a delay stress test. Missing quotes remain unknown, not verified disappearances. Historical feeds cannot prove account-level availability.",
              "- Intervals cluster by game, require at least 10 games, and include a conservative Bonferroni comparison across the fixed search in the JSON. They do not undo earlier human inspection of this history.",
              "- Calibration uses different games from fitting. Embargoes reduce late-result leakage, but historical result-publication/revision times are not reconstructed; this remains development evidence.",
              "- No subscription change, staking authorization, market expansion or model promotion. The $30/month cost applies once to the whole operation; no supported monthly net-profit estimate is possible without forward volume and obtainable-price evidence.", ""]
    return "\n".join(lines)


def run(output=None):
    protocol = Protocol()
    specs = registry()
    settings = get_settings()
    sources = [Path(__file__), Path(tournament_data.__file__)] + [ROOT / "src" / p for p in (
        "sports_sniper/backtest.py", "sports_sniper/consensus.py", "sports_sniper/odds_math.py",
        "sports_sniper/normalize.py", "sports_sniper/settlement.py", "sports_sniper/providers/results.py",
        "sports_sniper/providers/models.py", "nba_props/model.py")]
    body = dict(version=VERSION, protocol=asdict(protocol), registry=specs, features=FEATURES,
                input_pricing_signature=__import__("sports_sniper.backtest", fromlist=["_signature"])._signature(settings),
                execution_books=settings.bet_books,
                libraries={p: package_version(p) for p in ("scikit-learn", "numpy", "pandas", "scipy", "lightgbm", "xgboost")},
                source_hashes={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    digest = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    path = Path(output) if output else ROOT / "reports" / "model_tournament_latest.json"
    # Publish the search specification BEFORE reading outcomes.
    path.parent.mkdir(parents=True, exist_ok=True)
    protocol_path = path.with_name(f"model_tournament_protocol_{digest[:12]}.json")
    if not protocol_path.exists():
        protocol_path.write_text(json.dumps(body, indent=2), encoding="utf-8")
    print("Loading saved quotes and existing forecasts (read-only; no API credits)", flush=True)
    offers, source = tournament_data.load(settings)
    snapshot = offers.to_json(orient="records", date_format="iso").encode()
    input_hash = hashlib.sha256(snapshot).hexdigest()
    input_path = path.with_name(f"model_tournament_input_{input_hash[:12]}.json.gz")
    if not input_path.exists():
        input_path.write_bytes(gzip.compress(snapshot, mtime=0))
    source.update(input_hash=input_hash, input_snapshot=str(input_path),
                  status_counts={} if offers.empty else offers.status.value_counts().to_dict())
    result = evaluate(offers, protocol, progress=lambda s: print(s, flush=True), specs=specs)
    changed = [p for p in sources if hashlib.sha256(p.read_bytes()).hexdigest() != body["source_hashes"][str(p.relative_to(ROOT))]]
    if changed:
        raise RuntimeError("Research sources changed during this run; rerun against a stable source version.")
    report = dict(built_at=datetime.now(timezone.utc).isoformat(), protocol_hash=digest, **body, source=source,
                  results=result, betting_authorized=False, expansion_authorized=False, actual_net_profit=None)
    encoded = json.dumps(report, indent=2, default=lambda v: v.isoformat() if hasattr(v, "isoformat") else v.item(), allow_nan=False)
    archive = path.with_name(f"model_tournament_run_{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}_{input_hash[:12]}_{digest[:12]}.json")
    with archive.open("x", encoding="utf-8") as stream:
        stream.write(encoded)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(encoded, encoding="utf-8")
    temporary.replace(path)
    path.with_suffix(".md").write_text(markdown(report), encoding="utf-8")
    print(f"Report: {path}", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", help="Research JSON report path; a Markdown report is written beside it")
    args = parser.parse_args()
    run(args.output)


if __name__ == "__main__":
    main()
