"""Read-only execution attribution; does not revise frozen evidence or approve bets."""
from collections import Counter
from datetime import datetime, timedelta, timezone
import json
import math
from statistics import mean, median

from sports_sniper.config import ROOT
from sports_sniper import shortlist_store as store, shortlist_registration as registration
from sports_sniper.shortlist_report import evidence_value
from nfl_pipeline.integrity import atomic_json

REPORT = ROOT / "reports/obtainable_profit_latest.json"


def number(value):
    try:
        n = float(value)
        return n if math.isfinite(n) else None
    except (ValueError, TypeError):
        return None


def stamp(value):
    if value is None:
        return None
    try:
        at = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return at.astimezone(timezone.utc) if at.tzinfo else None
    except (ValueError, TypeError):
        return None


def seconds(end, start):
    a, b = stamp(end), stamp(start)
    return (a-b).total_seconds() if a and b else None


def decimal(price):
    n = number(price)
    return 1 + (n/100 if n > 0 else 100/-n) if n is not None and abs(n) >= 100 else None


def average(values):
    values = [v for v in values if v is not None]
    return mean(values) if values else None


def total(values):
    values = [v for v in values if v is not None]
    return sum(values) if values else None


def calibration(records, probability="probability", outcome="outcome"):
    usable = [r for r in records if number(r.get(probability)) is not None
              and 0 <= float(r[probability]) <= 1 and r.get(outcome) in (0, 1)]
    bins = []
    for i in range(10):
        g = [r for r in usable if min(9, int(float(r[probability])*10)) == i]
        bins.append(dict(low=i/10, high=(i+1)/10, n=len(g), games=len({r["event_id"] for r in g}),
                         predicted=average([r[probability] for r in g]), observed=average([r[outcome] for r in g])))
    near = [r for r in usable if .55 <= r[probability] < .65]
    return dict(rows=len(usable), games=len({r["event_id"] for r in usable}), bins=bins,
                brier=average([(r[probability]-r[outcome])**2 for r in usable]),
                near_60_percent=dict(n=len(near), games=len({r["event_id"] for r in near}),
                    predicted=average([r[probability] for r in near]), observed=average([r[outcome] for r in near])),
                interpretation="Descriptive only; bins from the same game are correlated. No fitting or promotion.")


def audit_check(d, a, entry, source):
    """Revalidate clocks without replacing the saved first attempt or its payload."""
    o = d["payload"]["offer"]
    p = dict((entry or {}).get("payload") or {})
    if entry and not p:
        p = dict(status="unknown", reason="attempt_incomplete", timely=False)
    at = p.get("observed_at") if source == "public_feed" else (entry or {}).get("checked_at")
    delay = seconds(at, d["captured_at"])
    recorded = (entry or {}).get("recorded_at")
    recording = seconds(recorded, at)
    errors = []
    claims_usable = p.get("timely") or p.get("status") in ("available", "not_listed", "disappeared", "suspended", "changed_line")
    if claims_usable and (delay is None or not 0 <= delay <= 300 or recording is None or not 0 <= recording <= 300
              or not stamp(recorded) or stamp(recorded) >= stamp(o["commence_time"])):
        errors.append("check_clock_invalid_or_late")
    if source == "public_feed" and p.get("status") in ("available", "not_listed", "suspended", "changed_line"):
        from nba_props.fanduel_live import receipt_reason
        receipts = p.get("receipts") or []
        if len(receipts) != 2:
            errors.append("two_current_receipts_required")
        for r in receipts:
            when = stamp(at)
            reason = receipt_reason(r, when) if when else "missing_observation_clock"
            if reason:
                errors.append(reason)
            if not stamp(r.get("requested_at")) or stamp(r["requested_at"]) < stamp(d["captured_at"]):
                errors.append("receipt_before_capture")
    if errors:
        p.update(timely=False)
    return p, dict(check_at=at, check_delay_seconds=delay,
                   queue_seconds=seconds((entry or {}).get("attempted_at"), d["captured_at"]),
                   recording_seconds=recording, audit_errors=sorted(set(errors)))


def receipt_diagnostics(attempts):
    """One cached HTTP page can affect many players; count it once as a receipt."""
    receipts = {}
    for attempt in attempts:
        payload = attempt.get("payload") or {}
        for r in payload.get("receipts", []):
            key = r.get("snapshot_file") or (r.get("body_sha256"), r.get("requested_at"), r.get("path"))
            value = receipts.setdefault(key, dict(path=r.get("path"), requested_at=r.get("requested_at"),
                received_at=r.get("received_at"), server_date=r.get("server_date"),
                cache_age_seconds=number(r.get("cache_age_seconds")),
                server_age_seconds=seconds(r.get("received_at"), r.get("server_date")),
                request_seconds=seconds(r.get("received_at"), r.get("requested_at")), affected_decisions=set()))
            value["affected_decisions"].add(attempt["decision_id"])
    from nba_props.fanduel_live import MAX_RESPONSE_AGE
    rows = []
    for r in receipts.values():
        rows.append(dict(r, affected_decisions=len(r["affected_decisions"]),
            stale=bool(r["server_age_seconds"] is not None and r["server_age_seconds"] > MAX_RESPONSE_AGE
                       or r["cache_age_seconds"] is not None and r["cache_age_seconds"] > MAX_RESPONSE_AGE)))
    return dict(unique_http_receipts=len(rows), stale_http_receipts=sum(r["stale"] for r in rows),
                maximum_registered_age_seconds=MAX_RESPONSE_AGE, receipts=rows,
                note="Shared receipts correlate player checks. Stale caches remain unknown; the freshness rule is unchanged.")


def build(conn, doc, now):
    decisions = store.rows(conn, "SELECT * FROM decisions WHERE registration=? ORDER BY id", (doc["sha256"],))
    closes = {r["decision_id"]: r["payload"] for r in store.rows(conn, "SELECT * FROM closes")}
    results = {r["decision_id"]: r["payload"] for r in store.rows(conn, "SELECT * FROM results")}
    public = {(r["decision_id"], r["side"]): r for r in store.rows(conn,
        "SELECT a.*,o.recorded_at,o.payload FROM attempts a LEFT JOIN observations o ON a.id=o.attempt_id ORDER BY a.id")}
    account = {}
    for r in store.rows(conn, "SELECT * FROM account_checks ORDER BY id"):
        account.setdefault((r["decision_id"], r["side"]), r)
    records, probabilities = [], []
    for d in decisions:
        o = d["payload"]["offer"]
        result, close = results.get(d["id"]), closes.get(d["id"], {})
        valid_close = (close.get("method") == "observed_exact" and not close.get("estimated")
                       and number(close.get("probability_over")) is not None and 0 <= close["probability_over"] <= 1
                       and close.get("line") == o["line"] and stamp(close.get("observed_at"))
                       and stamp(d["captured_at"]) < stamp(close["observed_at"]) < stamp(o["commence_time"]))
        safe_close = close if valid_close else {}
        for arm, a in d["payload"]["arms"].items():
            y = int(result["status"] == "won") if result and result.get("status") in ("won", "lost") else None
            probabilities.append(dict(market=d["market"], arm=arm, event_id=d["event_id"], selected=a["selected"],
                                      probability=a.get("probability_over"), outcome=y))
            if not a["selected"]:
                continue
            side = a["side"]
            original = float(o[f"{side}_decimal"])
            win = (y == 1) == (side == "over") if y is not None else None
            original_profit = original-1 if win else -1.0 if win is False else None
            cp = safe_close.get("probability_over")
            cp = (cp if side == "over" else 1-cp) if cp is not None else None
            for source, checks in (("public_feed", public), ("account", account)):
                entry = checks.get((d["id"], side))
                check, timing = audit_check(d, a, entry, source)
                v = evidence_value(d, arm, check, result, safe_close)
                checked = decimal(check.get("price"))
                available = bool(check.get("timely") and check.get("status") == "available"
                                 and check.get("line") == o["line"] and checked is not None)
                eligible_check_ev = a["probability"]*checked-1 if available else None
                # Realized comparison uses the SAME settled selections, including verified no-trades.
                checked_profit = v["profit"] if original_profit is not None else None
                records.append(dict(experiment=doc["name"], registration=doc["sha256"], decision_id=d["id"],
                    sport="nba", book="fanduel", market=d["market"], arm=arm, source=source, event_id=d["event_id"],
                    player=o["player"], side=side, line=o["line"], original_decimal=original, checked_decimal=checked,
                    captured_at=d["captured_at"], quote_observed_at=o["observed_at"], tip=o["commence_time"],
                    capture_delay_seconds=seconds(d["captured_at"], o["observed_at"]),
                    book_age_at_capture_seconds=seconds(d["captured_at"], o.get("book_updated_at")),
                    reference_age_at_capture_seconds=seconds(d["captured_at"], o.get("reference_updated_at")),
                    check_due=stamp(d["captured_at"])+timedelta(seconds=300) <= now,
                    attempted=entry is not None, raw_status=check.get("status", "not_checked"),
                    reason=check.get("reason") or v["reason"], assessment=v["reason"],
                    timely=bool(check.get("timely")), available=available, retained=v["executed"],
                    worse=bool(available and checked < original), unknown=not v["known"],
                    original_model_ev=a["probability"]*original-1, checked_model_ev=eligible_check_ev,
                    slippage_ev=eligible_check_ev-(a["probability"]*original-1) if available else None,
                    original_close_ev=cp*original-1 if cp is not None else None,
                    checked_close_ev=cp*checked-1 if cp is not None and available else None,
                    benchmark_revision_ev=(cp-a["probability"])*checked if cp is not None and available else None,
                    exact_close=bool(valid_close), close_due=stamp(o["commence_time"])+timedelta(minutes=15) <= now,
                    close_observed_at=close.get("observed_at"), original_profit=original_profit,
                    checked_profit=checked_profit, paired_original_profit=original_profit if checked_profit is not None else None,
                    paired_profit_change=checked_profit-original_profit if checked_profit is not None else None,
                    actual_profit=None, **timing))
    groups = []
    for market in sorted({r["market"] for r in probabilities}):
        for arm in sorted({r["arm"] for r in probabilities}):
            probs = [r for r in probabilities if r["market"] == market and r["arm"] == arm]
            for source in ("public_feed", "account"):
                rows = [r for r in records if (r["market"], r["arm"], r["source"]) == (market, arm, source)]
                due = [r for r in rows if r["check_due"]]
                closed = [r for r in rows if r["close_due"]]
                delays = [r["check_delay_seconds"] for r in rows if r["check_delay_seconds"] is not None]
                paired = [r for r in rows if r["checked_profit"] is not None]
                groups.append(dict(sport="nba", book="fanduel", market=market, arm=arm, source=source,
                    selected=len(rows), games=len({r["event_id"] for r in rows}), attempts=sum(r["attempted"] for r in rows),
                    checks_due=len(due), missing_checks=sum(not r["attempted"] for r in due),
                    unknown_or_late=sum(r["unknown"] for r in due), available=sum(r["available"] for r in rows),
                    retained=sum(r["retained"] for r in rows), worse=sum(r["worse"] for r in rows),
                    check_coverage=sum(not r["unknown"] for r in due)/len(due) if due else None,
                    close_due=len(closed), exact_closes=sum(r["exact_close"] for r in closed),
                    exact_close_coverage=sum(r["exact_close"] for r in closed)/len(closed) if closed else None,
                    paper_settled=sum(r["original_profit"] is not None for r in rows),
                    original_paper_profit=total([r["original_profit"] for r in rows]),
                    checked_settled=len(paired), checked_paper_profit=total([r["checked_profit"] for r in paired]),
                    paired_original_profit=total([r["original_profit"] for r in paired]),
                    paired_profit_change=total([r["paired_profit_change"] for r in paired]),
                    paired_closes=sum(r["checked_close_ev"] is not None for r in rows),
                    mean_original_model_ev_on_checked=average([r["original_model_ev"] for r in rows if r["available"]]),
                    mean_checked_model_ev=average([r["checked_model_ev"] for r in rows]),
                    mean_slippage_ev=average([r["slippage_ev"] for r in rows]),
                    mean_checked_close_ev=average([r["checked_close_ev"] for r in rows]),
                    median_check_seconds=median(delays) if delays else None,
                    reasons=dict(Counter(r["reason"] for r in rows)),
                    calibration_all=calibration(probs), calibration_selected=calibration([r for r in probs if r["selected"]])))
    return dict(built_at=now.isoformat(), experiment=doc["name"], registration=doc["sha256"], captured=len(decisions),
                status="ok", groups=groups, records=records, betting_authorized=False,
                receipt_diagnostics=receipt_diagnostics(public.values()),
                costs=dict(monthly_subscription=30.0, source="user-reported $30/month", actual_invoices_verified=False,
                           actual_wager_profit=None, actual_net_profit=None,
                           note="Charge once for the operation, never per arm. Paper arms overlap and must not be summed. "
                                "A full-cycle scenario is gross paper profit minus $30; this is not actual net profit."))


def legacy_summary(path):
    if not path.exists():
        return dict(status="unavailable", groups=[])
    report = json.loads(path.read_text(encoding="utf-8"))
    groups = []
    for cohort, value in report.get("cohorts", {}).items():
        for key, g in value.get("groups", {}).items():
            records = [r for r in value.get("records", []) if f"{r['sport']}:{r['market']}" == key]
            for book in sorted({r["book"] for r in records}):
                part = [r for r in records if r["book"] == book]
                original = lambda r: (decimal(r["original_price"])-1 if r["verified_result"] == "win" else -1.0
                    if r["verified_result"] == "loss" else 0.0 if r["verified_result"] == "push" else None)
                paired = [r for r in part if r.get("paper_profit_at_observed_price") is not None
                          and decimal(r.get("original_price")) is not None and original(r) is not None]
                groups.append(dict(observer=cohort, book=book, market=key, attempts=len(part),
                    available=sum(r["available"] for r in part), worse=sum(r["price_change"] == "worse" for r in part),
                    reasons=dict(Counter(r["reason"] for r in part)),
                    exact_closes=sum(r["exact_close"] for r in part),
                    paired_closes=sum(r["checked_price_close_ev"] is not None for r in part),
                    original_paper_profit=total([original(r) for r in part if decimal(r.get("original_price")) is not None]),
                    checked_public_profit=total([r["paper_profit_at_observed_price"] for r in paired]),
                    paired_original_profit=total([original(r) for r in paired]), paired_settled=len(paired),
                    mean_slippage_ev=average([r["slippage_ev"] for r in part]),
                    median_queue_seconds=median([r["queue_seconds"] for r in part if r["queue_seconds"] is not None])
                        if any(r["queue_seconds"] is not None for r in part) else None))
    return dict(status="ok", built_at=report.get("built_at"), groups=groups,
                note="Separate observer cohorts; repeated alerts may overlap. Never pool their profits or counts.")


def run(now=None):
    now = now or datetime.now(timezone.utc)
    doc = registration.active()
    if doc is None:
        return dict(status="not_registered")
    conn = store.connect(readonly=True)
    try:
        conn.execute("BEGIN")
        report = build(conn, doc, now)
    finally:
        conn.close()
    report["legacy"] = legacy_summary(ROOT / "reports/price_survival_review_latest.json")
    atomic_json(REPORT, report)
    lines = ["# Obtainable-price profit audit", "", "Paper research only. Unknown checks remain unknown. No actual profit inferred.", "",
             f"Updated {report['built_at']}; {report['captured']} offers.", "",
             "| Market / arm | Check source | Selected | Available | Missing due | Unknown/late due | Worse | Exact / due closes | Paper profit | Checked profit (paired count) |",
             "|---|---|---:|---:|---:|---:|---:|---|---:|---|"]
    money = lambda n: f"${n:+.2f}" if n is not None else "unknown"
    for g in report["groups"]:
        lines.append(f"| {g['market']} / {g['arm']} | {g['source']} | {g['selected']} | {g['available']} | {g['missing_checks']} | "
                     f"{g['unknown_or_late']} | {g['worse']} | {g['exact_closes']} / {g['close_due']} | {money(g['original_paper_profit'])} | "
                     f"{money(g['checked_paper_profit'])} ({g['checked_settled']}) |")
    lines += ["", report["costs"]["note"], "", "Full per-offer attribution and calibration bins are in the adjacent JSON. "
              "Closing consensus is a benchmark, not known truth. Public-feed observations are not account availability."]
    REPORT.with_suffix(".md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    result = run()
    print(json.dumps({k: result.get(k) for k in ("status", "captured", "built_at")}))
