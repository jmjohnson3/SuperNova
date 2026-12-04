# SuperNova phone app

The private app runs beside the Streamlit dashboard. It displays existing automatic
paper selections and records manual sportsbook price checks. It does not run paid
odds collection, change selection rules, authorize cash bets, or place wagers.

## Open and connect

The configured private URL is **https://josh.tailfedd80.ts.net:8443/**. The existing
dashboard remains on https://josh.tailfedd80.ts.net/.

1. Connect your phone to the same Tailscale network.
2. Open the phone app in Safari. Choose **Share → Add to Home Screen**.
3. Open the new SuperNova icon. In the existing dashboard's sidebar, expand
   **Connect phone app** and copy the pairing code into the app.
4. Open **Notifications & settings**, enable notifications, and allow the phone's
   prompt. Use **Send a test** to confirm an actual notification appears.
5. Select sports/books and quiet hours. The initial quiet window is 10 PM–8 AM
   in Denver time. Notifications begin with new selections after enabling them;
   old selections are not replayed as new alerts.

On iPhone, Web Push requires an installed Home Screen web app and iOS 16.4 or
later. Notification permission needs a user gesture. See
[Apple's Web Push documentation](https://developer.apple.com/documentation/usernotifications/sending-web-push-notifications-in-web-apps-and-browsers).

The PC and collection jobs must remain running. Push can arrive through the
phone's push service while the page is closed. Opening this private app and sending
receipt acknowledgements requires Tailscale connectivity. A successful server
test or accepted push does not prove a phone displayed it.

**Send a test** now saves a separate test record and shows its status under the
button. Push-service acceptance, a receipt from the phone, and opening the
notification are separate facts. Each test has its own notification tag, so a
previous test does not silently replace the next one. If sending fails, the app
saves a safe error code without subscription URLs or keys. Expired subscriptions
can be replaced by enabling notifications again.

The signing contact URI uses the HTTPS hostname without the app's `:8443` port:
the installed `py-vapid` strict validator rejects ports in the subject claim.
This leaves the app's URL, origin checks, signing key and existing device pairing
unchanged. The push-service audience is still derived from the subscription.
Regression tests exercise the actual signing and encryption library with only
the outbound HTTP request mocked.

## Dashboard views on the phone

The bottom navigation provides Prices, Forecasts, Ledger, More, and Settings.
**More** contains all 14 dashboard views: Opportunity Board, Predictions, NFL
Report, Longshot Hunter, Breakout Radar, Parlay Lab, Line Movement, Performance,
Paper Bets, Backtest, Model Comparison, Frozen Shortlist, Profit Audit, and
Arbitrage & Middles.

Forecasts and the ledger warm in the background at production startup and for
15 minutes after authenticated navigation. Forecasts have a dedicated read worker
so slow research views cannot queue ahead of them. Two other workers handle the
remaining views when opened; notification delivery has its own worker. Repeated
requests share the same in-progress calculation. The UI polls the selected view
while it loads and does not wait for other views before showing navigation.

Server snapshots refresh after 30 seconds for quote views and 120 seconds for
other views. Informational views can show a previous snapshot up to ten minutes
old during a refresh, labeled with its original time. Repeat visits also reuse
that snapshot in browser memory immediately. Quote views, Parlay Lab and Frozen
Shortlist wait for their current server snapshot; quote expiration and all
write-time checks still apply. Refresh errors remain visible. The service worker
does not cache API responses. Large responses use gzip, and the prices screen
renders 25 cards at a time. Concurrent price reloads share one request.

Mobile PostgreSQL reads use IPv4 directly when the configured host is localhost,
avoiding the measured two-second Windows connection fallback. Explicit host
addresses and remote database hosts are preserved, and IPv6-only installations
fall back to their configured host. Connections remain read-only, with five-second
connection and 15-second statement timeouts. The first forecast or radar read can
still take several seconds while Python imports and saved-data calculations run.
The read-only `scripts/profile_mobile_predictions.py` records cold and warm build
timings in `reports/mobile_prediction_profile_after.json`; it does not collect odds.

The tools menu groups views by finding prices, understanding forecasts, tracking
results, and comparing strategies. Forecast cards lead with the player or matchup;
game forecasts compare model spreads and totals with book lines, and prop cards
show the projection, line, over probability, and saved over/under odds when known.
Missing values stay unknown. **Details & source** retains the other fields.

Search and the **Show** selector narrow the loaded section. **More filters** adds
sport, sportsbook, statistic, outcome, strategy, and replay controls where those
fields exist. Filters are remembered per view for the current paired session and
can be reset. Lists show 25 records at a time and retain the full JSON export.
The paper ledger counts wins, losses, pushes, voids, pending and unknown outcomes
separately for the filtered records. It does not total profits across strategies.
Research notes, uncertainty, source times, and original/checked-price distinctions
remain available beside the saved results.

Current NBA/NFL prop cards on Prices, Opportunity Board and Longshot Hunter offer
**Add to slip**. This reads the current Parlay Lab list and requires the same
sport, game, player, market, side, line, book, and odds. A changed or unavailable
price prompts another review instead of silently adding a different selection.
Forecast and workload cards use **Find current prices**, which opens Parlay Lab
with a player search; this does not choose a side or add a bet automatically.
Expired board prices are hidden by default and cannot create a new paper entry.
Saving an entry uses the separate manual paper strategy; it does not change the
automatic strategy. Frozen Shortlist account checks require an explicit personal
confirmation and use the existing registered runtime.

Parlay Lab shows each exact pick's odds, model win probability, and saved stat
prediction. Filters narrow the book, game, statistic, side, and player. Missing
forecasts display a dash; NBA probabilities are priced at the selected threshold,
while NFL probability is displayed only when the saved forecast matches that line.
Forecasts must match the player, sport, statistic, and upcoming game time.

Parlay Lab keeps today's saved props visible even without paired reference prices.
Expired quotes remain unavailable for adding to a slip. **Refresh view** reloads
saved data for free; **Refresh odds** requests new provider prices.

**Add to slip** builds a draft at one sportsbook. The slip stays in this browser
tab across views and reloads, and clears when the device disconnects. On phones,
tap **Your slip** above the bottom navigation to expand it. Adding another side
or line for the same player statistic replaces the previous pick. Refreshing
reconciles picks with current quotes and marks missing selections unavailable.

**Open FanDuel** (or the selected book) rechecks quote expiration and newer event
observations, then opens a combined betslip when every leg has a supported saved
selection link. Otherwise, individual links and manual selection instructions
retain every pick. **Copy picks** provides a text fallback. The sportsbook may
reject a combination or change its price; review the full slip there. Opening
links neither places wagers nor records paper bets or account price checks.

The calculator separates model and market estimates and requires an entered
sportsbook price to show same-game EV. A missing model probability leaves the
combined model estimate unavailable. Backtest and Model Comparison show the
saved scheduled research reports; visiting them never runs model fitting or
changes registrations. Admin controls for rebuilding packets,
and running custom historical simulations remain in the original dashboard.

Verification commands for the new views:

```powershell
.venv\Scripts\python.exe -B scripts\check_mobile_panels.py
.venv\Scripts\python.exe -B -m pytest src\sports_sniper\test_mobile_panels.py -q -p no:cacheprovider
.venv\Scripts\python.exe -B -m pytest src\sports_sniper\test_mobile_parlay.py -q -p no:cacheprovider
.venv\Scripts\python.exe -B scripts\preview_parlay_lab.py
.venv\Scripts\python.exe -B scripts\preview_mobile_views.py
```

## Delivery and evidence

- The scheduled Sniper watcher attempts Discord delivery immediately after
  saving the scan, before frozen-trial reports, economics reports, or settlement.
- The phone app's independent worker checks for pending Discord and Web Push
  delivery every ten seconds. Cross-process locks prevent the watcher and this
  worker from concurrently sending the same channel's queue.
- Web Push has a separate per-device, per-paper-bet delivery log. It does not
  reuse or overwrite Discord's `alerted_at` field. Retries use backoff. Expired
  subscriptions are disabled on push-service HTTP 404/410 responses.
- A push must pass the existing alert EV gate and be an automatic, non-sample,
  non-replayed paper selection. The original quote must still be current, pregame,
  and within both the alert observation-age limit and sportsbook update-age limit.
  A newer event observation suppresses the older quote. This does not reprice or
  reselect an existing experiment's offer.
- Payload TTL ends at quote expiry or game start. Notifications received after
  expiry say the quote expired. Stable notification tags reduce duplicate displays
  if a network failure leaves delivery acceptance uncertain. Delivery is not
  guaranteed exactly once across a crash between sending and recording acceptance.
- Accepted, received, opened, failed, suppressed, and expired are distinct states.
  Quiet-hour suppression and failed attempts remain in the log.
- The Recent view shows up to 250 saved selections from the last 36 hours. An
  individual notification link can still open an older selection for review.
- Price checks save actual checking time, server recording time, exact displayed
  line and price, and available/changed/gone/suspended status. A changed line counts
  as the original offer being gone in the existing check ledger; it never becomes
  a successful check at the old line. Retries of the same submission do not add
  duplicate checks. These are user-entered checks, not automatically verified
  account availability and not actual wagers.
- These checks stay in the Sniper ledger and additive mobile tables. They do not
  silently satisfy another frozen experiment's registered execution gate.

## Running and installation

Dependencies are declared in `pyproject.toml`. From the repository root:

```powershell
.venv\Scripts\python.exe -m pip install -e .
.venv\Scripts\python.exe -B scripts\build_mobile_icons.py
.venv\Scripts\python.exe -B scripts\configure_sniper_mobile.py --origin https://josh.tailfedd80.ts.net:8443
.venv\Scripts\python.exe -B -m sports_sniper.mobile.app
```

The last command is preview mode: delivery is disabled. Use `--notify` for the
production worker. The server binds only to `127.0.0.1:8518`.

```powershell
tailscale serve --bg --https=8443 --yes http://127.0.0.1:8518
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\install_sniper_mobile.ps1 -StartNow
```

The `SuperNova-Mobile` scheduled task starts at logon and retries every five minutes
if the app exits. Its VBS launcher hides the console. Logs are in
`logs/sniper_mobile.log`. An existing listener on port 8518 prevents a second copy.
The machine must remain awake for scanning and delivery.

Pairing and VAPID secrets are in ignored `data/sniper/mobile/` files. Do not commit
or share them. Browser sessions use signed HTTP-only cookies; writes require the
app's own origin. The public shell contains no stored opportunities, and the
service worker never caches API responses. Pairing is required to read saved data.
Push subscription endpoints are restricted to known browser push services.

## Checks

**Refresh odds** is available above every tab. Choose a sport or all sports for
today (America/Denver). An authenticated, same-origin POST starts one background
job: NBA/NFL/MLB configured player props plus spreads/totals, and NCAA game lines.
The button shows progress, partial failures, confirmed credit usage and the
configured per-refresh limit. The existing credit reserve is enforced. No paid
request is sent without a provider quota balance; uncertain failures reserve
their possible cost and are not retried automatically. A two-minute cooldown and
cross-process locks prevent repeated taps/devices from duplicating collection.
GETs, opening tabs, reconnecting and normal auto-refresh never request paid odds.

Manual raw observations and job outcomes use additive `sniper_mobile_odds_*`
tables. They never enter the frozen experiment's Scan/PriceRow/EventSeen tables,
automatic paper bets, Discord alerts or account-check evidence. Price views merge
these observations for display and check source timestamps; missing and stale
prices cannot renew an earlier selection. Forecasts also show a separate latest
game-odds section. Forecast-time lines, locked decisions and historical reports
retain their original evidence. Completed collection invalidates price caches;
the open view reloads while preserving Parlay Lab's filters and slip.

`scripts/preview_mobile_refresh.py` exercises all 15 tabs with fake collection;
`test_mobile_refresh.py` tests provider failures, credit guards, concurrency and
preservation of the experiment tables against an HTTP fixture transport.

Parlay Lab defaults to all saved player props for today's games (America/Denver),
with FanDuel and DraftKings always present in its sportsbook selector. It includes
collected alternate lines, combinations and one-sided props without requiring
a strategy edge, a model forecast, or paired reference prices. The day query keeps
the latest exact selection per book/event/player/market/line/side; it excludes sample
data and future observations. It does not add markets to the paid collection plan.

Older and disappeared selections remain viewable with disabled add buttons.
Current prices still require the original quote freshness and latest-event checks,
including server revalidation before handoff. Separate filters show current prices
or all saved prices. The slip remains restricted to one sportsbook.

Independent-market probabilities require fresh paired quotes for the exact event
and line; they stay unknown when absent. Integer-line no-vig prices do not become
unconditional win probabilities without push evidence. Unsupported markets and
integer lines can be handed off at fresh prices, but combined calculations remain
disabled without evidence for correlations and the treatment of pushed legs.

The Today view reads saved schedules for the next 24 hours, forecast timestamps,
quote-update times, scanner timing constants and source-health reports. It does
not run a scan. Waiting for a planned window, missing fresh quotes during that
window, old heartbeats and explicit source failures are distinct. The legacy NBA
schedule may stop in the previous season; a disclosed fallback uses the saved
NBA game forecasts, which cannot establish completeness for unforecast games.

Pick cards put odds, stat prediction, model chance, independent-market chance and
quote age together. Quote age uses the book's update time. Locked paper decisions
that never stored a stat mean show it as missing; a newer forecast is not silently
substituted into the old decision. Parlay Lab can show the matching saved forecast
after its independent evidence read completes.

Model Comparison starts with paired prospective minutes, points and stat-mean
reports. It preserves each baseline, player-game/game count, RMSE/MAE and the
report's game-cluster uncertainty. Four-stat mean comparisons retain their 98.75%
intervals; other displayed intervals retain 95%. Exact-offer Brier results stay
separate by sportsbook, selection cohort and production version. Saved historical
comparisons remain below these sections. Missing scores are unknown, and none of
these app views promotes a model or authorizes wagers.

Price views use separate workers from saved research reports. Parlay Lab publishes
quotes first, then adds forecasts and correlation evidence from a separate worker.
API snapshots include queue, build, and evidence timings. Run
`scripts/profile_mobile_prices.py --label after` to measure loading alongside
concurrent research requests; this reads saved data and spends no Odds API credits.

While Parlay Lab is visible it checks saved scans every ten seconds (and resumes
on reconnect or foreground). A completed scan invalidates its thirty-second cache.
Filters, expanded controls and the draft slip survive refreshes. Changed prices
are disclosed, unavailable picks stay removable, and expiry is enforced by both
the phone and server. Enrichment never changes quote timestamps or refreshes expiry.
No background refresh requests sportsbook data, opens a sportsbook, or places a bet.

```powershell
.venv\Scripts\python.exe -B -m pytest src\sports_sniper\test_mobile.py -q -p no:cacheprovider
.venv\Scripts\python.exe -B scripts\preview_sniper_mobile.py
.venv\Scripts\python.exe -B -m shortlist_runtime verify
```

Browser QA uses a temporary database with hypothetical fixture prices, a separate
loopback port, and no notification worker. Screenshots go to
`reports/mobile_preview/`; they are not live betting evidence. It uses installed
Microsoft Edge via Playwright, which is a development-only dependency.

## Stop or remove

Disable the `SuperNova-Mobile` scheduled task and stop its app process to stop
background notifications. To remove only the phone app's private HTTPS route:

```powershell
tailscale serve --https=8443 off
```

The dashboard's existing port 443 route and all saved evidence remain in place.
