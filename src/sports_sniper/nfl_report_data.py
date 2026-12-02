"""Stored NFL packet readers and presentation, without Streamlit or link resolution."""
from datetime import date, datetime, timezone
from pathlib import Path
import pandas as pd
BOOK_NAME = {"fanduel":"FanDuel","draftkings":"DraftKings"}
STAT_NAME = {"receiving_yards":"receiving yards","receptions":"receptions","rushing_yards":"rushing yards","passing_yards":"passing yards"}

def packet_folder() -> Path:
    from nfl_ai_report.packets import OUT
    return OUT

def slate_of(path: Path) -> date | None:
    try:
        return date.fromisoformat(path.stem.rsplit("_", 1)[-1])
    except ValueError:
        return None

def list_packets(folder: Path) -> list[Path]:
    """Newest slate first."""
    return sorted((p for p in folder.glob("*.json") if slate_of(p)), key=slate_of, reverse=True)

def default_index(paths: list[Path], today: date) -> int:
    """The next slate from today on (the one to bet), else the latest."""
    ahead = [i for i, p in enumerate(paths) if slate_of(p) >= today]
    return ahead[-1] if ahead else 0

def started(game: dict, slate: date, now: datetime) -> bool:
    kickoff = game.get("kickoff_utc")
    if kickoff:
        return pd.Timestamp(kickoff) <= now
    return slate < now.astimezone(timezone.utc).date()

def _price(v) -> str:
    return "-" if v is None else f"{int(v):+d}"

def bet_rows(game: dict) -> list[dict]:
    """Every bet the packet shows for a game: both sides of each book's latest spread and total, and FanDuel's
    priced side of each prop. 'edge' holds what the link lookup needs."""
    away, home = game.get("away") or game["matchup"].split(" @ ")[0], game.get("home") or game["matchup"].split(" @ ")[-1]
    rows = []
    for book, b in (game.get("lines") or {}).items():
        line, links = b["latest"], b["latest"].get("links") or {}
        spread, total = line.get("home_spread"), line.get("total")
        sides = []
        if spread is not None:
            sides += [("spread", "home", spread, f"{home} {spread:+g}", line.get("home_price"), links.get("spread_home")),
                      ("spread", "away", -spread, f"{away} {-spread:+g}", line.get("away_price"), links.get("spread_away"))]
        if total is not None:
            sides += [("total", "over", total, f"Over {total:g}", line.get("over_price"), links.get("total_over")),
                      ("total", "under", total, f"Under {total:g}", line.get("under_price"), links.get("total_under"))]
        for stat, side, value, label, price, link in sides:
            rows.append({"Book": BOOK_NAME.get(book, book), "Bet": label, "Market": stat.title(), "Odds": _price(price),
                         "Seen": line.get("seen"), "edge": {"book": book, "stat": stat, "side": side, "line": value, "link": link,
                                                            "player": None}})
    for p in game.get("props_fanduel") or []:
        rows.append({"Book": "FanDuel", "Bet": f"{p['player']} {p['side_priced']} {p['line']:g} {STAT_NAME.get(p['stat'], p['stat'])}",
                     "Market": "Prop", "Odds": _price(p.get("price")), "Seen": None,
                     "Model projection": p.get("model_projection"),
                     "edge": {"book": "fanduel", "stat": p["stat"], "side": p["side_priced"], "line": p["line"], "link": p.get("link"),
                              "player": p.get("book_player") or p["player"]}})
    return rows

def game_text(packet: dict, game: dict) -> str:
    """The game's part of the packet text, without the slate header and the game heading."""
    from nfl_ai_report.packets import to_text
    lines = to_text({**packet, "games": [game]}).splitlines()[3:]
    return "\n".join(l for l in lines if not l.startswith("## "))
