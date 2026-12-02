"""Shared forecast presentation, independent of the dashboard UI runtime."""
import pandas as pd
from sports_sniper.markets import book_label
SPORTS = {"nba":"NBA","nfl":"NFL","ncaaf":"NCAAF"}

def when(stamp) -> str:
    return pd.Timestamp(stamp).to_pydatetime().astimezone().strftime("%a %b %d, %I:%M %p").replace(" 0", " ")

def short(team: str, sport: str) -> str:
    """NBA teams by nickname (Indiana Pacers -> Pacers); college and NFL names as stored."""
    return team.split()[-1] if sport == "nba" and " " in team else team

def number(value, digits: int = 1) -> str:
    return "-" if pd.isna(value) else f"{value:.{digits}f}"

def spread_text(home: str, away: str, spread, sport: str = "") -> str:
    """A home spread as the favourite's line: -3.5 -> 'Home -3.5', +3.5 -> 'Away -3.5'."""
    if pd.isna(spread):
        return "-"
    if spread == 0:
        return "Pick'em"
    return f"{short(home if spread < 0 else away, sport)} -{abs(spread):.1f}"

def spread_lean(g) -> str:
    if pd.isna(g.spread_gap) or abs(g.spread_gap) < 0.05:
        return "-"
    team, line = (g.home, g.spread) if g.spread_gap > 0 else (g.away, -g.spread)
    return f"{short(team, g.sport)} {line:+.1f} (by {abs(g.spread_gap):.1f})"

def total_lean(g) -> str:
    if pd.isna(g.total_gap) or abs(g.total_gap) < 0.05:
        return "-"
    return f"{'Over' if g.total_gap > 0 else 'Under'} {g.total:.1f} (by {abs(g.total_gap):.1f})"

def games_table(games: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame([{"Sport": SPORTS.get(g.sport, g.sport.upper()), "Game": f"{g.away} at {g.home}", "Starts": when(g.start),
                          "Model spread": spread_text(g.home, g.away, -g.pred_margin, g.sport), "Line": spread_text(g.home, g.away, g.spread, g.sport),
                          "Spread lean": spread_lean(g), "Model total": number(g.pred_total), "Total line": number(g.total),
                          "Total lean": total_lean(g), "Line from": "-" if pd.isna(g.book) or not g.book else book_label(g.book),
                          "Forecast made": when(g.made_at), "Missing players": g.note or ""} for g in games.itertuples()])

def props_table(props: pd.DataFrame) -> pd.DataFrame:
    def chance(value) -> str:
        return "-" if pd.isna(value) else f"{value:.0%}"
    return pd.DataFrame([{"Sport": SPORTS.get(p.sport, p.sport.upper()), "Player": p.player, "Team": p.team, "Game": p.game,
                          "Starts": when(p.start), "Stat": p.stat, "Projection": number(p.projection),
                          "Likely range": "-" if pd.isna(p.low) or pd.isna(p.high) else f"{p.low:.1f} to {p.high:.1f}",
                          "Line": number(p.line), "Gap": "-" if pd.isna(p.gap) else f"{p.gap:+.1f}",
                          "Model: over": chance(p.model_over), "Market: over": chance(p.market_over),
                          "Line from": "-" if pd.isna(p.book) or not p.book else book_label(p.book),
                          "Forecast made": when(p.made_at)} for p in props.itertuples()])
