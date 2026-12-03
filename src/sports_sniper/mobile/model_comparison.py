"""Present existing paired prospective reports; never fit, rank, or promote models."""
import math
from sports_sniper.normalize import parse_time


def number(value):
    return f'{value:.3f}' if isinstance(value,(int,float)) and math.isfinite(value) else 'Unknown'


def interval(value):
    value = value or {}
    bounds = value.get('game_cluster_95_percent') or value.get('game_cluster_98_75_percent') or [value.get('lower'),value.get('upper')]
    if len(bounds)==2 and all(isinstance(x,(int,float)) and math.isfinite(x) for x in bounds):
        return f'{bounds[0]:+.3f} to {bounds[1]:+.3f}'
    return 'Not enough games for an interval' if value.get('status')=='fewer_than_20_games' else 'Unknown'


def sections(now, load_report):
    stats, probabilities = [], []
    specs = [
        ('Minutes evidence','Minutes','nba_evidence_minutes_latest.json','primary','Original minutes model','paired_minutes_gain'),
        ('Role-aware points','Points','nba_role_points_latest.json','accuracy_vs_production','Production','mse_gain'),
        ('Shot opportunity','Points','nba_shot_opportunity_latest.json','accuracy.points','Role-aware points parent','mse_gain'),
    ]
    for name, stat, filename, path, baseline, gain in specs:
        data = load_report(filename) or {}
        built = parse_time(data.get('built_at'))
        valid = built is not None and built<=now
        group = data
        for key in path.split('.'): group = group.get(key,{})
        if not valid: group = {}
        uncertainty = data.get(gain) if gain=='paired_minutes_gain' and valid else group.get(gain)
        stats.append({'Model':name,'Sport':'NBA','Stat':stat,'Baseline':baseline,
            'Games':group.get('games'), 'Player-games':group.get('player_games'),
            'Candidate MAE':number(group.get('candidate',{}).get('mae')),
            'Baseline MAE':number(group.get('parent',{}).get('mae')),
            'Candidate RMSE':number(group.get('candidate',{}).get('rmse')),
            'Baseline RMSE':number(group.get('parent',{}).get('rmse')),
            '95% gain interval':interval(uncertainty),
            'Interval measures':'Baseline minus candidate '+('MAE (minutes)' if stat=='Minutes' else 'squared error (points²)'),
            'Evidence':'Prospective paired games',
            'Report status':('Report unavailable' if not valid else 'Saved report over 48h old' if (now-built).total_seconds()>172800 else data.get('status','Unknown')),
            'Report saved':built.isoformat() if valid else None,
            'Excluded / pending':data.get('exclusions',data.get('settlement_exclusions',{})) if valid else {},
            'Probability accuracy':'Separate exact-offer comparison below' if stat=='Points' else 'Not a probability model',
            'Decision':'Research only; no automatic promotion'})
    prop_report=load_report('nba_evidence_props_latest.json') or {}
    built=parse_time(prop_report.get('built_at'))
    if built and built<=now:
        for stat,group in prop_report.get('groups',{}).items():
            primary=group.get('primary',{})
            stats.append({'Model':'Minutes-to-stats challenger','Sport':'NBA',
                'Stat':{'pts':'Points','reb':'Rebounds','ast':'Assists','fg3m':'Threes'}.get(stat,stat),
                'Baseline':'Original prop forecast','Games':primary.get('games'),'Player-games':primary.get('player_games'),
                'Candidate MAE':number(primary.get('candidate',{}).get('mae')),'Baseline MAE':number(primary.get('parent',{}).get('mae')),
                'Candidate RMSE':number(primary.get('candidate',{}).get('rmse')),'Baseline RMSE':number(primary.get('parent',{}).get('rmse')),
                '98.75% gain interval':interval(group.get('paired_mse_gain')),
                'Interval measures':'Baseline minus candidate squared error; adjusted for four statistics',
                'Report saved':built.isoformat(),'Report status':'Saved report over 48h old' if (now-built).total_seconds()>172800 else prop_report.get('status'),
                'Probability accuracy':'Not calibrated by this mean-only experiment',
                'Decision':'Research only; no automatic promotion'})
    for name, filename in [('Role-aware points','nba_role_points_linked_offers_latest.json'),
                            ('Shot opportunity','nba_shot_opportunity_latest.json')]:
        data=load_report(filename) or {}; built=parse_time(data.get('built_at'))
        valid=built is not None and built<=now
        versions=data.get('probabilities_by_production_version') or {'Saved production versions pooled':data.get('probabilities',{})}
        before=len(probabilities)
        for version,books in (versions if valid else {}).items():
            for book,groups in books.items():
                for cohort in ('all_identical_offers','candidate_selected'):
                    group=groups.get(cohort)
                    if not group: continue
                    metric=group.get('probability',{})
                    probabilities.append({'Model':name,'Sport':'NBA','Stat':'Points','Book':book,
                        'Cohort':'All identical offers' if cohort=='all_identical_offers' else 'Selected by fixed candidate rules',
                        'Production version':version,'Games':group.get('games'),'Player-games':group.get('player_games'),
                        'Offers':group.get('offers'),'Candidate Brier':number(metric.get('candidate',{}).get('brier')),
                        'Production Brier':number(metric.get('production',{}).get('brier')),
                        'Market Brier':number(metric.get('market',{}).get('brier')),
                        '95% gain vs production':interval(group.get('brier_gain_vs_production')),
                        '95% gain vs market':interval(group.get('brier_gain_vs_market')),
                        'Calibration bins':{key:value.get('calibration',[]) for key,value in metric.items()},
                        'Report saved':built.isoformat(),'Report status':'Saved report over 48h old' if (now-built).total_seconds()>172800 else data.get('status','Unknown'),
                        'Decision':'Research only; account execution is not established'})
        if len(probabilities)==before:
            probabilities.append({'Model':name,'Sport':'NBA','Stat':'Points','Games':0 if valid else None,
                'Offers':0 if valid else None,'Candidate Brier':'Unknown','Production Brier':'Unknown','Market Brier':'Unknown',
                'Evidence':'No settled identical offers in this saved report' if valid else 'Report unavailable',
                'Report saved':built.isoformat() if valid else None,'Decision':'Keep collecting; no probability improvement established'})
    return [dict(title='Prospective forecast accuracy',rows=stats,kind='model_accuracy',
            note='Each candidate is paired with its named baseline on the same games. Lower MAE/RMSE is better. Positive gain favors the candidate; uncertainty keeps all forecasts from a game together. Different rows may cover different periods.'),
            dict(title='Prospective probability accuracy',rows=probabilities,kind='model_probability',
            note='Lower Brier is better. Sportsbooks, production versions and selection cohorts stay separate. Market probabilities are a benchmark to test. Missing scores and uncertainty remain unknown; accuracy does not verify obtainable profit.')]
