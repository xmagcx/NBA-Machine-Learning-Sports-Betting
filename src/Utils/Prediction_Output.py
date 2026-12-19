"""Common game results for machine and terminal consumers."""
from math import isfinite

import numpy as np
from colorama import Fore, Style

from src.Utils.Expected_Value import expected_value
from src.Utils.Kelly_Criterion import calculate_kelly_criterion


TOTAL_LABELS = ('UNDER', 'OVER', 'PUSH')
TOTAL_COLORS = dict(zip(TOTAL_LABELS, (Fore.MAGENTA, Fore.BLUE, Fore.YELLOW)))


def build_results(games, totals, home_odds, away_odds, moneyline_probs, total_probs):
    results = []
    for (home, away), total, home_line, away_line, ml, ou in zip(
        games, totals, home_odds, away_odds, moneyline_probs, total_probs, strict=True,
    ):
        ml, ou = np.asarray(ml), np.asarray(ou)
        # Legacy binary NN totals artifacts have no PUSH output.
        if ml.shape != (2,) or ou.shape not in ((2,), (3,)) or not all(isfinite(p) for p in (*ml, *ou)):
            raise ValueError('Invalid model probabilities for prediction output.')
        pick = int(np.argmax(ou))
        result = {
            'home_team': home, 'away_team': away,
            'winner': 'home' if np.argmax(ml) == 1 else 'away',
            'ou_pick': TOTAL_LABELS[pick], 'ou_value': float(total),
            'ou_confidence': round(float(ou[pick]) * 100, 1),
        }
        for side, line, probability in zip(('home', 'away'), (home_line, away_line), (ml[1], ml[0])):
            odds = (int(line) or None) if line else None
            result[f'{side}_confidence'] = round(float(probability) * 100, 1)
            result[f'{side}_team_odds'] = odds
            result[f'{side}_team_ev'] = float(expected_value(probability, odds)) if odds else None
        results.append(result)
    return results


def print_results(results, totals, moneyline_probs, kelly, *, winner_first):
    for game, total in zip(results, totals, strict=True):
        winner = game['winner']
        teams = []
        for side, color in (('home', Fore.GREEN), ('away', Fore.RED)):
            if not winner_first:
                color = Fore.GREEN if side == winner else Fore.RED
            team = f"{color}{game[f'{side}_team']}{Style.RESET_ALL}"
            if side == winner:
                team += f"{Fore.CYAN} ({game[f'{side}_confidence']}%){Style.RESET_ALL}"
            teams.append(team)
        if winner_first and winner == 'away':
            teams.reverse()
        label = game['ou_pick']
        print(f"{' vs '.join(teams)}: {TOTAL_COLORS[label]}{label} {Style.RESET_ALL}{total}"
              f"{Style.RESET_ALL}{Fore.CYAN} ({game['ou_confidence']}%){Style.RESET_ALL}")

    if kelly:
        print('------------Expected Value & Kelly Criterion-----------')
    else:
        print('---------------------Expected Value--------------------')
    for game, ml in zip(results, moneyline_probs, strict=True):
        for side, probability in (('home', ml[1]), ('away', ml[0])):
            odds = game[f'{side}_team_odds']
            ev = game[f'{side}_team_ev']
            ev = 0 if ev is None else ev
            color = Fore.GREEN if ev > 0 else Fore.RED
            fraction = calculate_kelly_criterion(odds, probability) if kelly and odds else 0
            suffix = f' Fraction of Bankroll: {fraction}%' if kelly else ''
            print(f"{game[f'{side}_team']} EV: {color}{ev}{Style.RESET_ALL}{suffix}")
