from datetime import date
import json
import os
import sys
from math import isfinite
from pathlib import Path
from flask import Flask, render_template,jsonify
from functools import lru_cache
import subprocess, requests, time


@lru_cache()
def fetch_fanduel(ttl_hash=None):
    del ttl_hash
    return fetch_game_data(sportsbook="fanduel")

@lru_cache()
def fetch_draftkings(ttl_hash=None):
    del ttl_hash
    return fetch_game_data(sportsbook="draftkings")

@lru_cache()
def fetch_betmgm(ttl_hash=None):
    del ttl_hash
    return fetch_game_data(sportsbook="betmgm")

REPO_ROOT = Path(__file__).resolve().parents[1]
PREDICTION_TIMEOUT = 60


def _finite_number(value):
    return type(value) in (int, float) and isfinite(value)


def _template_predictions(payload):
    if type(payload['version']) is not int or payload['version'] != 1:
        raise ValueError('Unsupported prediction version')
    rows = payload['models']['xgboost']
    if not isinstance(rows, list):
        raise ValueError('Expected XGBoost prediction list')

    games = {}
    for row in rows:
        home, away = row['home_team'], row['away_team']
        if (not all(isinstance(team, str) and team.strip() for team in (home, away)) or home == away
                or row['winner'] not in ('home', 'away') or row['ou_pick'] not in ('UNDER', 'OVER', 'PUSH')
                or not _finite_number(row['ou_value'])):
            raise ValueError('Invalid matchup or pick')
        fields = ['home_team', 'away_team', 'ou_pick', 'ou_value']
        for key in ('home_confidence', 'away_confidence', 'ou_confidence'):
            if not _finite_number(row[key]) or not 0 <= row[key] <= 100:
                raise ValueError('Invalid confidence')
            fields.append(key)
        for side in ('home', 'away'):
            odds_key, ev_key = f'{side}_team_odds', f'{side}_team_ev'
            odds, ev = row[odds_key], row[ev_key]
            if odds is None:
                if ev is not None:
                    raise ValueError('Expected null EV without odds')
            elif type(odds) is not int or not odds or not _finite_number(ev):
                raise ValueError('Invalid odds or EV')
            fields.extend((odds_key, ev_key))
        key = f'{away}:{home}'
        if key in games:
            raise ValueError('Duplicate matchup')
        games[key] = {field: row[field] for field in fields}
    return games


def fetch_game_data(sportsbook="fanduel"):
    cmd = [sys.executable, str(REPO_ROOT / 'main.py'), '-xgb', f'-odds={sportsbook}', '--json']
    schedule = os.environ.get('NBA_SCHEDULE_PATH', '').strip()
    if schedule:
        cmd.extend(['--schedule', str(REPO_ROOT / schedule)])
    try:
        result = subprocess.run(
            cmd, cwd=REPO_ROOT, timeout=PREDICTION_TIMEOUT, stdin=subprocess.DEVNULL,
            capture_output=True, encoding='utf-8', check=True,
        )
        return _template_predictions(json.loads(result.stdout))
    except (OSError, subprocess.SubprocessError, ValueError, TypeError, KeyError, OverflowError):
        app.logger.warning("Predictions unavailable for %s.", sportsbook)
        return {}


def get_ttl_hash(seconds=600):
    """Return the same value withing `seconds` time period"""
    return round(time.time() / seconds)


app = Flask(__name__)
app.jinja_env.add_extension('jinja2.ext.loopcontrols')


@app.route("/")
def index():
    fanduel = fetch_fanduel(ttl_hash=get_ttl_hash())
    draftkings = fetch_draftkings(ttl_hash=get_ttl_hash())
    betmgm = fetch_betmgm(ttl_hash=get_ttl_hash())

    return render_template('index.html', today=date.today(), data={"fanduel": fanduel, "draftkings": draftkings, "betmgm": betmgm})




def _rapidapi_headers():
    api_key = os.environ.get("RAPIDAPI_KEY", "").strip()
    if not api_key:
        return None
    return {
        "x-rapidapi-key": api_key,
        "x-rapidapi-host": "tank01-fantasy-stats.p.rapidapi.com"
    }


def _rapidapi_unavailable():
    return jsonify({'success': False, 'error': 'RapidAPI is not configured.'}), 503


def get_player_data(team_abv, headers):
    """Fetch player data for a given team abbreviation"""
    url = "https://tank01-fantasy-stats.p.rapidapi.com/getNBATeamRoster"
    querystring = {"teamAbv": team_abv}
    
    try:
        response = requests.get(url, headers=headers, params=querystring)
        data = response.json()
        
        if data.get('statusCode') == 200:
            formatted_players = []
            roster = data.get('body', {}).get('roster', [])
            
            for player in roster:
                # Format injury status
                injury_status = "Healthy"
                if player.get('injury'):
                    injury_info = player['injury']
                    if injury_info.get('designation'):
                        injury_status = injury_info['designation']
                        if injury_info.get('description'):
                            injury_status += f" - {injury_info['description']}"
                
                formatted_player = {
                    'name': player.get('longName'),
                    'shortName': player.get('shortName'),
                    'headshot': player.get('nbaComHeadshot'),
                    'injury': injury_status,
                    'position': player.get('pos'),
                    'height': player.get('height'),
                    'weight': player.get('weight'),
                    'college': player.get('college'),
                    'experience': player.get('exp'),
                    'jerseyNum': player.get('jerseyNum'),
                    'playerId': player.get('playerID'),
                    'birthDate': player.get('bDay')
                }
                formatted_players.append(formatted_player)
            
            return {
                'success': True,
                'players': formatted_players
            }
        
        return {
            'success': False,
            'error': 'Failed to fetch team data'
        }
        
    except Exception as e:
        print(f"Error in get_player_data: {str(e)}")
        return {
            'success': False,
            'error': str(e)
        }


@app.route("/team-data/<team_name>")
def team_data(team_name):
    # Convert full team name to abbreviation using the existing dictionary
    team_abv = team_abbreviations.get(team_name)
    
    if not team_abv:
        return jsonify({
            'success': False,
            'error': f'Team abbreviation not found for {team_name}'
        })
    
    headers = _rapidapi_headers()
    if headers is None:
        return _rapidapi_unavailable()

    # Fetch and return the player data
    result = get_player_data(team_abv, headers)
    return jsonify(result)


    
@app.route("/player-stats/<player_id>")
def player_stats(player_id):
    headers = _rapidapi_headers()
    if headers is None:
        return _rapidapi_unavailable()
    
    # First get player info
    info_url = "https://tank01-fantasy-stats.p.rapidapi.com/getNBAPlayerInfo"
    info_querystring = {"playerID": player_id}
    
    # Then get game stats
    games_url = "https://tank01-fantasy-stats.p.rapidapi.com/getNBAGamesForPlayer"
    games_querystring = {
        "playerID": player_id,
        "season": "2024",
    }
    
    try:
        # Get both responses
        info_response = requests.get(info_url, headers=headers, params=info_querystring)
        games_response = requests.get(games_url, headers=headers, params=games_querystring)
        
        info_data = info_response.json()
        games_data = games_response.json()
        
        if info_data.get('statusCode') == 200 and games_data.get('statusCode') == 200:
            # Process games data
            games = list(games_data['body'].values())
            games.sort(key=lambda x: x['gameID'], reverse=True)
            recent_games = games[:10]
            
            # Get player info
            player_info = info_data['body']
            
            # Format injury info
            injury_status = "Healthy"
            if player_info.get('injury'):
                injury_info = player_info['injury']
                injury_status = injury_info

            # Combine and return all data
            return jsonify({
                'success': True,
                'games': recent_games,
                'player': {
                    'name': player_info.get('longName'),
                    'position': player_info.get('pos'),
                    'number': player_info.get('jerseyNum'),
                    'height': player_info.get('height'),
                    'weight': player_info.get('weight'),
                    'team': player_info.get('team'),
                    'college': player_info.get('college'),
                    'experience': player_info.get('exp'),
                    'headshot': player_info.get('nbaComHeadshot'),
                    'injury': injury_status
                }
            })
            
        return jsonify({
            'success': False,
            'error': 'Failed to fetch player data'
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        })

        
team_abbreviations = {
    'Orlando Magic': 'ORL',
    'Minnesota Timberwolves': 'MIN',
    'Miami Heat': 'MIA',
    'Boston Celtics': 'BOS',
    'LA Clippers': 'LAC',
    'Denver Nuggets': 'DEN',
    'Detroit Pistons': 'DET',
    'Atlanta Hawks': 'ATL',
    'Cleveland Cavaliers': 'CLE',
    'Toronto Raptors': 'TOR',
    'Washington Wizards': 'WAS',
    'Phoenix Suns': 'PHO',
    'San Antonio Spurs': 'SA',
    'Chicago Bulls': 'CHI',
    'Charlotte Hornets': 'CHA',
    'Philadelphia 76ers': 'PHI',
    'New Orleans Pelicans': 'NO',
    'Sacramento Kings': 'SAC',
    'Dallas Mavericks': 'DAL',
    'Houston Rockets': 'HOU',
    'Brooklyn Nets': 'BKN',
    'New York Knicks': 'NY',
    'Utah Jazz': 'UTA',
    'Oklahoma City Thunder': 'OKC',
    'Portland Trail Blazers': 'POR',
    'Indiana Pacers': 'IND',
    'Milwaukee Bucks': 'MIL',
    'Golden State Warriors': 'GS',
    'Memphis Grizzlies': 'MEM',
    'Los Angeles Lakers': 'LAL'
}
