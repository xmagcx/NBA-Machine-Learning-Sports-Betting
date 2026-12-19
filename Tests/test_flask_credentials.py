import io
import os
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import Mock, call, patch

from Flask import app as flask_app


HOST = 'tank01-fantasy-stats.p.rapidapi.com'
TOKEN = 'synthetic-test-token'


def api_response(body):
    return Mock(json=Mock(return_value={'statusCode': 200, 'body': body}))


class FlaskCredentialTests(unittest.TestCase):
    def setUp(self):
        self.client = flask_app.app.test_client()

    def test_unconfigured_endpoints_do_not_contact_rapidapi(self):
        for config in ({}, {'RAPIDAPI_KEY': ''}, {'RAPIDAPI_KEY': ' \t '}):
            for path in ('/team-data/Boston%20Celtics', '/player-stats/42'):
                with (
                    self.subTest(config=config, path=path),
                    patch.dict(os.environ, config, clear=True),
                    patch.object(flask_app.requests, 'get') as get,
                    redirect_stdout(io.StringIO()) as stdout,
                    redirect_stderr(io.StringIO()) as stderr,
                ):
                    response = self.client.get(path)
                    self.assertEqual(response.status_code, 503)
                    self.assertEqual(response.get_json(), {
                        'success': False, 'error': 'RapidAPI is not configured.',
                    })
                    get.assert_not_called()
                    self.assertEqual(stdout.getvalue(), '')
                    self.assertEqual(stderr.getvalue(), '')

    def test_team_data_passes_configured_header_and_preserves_roster_response(self):
        with patch.dict(os.environ, {'RAPIDAPI_KEY': TOKEN}, clear=True), \
                patch.object(flask_app.requests, 'get', return_value=api_response({'roster': []})) as get:
            response = self.client.get('/team-data/Boston%20Celtics')

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json(), {'success': True, 'players': []})
        get.assert_called_once_with(
            f'https://{HOST}/getNBATeamRoster', headers=self.headers(), params={'teamAbv': 'BOS'},
        )

    def test_player_stats_passes_configured_header_to_both_requests(self):
        player = {'longName': 'Synthetic Player', 'team': 'BOS'}
        games = {'one': {'gameID': '1'}, 'two': {'gameID': '2'}}
        with patch.dict(os.environ, {'RAPIDAPI_KEY': TOKEN}, clear=True), \
                patch.object(flask_app.requests, 'get', side_effect=[api_response(player), api_response(games)]) as get:
            response = self.client.get('/player-stats/42')

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json(), {
            'success': True,
            'games': [{'gameID': '2'}, {'gameID': '1'}],
            'player': dict.fromkeys(
                ['position', 'number', 'height', 'weight', 'college', 'experience', 'headshot'],
            ) | {'name': 'Synthetic Player', 'team': 'BOS', 'injury': 'Healthy'},
        })
        self.assertEqual(get.call_args_list, [
            call(f'https://{HOST}/getNBAPlayerInfo', headers=self.headers(), params={'playerID': '42'}),
            call(f'https://{HOST}/getNBAGamesForPlayer', headers=self.headers(), params={'playerID': '42', 'season': '2024'}),
        ])

    def test_unknown_team_preserves_validation_when_unconfigured(self):
        with patch.dict(os.environ, {}, clear=True), patch.object(flask_app.requests, 'get') as get:
            response = self.client.get('/team-data/Unknown')

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json(), {
            'success': False, 'error': 'Team abbreviation not found for Unknown',
        })
        get.assert_not_called()

    def test_home_page_still_loads_when_unconfigured(self):
        with patch.dict(os.environ, {}, clear=True), \
                patch.object(flask_app.requests, 'get') as get, \
                patch.object(flask_app, 'fetch_fanduel', return_value={}), \
                patch.object(flask_app, 'fetch_draftkings', return_value={}), \
                patch.object(flask_app, 'fetch_betmgm', return_value={}), \
                patch.object(flask_app, 'render_template', return_value='predictions') as render:
            response = self.client.get('/')

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_data(as_text=True), 'predictions')
        self.assertEqual(render.call_args.args, ('index.html',))
        self.assertEqual(render.call_args.kwargs['data'], {'fanduel': {}, 'draftkings': {}, 'betmgm': {}})
        get.assert_not_called()

    @staticmethod
    def headers():
        return {'x-rapidapi-key': TOKEN, 'x-rapidapi-host': HOST}
