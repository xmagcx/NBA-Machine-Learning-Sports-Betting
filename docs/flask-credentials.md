# Flask RapidAPI configuration

Set `RAPIDAPI_KEY` in the Flask process environment before starting the app. Use
your deployment's secret manager or service configuration to inject the value;
do not put it in source code, documentation, or a shell command that is saved in
history.

These routes use the key for Tank01 requests through RapidAPI:

- `GET /team-data/<team_name>` for recognized team names
- `GET /player-stats/<player_id>`

If the variable is unset, empty, or whitespace-only, these requests return HTTP
503 with `{"success": false, "error": "RapidAPI is not configured."}` without
contacting RapidAPI. Unknown-team validation and the home page are unchanged.

Removing a key from source does not revoke it or remove it from Git history.
The credential owner should revoke the exposed key through RapidAPI, provision
a replacement, and update the deployment's secret configuration.
