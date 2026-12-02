#!/usr/bin/env python3
"""Run ONCE on your own computer to get GOOGLE_REFRESH_TOKEN (YouTube + Drive). Stdlib only.
Usage: python auth.py CLIENT_ID CLIENT_SECRET   (OAuth client of type "Desktop app")
Log in with the Google account that owns the YouTube channel.
"""
import http.server, json, sys, urllib.parse, urllib.request, webbrowser

cid, secret = sys.argv[1], sys.argv[2]
redirect = "http://127.0.0.1:8765"
scopes = " ".join("https://www.googleapis.com/auth/" + s for s in [
    "youtube.upload", "youtube.readonly", "yt-analytics.readonly", "drive.file", "drive.readonly"])
url = "https://accounts.google.com/o/oauth2/v2/auth?" + urllib.parse.urlencode({
    "client_id": cid, "redirect_uri": redirect, "response_type": "code", "scope": scopes,
    "access_type": "offline", "prompt": "consent"})
code = {}


class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        code.update(urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query))
        self.send_response(200); self.end_headers()
        self.wfile.write(b"OK - podes fechar esta janela.")


print("Abre este link se o browser nao abrir:\n", url)
webbrowser.open(url)
srv = http.server.HTTPServer(("127.0.0.1", 8765), H)
while "code" not in code and "error" not in code:
    srv.handle_request()
if "error" in code:
    sys.exit(f"Erro: {code['error']}")
body = urllib.parse.urlencode({"code": code["code"][0], "client_id": cid, "client_secret": secret,
                               "redirect_uri": redirect, "grant_type": "authorization_code"}).encode()
tok = json.load(urllib.request.urlopen("https://oauth2.googleapis.com/token", body))
print("\nGOOGLE_REFRESH_TOKEN =", tok["refresh_token"], "\n(guarda-o como secret no GitHub; nunca o partilhes)")
