#!/usr/bin/env python3
"""Run ONCE (e.g. in Google Cloud Shell) to get GOOGLE_REFRESH_TOKEN (YouTube + Drive). Stdlib only.
Usage: python3 auth.py   (asks for CLIENT_ID and CLIENT_SECRET of the OAuth client of type "Desktop app")
Log in with the Google account that owns the YouTube channel.
"""
import json, sys, urllib.parse, urllib.request

cid = sys.argv[1] if len(sys.argv) > 1 else input("Cola o Client ID: ").strip()
secret = sys.argv[2] if len(sys.argv) > 2 else input("Cola o Client secret: ").strip()
redirect = "http://127.0.0.1:8765"  # nothing listens here: the browser shows an error page whose address holds the code
scopes = " ".join("https://www.googleapis.com/auth/" + s for s in [
    "youtube.upload", "youtube.readonly", "yt-analytics.readonly", "drive.file", "drive.readonly"])
print("1) Abre este link no browser e autoriza com a conta do canal:\n\n" + "https://accounts.google.com/o/oauth2/v2/auth?" +
      urllib.parse.urlencode({"client_id": cid, "redirect_uri": redirect, "response_type": "code", "scope": scopes,
                              "access_type": "offline", "prompt": "consent"}))
pasted = input("\n2) A pagina final vai dar erro (normal). Copia o endereco completo dessa pagina e cola aqui: ").strip()
q = urllib.parse.parse_qs(urllib.parse.urlparse(pasted).query)
if "code" not in q:
    sys.exit(f"Esse endereco nao tem 'code=' ({q.get('error', ['?'])[0]}). Repete o passo 1.")
body = urllib.parse.urlencode({"code": q["code"][0], "client_id": cid, "client_secret": secret,
                               "redirect_uri": redirect, "grant_type": "authorization_code"}).encode()
tok = json.load(urllib.request.urlopen("https://oauth2.googleapis.com/token", body))
print("\nGOOGLE_REFRESH_TOKEN =", tok["refresh_token"], "\n(guarda-o como secret no GitHub; nunca o partilhes)")
