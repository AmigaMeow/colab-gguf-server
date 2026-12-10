#!/bin/bash
# Switch the Colab CLI between saved Google accounts.
#
# The CLI keeps exactly one live token, in the macOS Keychain
# (service google-colab-cli, account oauth_token). There is no built-in account
# switch, so this script snapshots the current token, then loads another account's
# saved credentials and refreshes it.
#
# Accounts are read from ~/.config/colab-cli/accounts/<name>/token.json — the
# legacy layout that an earlier colab-cli wrote. Each must contain a refresh_token.
#
#   ./switch-account.sh --list
#   ./switch-account.sh 主号
#   ./switch-account.sh --save-current <name>
set -uo pipefail

ACC_DIR="$HOME/.config/colab-cli/accounts"
SERVICE="google-colab-cli"
ACCOUNT="oauth_token"

die() { echo "error: $*" >&2; exit 1; }

list_accounts() {
  local first=1
  for d in "$ACC_DIR"/*/; do
    [ -f "$d/token.json" ] || continue
    local name; name=$(basename "$d")
    local email
    email=$(python3 - "$d/token.json" <<'PY' 2>/dev/null
import json,sys,urllib.request,urllib.parse
d=json.load(open(sys.argv[1]))
try:
    body=urllib.parse.urlencode({'client_id':d['client_id'],
        'client_secret':d['client_secret'],'refresh_token':d['refresh_token'],
        'grant_type':'refresh_token'}).encode()
    req=urllib.request.Request('https://oauth2.googleapis.com/token',data=body)
    with urllib.request.urlopen(req,timeout=20) as r:
        tok=json.loads(r.read())['access_token']
    req=urllib.request.Request('https://www.googleapis.com/oauth2/v2/userinfo',
        headers={'Authorization':f'Bearer {tok}'})
    with urllib.request.urlopen(req,timeout=20) as r:
        print(json.loads(r.read()).get('email','?'))
except Exception:
    print('(refresh failed)')
PY
)
    [ $first -eq 1 ] || true
    printf '  %-10s %s\n' "$name" "$email"
    first=0
  done
}

current_email() {
  local tok
  tok=$(security find-generic-password -s "$SERVICE" -a "$ACCOUNT" -w 2>/dev/null \
        | python3 -c "import sys,json;print(json.load(sys.stdin)['token'])" 2>/dev/null) || return
  curl -s --max-time 20 "https://www.googleapis.com/oauth2/v2/userinfo" \
    -H "Authorization: Bearer $tok" 2>/dev/null \
    | python3 -c "import sys,json;print(json.load(sys.stdin).get('email','?'))" 2>/dev/null
}

case "${1:-}" in
  --list|"")
    echo "Saved accounts under $ACC_DIR:"
    list_accounts
    echo
    echo "Currently active: $(current_email || echo '(unknown)')"
    exit 0 ;;
  --save-current)
    name="${2:-}"; [ -n "$name" ] || die "usage: $0 --save-current <name>"
    mkdir -p "$ACC_DIR/$name"
    security find-generic-password -s "$SERVICE" -a "$ACCOUNT" -w \
      > "$ACC_DIR/$name/token.json" || die "cannot read current token"
    echo "saved current token as '$name'"
    exit 0 ;;
  -h|--help)
    sed -n '2,14p' "$0" | sed 's/^# \{0,1\}//'
    exit 0 ;;
esac

NAME="$1"
SRC="$ACC_DIR/$NAME/token.json"
[ -f "$SRC" ] || die "no saved token for '$NAME' (see --list)"

# Snapshot whatever is live now so a switch is reversible.
mkdir -p "$HOME/.colab-cli-backup"
STAMP=$(date +%Y%m%d-%H%M%S)
security find-generic-password -s "$SERVICE" -a "$ACCOUNT" -w \
  > "$HOME/.colab-cli-backup/auto-$STAMP.json" 2>/dev/null || true

python3 - "$SRC" <<'PY' > /tmp/_colab_switch.json || exit 1
import json, sys, time, urllib.request, urllib.parse
d = json.load(open(sys.argv[1]))
body = urllib.parse.urlencode({
    'client_id': d['client_id'], 'client_secret': d['client_secret'],
    'refresh_token': d['refresh_token'], 'grant_type': 'refresh_token'}).encode()
req = urllib.request.Request('https://oauth2.googleapis.com/token', data=body)
with urllib.request.urlopen(req, timeout=30) as r:
    fresh = json.loads(r.read())
print(json.dumps({
    'token': fresh['access_token'],
    'refresh_token': d['refresh_token'],
    'token_uri': d['token_uri'],
    'client_id': d['client_id'],
    'client_secret': d['client_secret'],
    'scopes': d.get('scopes', []),
    'universe_domain': 'googleapis.com',
    'account': '',
    'expiry': time.strftime('%Y-%m-%dT%H:%M:%S',
                            time.gmtime(time.time() + fresh.get('expires_in', 3600))),
}, indent=None))
PY

security delete-generic-password -s "$SERVICE" -a "$ACCOUNT" >/dev/null 2>&1 || true
security add-generic-password -s "$SERVICE" -a "$ACCOUNT" -w "$(cat /tmp/_colab_switch.json)" >/dev/null 2>&1 \
  || die "failed to write keychain entry"
rm -f /tmp/_colab_switch.json

echo "switched to '$NAME' -> $(current_email || echo '?')"
echo "saving current token back to '$NAME' so it stays fresh"
security find-generic-password -s "$SERVICE" -a "$ACCOUNT" -w > "$SRC" 2>/dev/null || true
echo
echo "balance:"
colab usage 2>/dev/null | tail -3 | sed 's/^/  /'
