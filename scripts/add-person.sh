#!/usr/bin/env sh
# Give another person their own JobSearcher on this computer: own profile, CV, jobs, mailbox and password,
# on its own port (8001, 8002, ...). Shares the app image and the local AI models (Ollama) with yours.
#
#   scripts/add-person.sh Anna       create Anna's copy (or update and restart it after you rebuilt the app)
#   docker compose -p jobsearcher-anna --env-file people/anna/compose.env down    stop it
#   rm -r people/anna && docker volume rm jobsearcher-anna_appdb                     remove everything
set -e
[ -n "$1" ] || { echo "usage: $0 <name>"; exit 1; }
cd "$(dirname "$0")/.."
slug=$(printf '%s' "$1" | tr 'A-Z' 'a-z' | sed 's/[^a-z0-9][^a-z0-9]*/-/g; s/^-//; s/-$//')
[ -n "$slug" ] || { echo "Use letters or digits in the name"; exit 1; }
dir="people/$slug"
env="$dir/compose.env"

if [ ! -f "$env" ]; then
  port=$( (echo 8000; cat people/*/compose.env 2>/dev/null | sed -n 's/^APP_PORT=//p') | sort -n | tail -1)
  port=$((port + 1))
  mkdir -p "$dir/data" "$dir/config"
  bind=$(sed -n 's/^BIND_ADDRESS=//p' .env 2>/dev/null | head -1)
  # only the local-model settings are shared — never your keys, mailbox or password
  { grep '^LOCAL_' .env 2>/dev/null | grep -v '^LOCAL_LLM_BASE_URL='; echo "LOCAL_LLM_BASE_URL=http://host.docker.internal:11435"; } > "$dir/.env"
  printf '%s\n' "CONTAINER_NAME=jobsearcher-$slug" "APP_PORT=$port" "JS_HOME=./$dir" "JS_INSTANCE=$slug" \
    "BIND_ADDRESS=${bind:-127.0.0.1}" "PEOPLE_MOUNT=./$dir/data/.no-people" "LOCAL_LLM_ENABLED=true" "LOCAL_LLM_BASE_URL=http://host.docker.internal:11435" > "$env"
fi
port=$(sed -n 's/^APP_PORT=//p' "$env")

docker compose -p "jobsearcher-$slug" --env-file "$env" up -d --no-deps app
echo
echo "$1's JobSearcher: http://localhost:$port"
echo "Opening it the first time starts the setup assistant (name, CV, what they look for, password)."
