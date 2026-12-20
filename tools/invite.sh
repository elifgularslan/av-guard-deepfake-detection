#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
repo=EzgiYz/av-scam-detection
[[ "$(gh api user --jq .login)" == EzgiYz ]]
[[ "$(gh repo view "$repo" --json isPrivate --jq .isPrivate)" == true ]]
[[ "$(gh api "repos/$repo/branches/develop" --jq .name)" == develop ]]
for login in serra888 elifgularslan; do
  gh api "users/$login" --jq .login
done
for login in serra888 elifgularslan; do
  gh api --method PUT "repos/$repo/collaborators/$login" -f permission=push --silent
done
for item in 'eyes serra888' 'audio elifgularslan' 'av EzgiYz'; do
  read -r branch login <<< "$item"
  title="Project 12 | $branch | $login"
  id=$(gh issue list -R "$repo" --state all --limit 100 --json number,title --jq ".[] | select(.title == \"$title\") | .number")
  if [[ -z "$id" ]]; then
    link=$(gh issue create -R "$repo" --title "$title" --body-file "modules/$branch/TASK.md")
    echo "$link"
    id=${link##*/}
  fi
  if ! gh api --method POST "repos/$repo/issues/$id/assignees" -f "assignees[]=$login" --silent; then
    echo "Davet kabulü veya yetkiyi kontrol edin, sonra tekrar çalıştırın: $login #$id"
  fi
  gh issue view "$id" -R "$repo" --json url,assignees --jq '[.url, (.assignees[].login)] | join(" ")'
done
