#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
repo=EzgiYz/av-scam-detection
url=https://github.com/$repo.git
for tool in gh git; do command -v "$tool" >/dev/null || { echo "Eksik: $tool"; exit 1; }; done
[[ "$(gh api user --jq .login)" == EzgiYz ]] || { echo 'EzgiYz hesabıyla gh auth login çalıştırın.'; exit 1; }
if [[ ! -d .git ]]; then
  git init -b main
fi
[[ "$(git branch --show-current)" == main ]] || { echo 'İlk kurulum main üzerinde çalışır.'; exit 1; }
if ! git rev-parse --verify HEAD >/dev/null 2>&1; then
  git add .github .gitignore README.md docs modules tools *.py requirements.txt 01_audit.ipynb
  git diff --cached --stat
  git commit -m "chore: bootstrap AV detection team workflow, media audit and fusion contract"
fi
if ! git config --get remote.origin.url >/dev/null 2>&1; then
  if gh repo view "$repo" --json name >/dev/null 2>&1; then
    echo 'Bu depo zaten var. Mevcut depoya otomatik yazılmadı. README bölümüne bakın.'
    exit 1
  fi
  gh repo create "$repo" --private --description "Audio-visual deepfake detection | Project 12"
  git remote add origin "$url"
fi
[[ "$(git config --get remote.origin.url)" == "$url" ]]
[[ "$(gh repo view "$repo" --json isPrivate --jq .isPrivate)" == true ]] || { echo 'Özel depo doğrulanamadı.'; exit 1; }
git -c credential.helper= -c 'credential.helper=!gh auth git-credential' push -u origin main
git show-ref --verify --quiet refs/heads/develop || git branch develop main
git -c credential.helper= -c 'credential.helper=!gh auth git-credential' push -u origin develop
gh repo edit "$repo" --default-branch develop
git switch develop
echo "https://github.com/$repo"
echo 'Davet ve görevler için bash tools/invite.sh'
