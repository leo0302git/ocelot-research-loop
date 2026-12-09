#!/bin/bash
# The publisher has its own checkout so training can keep editing candidates.
set -eu
cd "$(dirname "$0")/.."
site=".publish/pages"
upstream="git@github.com:leo0302git/ocelot-research-loop.git"
mkdir -p "$site"
if [ ! -d "$site/.git" ]; then
  git init -q -b gh-pages "$site"
  git -C "$site" remote add origin "$upstream"
fi
test "$(git -C "$site" remote get-url origin)" = "$upstream"
remote=$(git -C "$site" ls-remote --heads origin refs/heads/gh-pages)
if [ -n "$remote" ]; then
  git -C "$site" fetch -q origin gh-pages
  git -C "$site" merge --ff-only FETCH_HEAD
fi
python3 dashboard/export.py "$site"
git -C "$site" add -- index.html app.js style.css .nojekyll results.json results.csv audit
if [ -f "$site/reports/index.html" ]; then
  git -C "$site" add -- reports/index.html
fi
if ! git -C "$site" diff --cached --quiet; then
  git -C "$site" commit -qm "Update OCELOT experiment dashboard"
fi
git -C "$site" push origin HEAD:gh-pages
