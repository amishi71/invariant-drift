#!/usr/bin/env bash
# clean_checkout_test.sh -- clone the repository into a temporary directory, build a fresh virtual environment from
# requirements.txt, run the test suite and reproduce_all.sh. Needs internet; several minutes (torch).
#   bash scripts/clean_checkout_test.sh                       clone from GitHub, branch main
#   BRANCH=covariate-model bash scripts/clean_checkout_test.sh
#   REPO=/path/to/local/clone bash scripts/clean_checkout_test.sh
#   SKIP_INSTALL=1 ...                                        use the current Python instead of a fresh environment
set -uo pipefail
REPO="${REPO:-https://github.com/amishi71/invariant-drift}"
BRANCH="${BRANCH:-main}"
WORK="$(mktemp -d /tmp/idrift_clean.XXXXXX)"
echo "work dir: $WORK"
git clone --quiet --branch "$BRANCH" "$REPO" "$WORK/repo" || { echo "clone failed"; exit 2; }
cd "$WORK/repo" || exit 2
git log --oneline -1
if [ -z "${SKIP_INSTALL:-}" ]; then
  python3 -m venv "$WORK/venv" && . "$WORK/venv/bin/activate" || exit 2
  pip install --quiet --upgrade pip
  pip install --quiet -r requirements.txt || { echo "pip install failed"; exit 2; }
fi
python3 --version
echo "== pytest"
rc1=0; python3 -m pytest -q > "$WORK/pytest.log" 2>&1 || rc1=$?
tail -n 15 "$WORK/pytest.log"; echo "pytest exit code: $rc1"
echo "== reproduce_all"
rc2=0; bash scripts/reproduce_all.sh || rc2=$?
echo "== summary: pytest rc=$rc1, reproduce_all rc=$rc2, work dir kept at $WORK"
exit $(( rc1 != 0 || rc2 != 0 ))
