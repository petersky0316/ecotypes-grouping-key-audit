#!/usr/bin/env bash
# Assemble the public release tree from this working directory.
#
#   ./make_release.sh [destination]        default: ../release/ecotypes_audit
#
# Only reproduction artefacts are copied: the companion manuscript and the working
# notes stay out. Every log is path-redacted (the scripts print resolved absolute
# paths for their own outputs), and the script fails if any host path survives.
set -euo pipefail
cd "$(dirname "$0")"

DEST="${1:-../release/ecotypes_audit}"
HERE="$(pwd -P)"
if [ -z "${HOME:-}" ] || [ "${HOME:0:1}" != "/" ]; then
  echo "HOME is not an absolute path (got '${HOME:-unset}'); the host-path assertion needs it" >&2
  exit 1
fi
# The part of this directory's path that sits inside the home directory. It is the host
# fingerprint: whatever tool or account laid the tree out, its name is in this string, so no
# released file may contain it.
WS="${HERE#"$HOME"}"
if [ -z "$WS" ] || [ "$WS" = "$HERE" ]; then
  echo "could not split $HERE at \$HOME=$HOME" >&2
  exit 1
fi

CODE=(
  audit.py exp.py exp_paired_ci.py exp_tost.py exp_drift.py
  sim.py sim_keys.py sim_keys_groups.py sim_matched.py sim_coverage.py sim_detect.py
  diagnose.py external_chronoroot.py stats_finalize.py make_figs.py
  run_all.sh make_release.sh README.md LICENSE .gitignore requirements.txt
)

# Present in the working tree but not published: an un-declared tighter sub-threshold of the
# copy-injection grid. The declared admission rule is the 0.10 calibration gap, so shipping the 0.05
# subset alongside it would present a second, undeclared family.
EXCLUDE_CSV=(SIM_matched_lowleak.csv)

# The strings the censuses below search for are assembled rather than written out, so that this
# script — which ships — contains none of them and needs no exemption from its own gate. Each
# bracket covers the character it replaces, so every pattern still matches the real thing.
HPAT="[/]home[/]"
TPAT="[Qq]oder|[Cc]hat[Gg][Pp][Tt]|[Oo]pen[Aa][Ii]|[Cc]laude|[Cc]o[pP]ilot"
SPAT="[Gg]hp_[A-Za-z0-9]{20,}|[Gg]ithub[_]pat_[A-Za-z0-9_]{20,}|-----BEGIN [A-Z ]*PRIVATE[ ]KEY|[Tt]o[kk]en=[A-Za-z0-9]{20,}"

if [ -e "$DEST" ]; then
  echo "destination exists: $DEST (move or remove it first)" >&2
  exit 1
fi
mkdir -p "$DEST/out" "$DEST/figs/tables" "$DEST/logs"

for f in "${CODE[@]}"; do
  [ -f "$f" ] || { echo "missing release input: $f" >&2; exit 1; }
  cp "$f" "$DEST/$f"
done
csv_n=0
for f in out/*.csv; do
  skip=0
  for x in "${EXCLUDE_CSV[@]}"; do
    [ "$(basename "$f")" = "$x" ] && skip=1
  done
  if [ "$skip" = 1 ]; then
    echo "excluded from release: $f"
  else
    cp "$f" "$DEST/out/"
    csv_n=$((csv_n + 1))
  fi
done
cp figs/*.pdf figs/*.png "$DEST/figs/"
cp figs/tables/* "$DEST/figs/tables/"

log_n=0
for f in logs/*.log logs/run_all.out; do
  [ -f "$f" ] || continue
  sed -e "s|$HERE/||g" -e "s|$WS|<WORKSPACE>|g" -e "s|${HPAT}[^/ ]*|<HOME>|g" "$f" \
    > "$DEST/logs/$(basename "$f")"
  log_n=$((log_n + 1))
done

# Three counts, all required to be zero. The first looks for this machine's own home
# directory, which is what an accidental host path always starts with. The second is the generic
# prefix. The third is the workspace fingerprint from above: it survives only if a path was printed
# that the two redactions missed. No file is exempt — the patterns live in variables, so this
# script is a release input like any other and fails the gate if it ever carries a hit itself.
# (grep exits 1 on a clean tree, so each pipeline ends in "|| true" and the count asserted.)
real=$( { grep -rl -- "$HOME/" "$DEST" || true; } 2>/dev/null | wc -l)
gen=$( { grep -rlE -- "$HPAT" "$DEST" || true; } 2>/dev/null | wc -l)
fp=$( { grep -rl -- "$WS" "$DEST" || true; } 2>/dev/null | wc -l)
# Two more censuses. The first catches assistant-tool names, which belong in the manuscript's AI
# disclosure and nowhere in released code. The second catches credential-shaped strings, which must
# never reach a public tree even by accident.
ai=$( { grep -rliE -- "$TPAT" "$DEST" || true; } 2>/dev/null | wc -l)
sec=$( { grep -rlE -- "$SPAT" "$DEST" || true; } 2>/dev/null | wc -l)
if [ "$real" != "0" ] || [ "$gen" != "0" ] || [ "$fp" != "0" ] || [ "$ai" != "0" ] || [ "$sec" != "0" ]; then
  echo "release hygiene failure: $real file(s) with \$HOME/, $gen with the generic home prefix, $fp with the workspace path, $ai with a tool name, $sec with a credential pattern" >&2
  grep -rn -- "$HOME/" "$DEST" 2>/dev/null | head
  grep -rnE -- "$HPAT" "$DEST" 2>/dev/null | head
  grep -rn -- "$WS" "$DEST" 2>/dev/null | head
  grep -rniE -- "$TPAT" "$DEST" 2>/dev/null | head
  grep -rnE -- "$SPAT" "$DEST" 2>/dev/null | head
  exit 1
fi

echo "release staged: $DEST"
echo "  code files: ${#CODE[@]}  csv: $csv_n  figs: $(ls "$DEST"/figs/*.pdf | wc -l)"
echo "  logs redacted: $log_n   hits: $real \$HOME/, $gen home prefix, $fp workspace, $ai tool names, $sec credential patterns  (no file exempt)"
