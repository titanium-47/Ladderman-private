#!/usr/bin/env bash
# Pull the newest checkpoint (checkpoint_final.pt, else highest checkpoint_<N>.pt) and cfg.yaml of every
# teacher under <persist>/outputs/teachers/<TAG>/ from Hyak to a local dir.
#
#   bash scripts/hyak/pull_teacher_ckpts.sh [TAG] [LOCAL_DEST]
#
# Uses the `klone-login` ssh alias (reuses its ControlMaster socket, so no Duo prompt while it is up).
# Retries up to 3 times, 5 min apart, if ssh/rsync fails.
set -uo pipefail
TAG="${1:-paper12}"
DEST="${2:-$HOME/projects/LadderMan/outputs/teachers/${TAG}}"
REMOTE_ROOT="/gscratch/weirdlab/sidhraja/projects/ladderman/persist/outputs/teachers/${TAG}"
HOST=klone-login
mkdir -p "${DEST}"

pull_once() {
    # one line per teacher: "<name> <relative path of newest checkpoint>"
    local listing
    listing=$(ssh -o BatchMode=yes "${HOST}" "cd '${REMOTE_ROOT}' && for d in */; do d=\${d%/};
        if [ -f \"\$d/checkpoints/checkpoint_final.pt\" ]; then c=checkpoint_final.pt;
        else c=\$(ls \"\$d/checkpoints\" 2>/dev/null | sed -n 's/^checkpoint_\([0-9]*\)\.pt\$/\1/p' | sort -n | tail -1);
             [ -n \"\$c\" ] && c=checkpoint_\$c.pt; fi;
        echo \"\$d \${c:-none}\"; done") || return 1
    echo "${listing}"
    local ok=0 name ckpt
    while read -r name ckpt; do
        [ -z "${name}" ] && continue
        mkdir -p "${DEST}/${name}/checkpoints"
        rsync -a -e "ssh -o BatchMode=yes" "${HOST}:${REMOTE_ROOT}/${name}/cfg.yaml" "${DEST}/${name}/" 2>/dev/null
        [ "${ckpt}" = none ] && { echo "  ${name}: no checkpoint yet"; continue; }
        if rsync -a -e "ssh -o BatchMode=yes" "${HOST}:${REMOTE_ROOT}/${name}/checkpoints/${ckpt}" "${DEST}/${name}/checkpoints/"; then
            echo "  ${name}: pulled ${ckpt}"
        else
            echo "  ${name}: rsync FAILED for ${ckpt}"; ok=1
        fi
    done <<< "${listing}"
    return ${ok}
}

for attempt in 1 2 3; do
    echo "[$(date)] pull attempt ${attempt} -> ${DEST}"
    if pull_once; then echo "[$(date)] done"; exit 0; fi
    echo "[$(date)] attempt ${attempt} failed"; [ ${attempt} -lt 3 ] && sleep 300
done
exit 1
