#!/bin/bash
# The full method on one clip folder: proposer -> motion (glyph tracking + exact program search) -> sprite re-tracking
# -> font retrieval -> layout, appearance and effect structure. Every stage writes outputs/<stage>_<name>.json.
# usage: scripts/run_pipeline.sh <clips dir> <name> [first n clips]
#   e.g. scripts/run_pipeline.sh data/kt_wild_prog wild_prog
# Large sets: every stage except kt_font takes --shard i --nshard n; merge shards with evaluation/merge.py.
set -e
D=$1; T=$2; N=${3:+--n $3}
cd "$(dirname "$0")/.."
PY=${PY:-python}
O=outputs; mkdir -p $O
$PY proposer/train_ft.py predict --ckpt runs/ft3b/model.pt --data $D --pred $O/ft3b_${T}_program.json --bs 8 $N
$PY method/kt_fit.py --clips $D --appearance $O/ft3b_${T}_program.json --layout 1 --refine_font 1 --guard 1 \
    --out $O/fitv1_$T.json $N
$PY method/kt_sprite.py --clips $D --inp $O/fitv1_$T.json --out $O/sprite_$T.json $N
$PY method/kt_font.py --index data/gfonts/index.npz --index2 data/gfonts/index_browser.npz --clips $D \
    --inp $O/sprite_$T.json --out $O/fontJ_$T.json --soft 0.5
$PY method/kt_app.py --clips $D --inp $O/fontJ_$T.json --layout_cands $O/fontJ_$T.json \
    --order 1 --codec 1 --crf_rate 1 --struct local --prior 1 --pen 0.10 --sel_rest 1 --refine_fx 1 --refine_layout 1 \
    --visible 1 --glow_rmin 2.5 --engine auto --sprite_track 2 --font_conf 0.5 --fonts none --out $O/fitF_$T.json $N
