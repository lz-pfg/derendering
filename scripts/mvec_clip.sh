#!/bin/bash
# Motion vectorization (Zhang et al. 2023; its released pipeline, default config) on one known-font test clip, resumable:
# preprocess, RAFT flow, clusters, tracking (unless the time bank exists), shape optimisation, motion file.
# Needs third_party/MotionVectorization (github.com/sxzhang25/MotionVectorization-ProgramTransformation) with the RAFT
# weights, and a Python 3.8 environment for it (torch 2.0.1) whose python3 comes first on PATH. arg: clip index (e.g. 007)
# Score with: python baselines/mvec_score.py
ROOT=$(cd "$(dirname "$0")/.." && pwd); R=$ROOT/third_party/MotionVectorization; i=$1; N=kt_$i
cd $R; mkdir -p motion_vectorization/logs
O=motion_vectorization/outputs/${N}_None
[ -f $O/motion_file.json ] && exit 0
if [ ! -f $O/time_bank.pkl ]; then
  cp $ROOT/data/kt_test/clip_$i.mp4 videos/$N.mp4
  python3 -c "import json; c = json.load(open('motion_vectorization/config/default.json')); c['max_frames'] = 47; json.dump(c, open('motion_vectorization/config/$N.json', 'w'), indent=2)"
  echo "$N.mp4" > videos/$N.txt
  ./scripts/preprocess.sh videos/$N.txt 0.0001 47 || exit 1
  ./scripts/extract_flow.sh videos/$N.txt 47 || exit 1
  ./scripts/extract_clusters.sh $N.mp4 || exit 1
  ./scripts/track.sh $N.mp4
fi
[ -f $O/time_bank.pkl ] || { echo "no time bank"; exit 1; }
./scripts/optim.sh $N.mp4
./scripts/motion_file.sh $N.mp4
