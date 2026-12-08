#!/bin/bash
# Rebuild the episode table from traces (all five sources). Run from run/.
set -e
D=data
${PYTHON:-.venv/bin/python} -m analysis.behavioral.episodes \
  --human-data $D/behavior/human --replays $D/behavior/lrm --workers 2 \
  --ddqn $D/behavior/ddqn/episode-history.json \
  --efficientzero $D/behavior/efficientzero --empa $D/behavior/empa \
  --output out/episodes_rebuilt.csv
