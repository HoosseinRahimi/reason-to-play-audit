#!/bin/bash
# baselines: EfficientZero, DDQN, EMPA via the release CLI (small inputs)
set -e
${PYTHON:-.venv/bin/python} -m analysis.behavioral.episodes --workers 1 \
  --efficientzero data/behavior/efficientzero --ddqn data/behavior/ddqn/episode-history.json \
  --empa data/behavior/empa --output out/baselines.csv
