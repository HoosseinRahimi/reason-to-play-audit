#!/bin/bash
# log total RSS (MB) of python processes under .venv every 5s
while pgrep -f "analysis.behavioral" >/dev/null; do
  echo "$(date +%T) $(ps -eo rss,args | grep '[a]nalysis.behavioral' | awk '{s+=$1} END{print s/1024}') MB" ; sleep 5; done
