#!/usr/bin/env bash
# usage: run_suite.sh MODEL GPU N_SEEN N_MISSED N_STORY N_INTERV
set -e
MODEL=$1; GPU=$2; NS=${3:-3}; NM=${4:-3}; N=${5:-256}; NI=${6:-128}
PY=/home/star/miniconda3/envs/nc1/bin/python
cd /home/star/IEEE/NC-LLM-Psych
TAG=${MODEL}_ns${NS}nm${NM}
$PY src/e9_trajectory.py  --model $MODEL --gpu $GPU --n $N  --n_seen $NS --n_missed $NM --out $TAG 2>&1 | head -c 5000000 > logs/suite_e9_$TAG.log
$PY src/e10_peritem.py    --model $MODEL --gpu $GPU --n $N  --n_seen $NS --n_missed $NM --out $TAG 2>&1 | head -c 5000000 > logs/suite_e10_$TAG.log
$PY src/e8_project.py     --model $MODEL --gpu $GPU --n $NI --n_seen $NS --n_missed $NM --out $TAG 2>&1 | head -c 5000000 > logs/suite_e8_$TAG.log
$PY src/e7_transplant.py  --model $MODEL --gpu $GPU --n $NI --n_seen $NS --n_missed $NM --out $TAG 2>&1 | head -c 5000000 > logs/suite_e7_$TAG.log
echo DONE $TAG
