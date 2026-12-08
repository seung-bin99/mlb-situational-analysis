#!/usr/bin/env bash
# 데이터 수집 → 가공 → 분석
set -e
python src/fetch.py --start 2026-06-01 --end 2026-09-30
python src/prepare.py
python src/analysis.py
echo "결과: results/league.json, results/v2.json"
