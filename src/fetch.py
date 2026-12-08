"""Baseball Savant(Statcast) 투구 데이터와 MLB Stats API 선수 프로필을 내려받는다.

사용법:
    python src/fetch.py --start 2026-06-01 --end 2026-09-30
결과:
    data/raw/statcast_YYYY-MM-DD.csv.gz (하루 단위), data/raw/players.csv
"""
import argparse
import datetime as dt
import io
import os
import time

import pandas as pd
import requests

SAVANT = ("https://baseballsavant.mlb.com/statcast_search/csv?all=true&hfGT=R%7C&player_type=pitcher"
          "&game_date_gt={d}&game_date_lt={d}&min_pitches=0&min_results=0&group_by=name"
          "&sort_col=pitches&sort_order=desc&min_abs=0&type=details")
PEOPLE = "https://statsapi.mlb.com/api/v1/people?personIds={ids}"

# 분석에 쓰는 컬럼만 남긴다
KEEP = ['pitch_type', 'game_date', 'game_pk', 'home_team', 'away_team', 'inning', 'inning_topbot', 'outs_when_up',
        'on_1b', 'on_2b', 'on_3b', 'at_bat_number', 'pitch_number', 'player_name', 'pitcher', 'batter', 'p_throws',
        'stand', 'balls', 'strikes', 'release_speed', 'release_spin_rate', 'pfx_x', 'pfx_z', 'description', 'type',
        'events', 'launch_speed', 'launch_angle', 'estimated_woba_using_speedangle', 'woba_value', 'woba_denom',
        'delta_run_exp', 'bat_speed', 'age_pit', 'age_bat', 'n_thruorder_pitcher',
        'n_priorpa_thisgame_player_at_bat', 'pitcher_days_since_prev_game', 'batter_days_since_prev_game']


def fetch_day(day: str, out_dir: str) -> int:
    path = os.path.join(out_dir, f'statcast_{day}.csv.gz')
    if os.path.exists(path):
        return -1
    for attempt in range(3):
        try:
            r = requests.get(SAVANT.format(d=day), timeout=120)
            r.raise_for_status()
            df = pd.read_csv(io.StringIO(r.text.lstrip('﻿')), low_memory=False)
            df = df[[c for c in KEEP if c in df.columns]]
            df.to_csv(path, index=False, compression='gzip')
            return len(df)
        except Exception as e:  # 네트워크 일시 오류는 재시도
            if attempt == 2:
                raise
            time.sleep(3)


def fetch_people(ids, out_path):
    rows = []
    ids = sorted(set(int(i) for i in ids))
    for k in range(0, len(ids), 50):
        r = requests.get(PEOPLE.format(ids=','.join(map(str, ids[k:k + 50]))), timeout=60)
        r.raise_for_status()
        for p in r.json().get('people', []):
            rows.append({'id': p['id'], 'full_name': p.get('fullName'), 'birth_date': p.get('birthDate'),
                         'height': p.get('height'), 'weight': p.get('weight'),
                         'primary_position': (p.get('primaryPosition') or {}).get('abbreviation'),
                         'mlb_debut_date': p.get('mlbDebutDate')})
    pd.DataFrame(rows).to_csv(out_path, index=False)
    return len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--start', default='2026-06-01')
    ap.add_argument('--end', default='2026-09-30')
    ap.add_argument('--out', default='data/raw')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    d, end = dt.date.fromisoformat(a.start), dt.date.fromisoformat(a.end)
    ids = set()
    while d <= end:
        n = fetch_day(d.isoformat(), a.out)
        print(d, 'cached' if n == -1 else f'{n:,} pitches')
        d += dt.timedelta(days=1)
    for f in sorted(os.listdir(a.out)):
        if f.startswith('statcast_'):
            x = pd.read_csv(os.path.join(a.out, f), usecols=['pitcher', 'batter'])
            ids |= set(x.pitcher) | set(x.batter)
    print('players:', fetch_people(ids, os.path.join(a.out, 'players.csv')))


if __name__ == '__main__':
    main()
