"""원본 투구 데이터를 분석용 테이블로 가공한다.

- pitches : 투구 1개 = 1행 (그 경기에서 투수의 몇 번째 공인지 pc 포함)
- pa      : 타석 1개 = 1행 (선발/교체, 타순 회차, 타석 순번, xwOBA 등)
- apps    : 투수 등판 1회 = 1행 (선발 여부, 등판 상황, 휴식일, 직구 평균 구속)
"""
import glob
import os
import re

import numpy as np
import pandas as pd

SWING = {'swinging_strike', 'swinging_strike_blocked', 'foul', 'foul_tip', 'hit_into_play', 'foul_bunt',
         'missed_bunt', 'bunt_foul_tip'}
WHIFF = {'swinging_strike', 'swinging_strike_blocked', 'missed_bunt'}


def load_raw(raw_dir='data/raw'):
    files = sorted(glob.glob(os.path.join(raw_dir, 'statcast_*.csv.gz')))
    df = pd.concat((pd.read_csv(f, low_memory=False) for f in files), ignore_index=True)
    return df


def build(df: pd.DataFrame):
    d = pd.DataFrame({
        'd': df.game_date.astype(str), 'g': df.game_pk.astype(int), 'inn': df.inning.astype(int),
        'top': (df.inning_topbot == 'Top').astype(int), 'outs': df.outs_when_up,
        'on': (df[['on_1b', 'on_2b', 'on_3b']].notna().any(axis=1)).astype(int),
        'ab': df.at_bat_number.astype(int), 'pn': df.pitch_number.astype(int),
        'p': df.pitcher.astype(int), 'b': df.batter.astype(int), 'ph': df.p_throws, 'st': df.stand,
        'pt': df.pitch_type, 'v': df.release_speed, 'bs': df.bat_speed,
        'sw': df.description.isin(SWING).astype(int), 'wh': df.description.isin(WHIFF).astype(int),
        'ev': df.events.fillna(''), 'x': (df.type == 'X').astype(int), 'ls': df.launch_speed,
        'xe': df.estimated_woba_using_speedangle, 'wv': df.woba_value, 'den': df.woba_denom,
        'tto': df.n_thruorder_pitcher, 'pan': df.n_priorpa_thisgame_player_at_bat + 1,
        'rest': df.pitcher_days_since_prev_game, 'age_p': df.age_pit, 'age_b': df.age_bat})
    d['o'] = d.ab * 1000 + d.pn

    # 선발 투수: 그 경기에서 팀이 수비할 때 첫 공을 던진 투수
    first = d.loc[d.groupby(['g', 'top']).o.idxmin(), ['g', 'p']]
    sp = set(zip(first.g, first.p))
    d['sp'] = [int((g, p) in sp) for g, p in zip(d.g, d.p)]

    # 그 경기에서 투수의 몇 번째 공인가 (0부터)
    d = d.sort_values(['g', 'p', 'o']).reset_index(drop=True)
    d['pc'] = d.groupby(['g', 'p']).cumcount()

    # 선발 출전 타자: 그 경기에서 팀의 처음 9명
    bf = d.groupby(['g', 'top', 'b']).o.min().reset_index().sort_values(['g', 'top', 'o'])
    bf['rank'] = bf.groupby(['g', 'top']).cumcount()
    bst = set(zip(bf.loc[bf['rank'] < 9, 'g'], bf.loc[bf['rank'] < 9, 'b']))

    # 등판 단위
    gp = d.groupby(['g', 'p'])
    app = d.drop_duplicates(['g', 'p'], keep='first').set_index(['g', 'p'])[['d', 'inn', 'outs', 'on', 'rest', 'sp']].copy()
    ff = d[(d.pt == 'FF') & d.v.notna()].groupby(['g', 'p']).v
    app['n'] = gp.size()
    app['ffv'] = ff.mean()
    app['ffn'] = ff.size()
    app['ffn'] = app['ffn'].fillna(0)
    app = app.reset_index()

    # 타석 단위 (타석이 끝난 투구)
    pa_start = d[d.pn == 1].set_index(['g', 'ab']).pc
    e = d[d.ev != ''].copy()
    e['den'] = (e.den > 0).astype(int)
    xw = np.where(e.x == 1, e.xe.fillna(e.wv), e.wv)
    e['xw'] = np.where(e.den == 1, np.nan_to_num(xw), 0.0)
    e['wv'] = np.where(e.den == 1, e.wv.fillna(0), 0.0)
    e['k'] = e.ev.str.contains('strikeout').astype(int)
    e['bb'] = (e.ev == 'walk').astype(int)
    e['hard'] = ((e.x == 1) & (e.ls >= 95)).astype(int)
    e['same'] = (e.ph == e.st).astype(int)
    e['bst'] = [int((g, b) in bst) for g, b in zip(e.g, e.b)]
    e['pc'] = pa_start.reindex(list(zip(e.g, e.ab))).values
    ent = app.set_index(['g', 'p'])
    k = list(zip(e.g, e.p))
    e['entry_outs'] = ent.outs.reindex(k).values
    e['entry_on'] = ent.on.reindex(k).values
    pa = e[['d', 'g', 'p', 'b', 'inn', 'tto', 'pan', 'sp', 'bst', 'pc', 'den', 'xw', 'wv', 'k', 'bb', 'x', 'hard', 'ls',
            'same', 'rest', 'entry_outs', 'entry_on', 'age_p', 'age_b']].reset_index(drop=True)
    return d, pa, app


def load_people(path='data/raw/players.csv'):
    pe = pd.read_csv(path)
    h = pe.height.fillna('').map(lambda s: (lambda m: int(m[1]) * 12 + int(m[2]) if m else np.nan)(re.search(r"(\d+)' *(\d+)", s)))
    pe['h_cm'] = h * 2.54
    pe['bmi'] = 703 * pe.weight / h ** 2
    pe['exp'] = (pd.Timestamp('2026-07-01') - pd.to_datetime(pe.mlb_debut_date)).dt.days / 365.25
    return pe.set_index('id')


if __name__ == '__main__':
    os.makedirs('data/processed', exist_ok=True)
    pitches, pa, app = build(load_raw())
    for name, t in [('pitches', pitches), ('pa', pa), ('apps', app)]:
        t.to_pickle(f'data/processed/{name}.pkl')
        print(name, len(t))
