"""상황별 성과 분석과 검증.

1) 상황별 리그 경향 (6~7월)            -> results/league.json
2) 검증 · 모델 · 시계열 (6~9월)        -> results/v2.json
   - 다음 기간(8~9월) 재현
   - 선수별 지표 신뢰도 (홀수/짝수 경기 split-half, 스피어만-브라운)
   - 경험적 베이즈 보정과 다음 기간 예측 오차
   - 체력 vs 익숙함 회귀 (투수 단위 군집 부트스트랩)
   - 교체 출전 불이익 (타자·투수 수준 통제)
   - 불펜 연투 구속 (등판 단위 부트스트랩)
   - 선발 구속 시계열 경보 (EWMA + 단측 CUSUM)
"""
import json
import os

import numpy as np
import pandas as pd

from prepare import load_people

RNG = np.random.default_rng(7)
KMH = 1.609
P1 = ('2026-06-01', '2026-07-31')
P2 = ('2026-08-01', '2026-09-30')


def period(t, p):
    return t[(t.d >= p[0]) & (t.d <= p[1])]


r3 = lambda x: None if pd.isna(x) else round(float(x), 3)
r1 = lambda x: None if pd.isna(x) else round(float(x), 1)
r2 = lambda x: None if pd.isna(x) else round(float(x), 2)


# ---------------------------------------------------------------- 1. 리그 경향
def agg(pa):
    den = pa.den.sum()
    bbe = pa.x.sum()
    return {'PA': int(len(pa)), 'wOBA': r3(pa.wv.sum() / den), 'xwOBA': r3(pa.xw.sum() / den),
            'K': r1(pa.k.mean() * 100), 'BB': r1(pa.bb.mean() * 100), 'Hard': r1(pa.hard.sum() / bbe * 100),
            'EV': r1(pa.loc[pa.x == 1, 'ls'].mean() * KMH)}


def pitch_agg(pt):
    ff = pt[(pt.pt == 'FF') & pt.v.notna()]
    return {'Whiff': r1(pt.wh.sum() / pt.sw.sum() * 100), 'FFkmh': r1(ff.v.mean() * KMH)}


def table(pa, key, order, pitches=None, pkey=None):
    out = []
    for g in order:
        sub = pa[key(pa) == g]
        if not len(sub):
            continue
        row = {'grp': g, **agg(sub)}
        if pitches is not None:
            row.update(pitch_agg(pitches[pkey(pitches) == g]))
        out.append(row)
    return out


def cut(v, edges, labels):
    return pd.cut(v, [-np.inf] + edges + [np.inf], right=False, labels=labels).astype(object)


def league(pitches, pa, people):
    pa, pt = period(pa, P1), period(pitches, P1)
    out = {}
    tto = lambda t: np.where(t.tto >= 3, '3회째+', t.tto.astype('Int64').astype(str) + '회째')
    sp_pa, sp_pt = pa[pa.sp == 1], pt[pt.sp == 1]
    out['P1_TTO'] = table(sp_pa, tto, ['1회째', '2회째', '3회째+'], sp_pt, tto)

    rp = pa[pa.sp == 0]
    ent = lambda t: np.where((t.entry_outs == 0) & (t.entry_on == 0), '이닝 처음 등판',
                             np.where(t.entry_on == 1, '주자 있을 때 교체 투입', '이닝 중간(주자 없음)'))
    out['P2_entry'] = table(rp, ent, ['이닝 처음 등판', '이닝 중간(주자 없음)', '주자 있을 때 교체 투입'])

    rest_l = ['연투(1일)', '2일', '3일', '4~5일', '6일+']
    rest = lambda r: cut(r, [2, 3, 4, 6], rest_l)
    ffr = pt[(pt.sp == 0) & (pt.pt == 'FF') & pt.v.notna() & pt.rest.notna()].copy()
    own = pt[(pt.sp == 0) & (pt.pt == 'FF') & pt.v.notna()].groupby('p').v.mean()
    ffr['dv'] = ffr.v - ffr.p.map(own)
    ffr['grp'] = rest(ffr.rest)
    rp_r = rp[rp.rest.notna()].assign(grp=lambda t: rest(t.rest))
    out['P3_rest'] = [{'grp': g, 'pitches': int((ffr.grp == g).sum()), 'veloDelta': r2(ffr.loc[ffr.grp == g, 'dv'].mean() * KMH),
                       'xwOBA': r3(rp_r.loc[rp_r.grp == g, 'xw'].sum() / rp_r.loc[rp_r.grp == g, 'den'].sum()),
                       'PA': int((rp_r.grp == g).sum())} for g in rest_l]

    age_l = ['24세 이하', '25~27', '28~30', '31~33', '34세 이상']
    h_l = ['180cm 미만', '180~185', '185~190', '190~195', '195cm 이상']
    bmi_l = ['25 미만', '25~27.5', '27.5~30', '30 이상']
    exp_l = ['1년 미만', '1~2년', '3~5년', '6~9년', '10년 이상']
    page = pa.groupby('p').age_p.last()
    out['P4_age'] = table(pa, lambda t: cut(t.age_p, [25, 28, 31, 34], age_l), age_l, pt, lambda t: cut(t.p.map(page), [25, 28, 31, 34], age_l))
    ph = lambda t: cut(t.p.map(people.h_cm), [180, 185, 190, 195], h_l)
    out['P4_height'] = table(pa, ph, h_l, pt, ph)
    pe = lambda t: cut(t.p.map(people.exp), [1, 3, 6, 10], exp_l)
    out['P4_exp'] = table(pa, pe, exp_l, pt, pe)

    pos = lambda t: t.b.map(people.primary_position)
    out['B1_pos'] = table(pa, pos, ['C', '1B', '2B', '3B', 'SS', 'LF', 'CF', 'RF', 'DH'], pt, pos)
    late = pa[pa.inn >= 6]
    out['B2_sub'] = table(late, lambda t: np.where(t.bst == 1, '선발 출전 타자', '교체 출전 타자'), ['선발 출전 타자', '교체 출전 타자'])
    pan = lambda t: np.where(t.pan >= 4, '4번째+', t.pan.astype('Int64').astype(str) + '번째')
    out['B3_PAnum'] = table(pa, pan, ['1번째', '2번째', '3번째', '4번째+'], pt, pan)
    bh = lambda t: cut(t.b.map(people.h_cm), [180, 185, 190, 195], h_l)
    out['B4_height'] = table(pa, bh, h_l)
    bb = lambda t: cut(t.b.map(people.bmi), [25, 27.5, 30], bmi_l)
    out['B4_bmi'] = table(pa, bb, bmi_l)
    bsp = pt[pt.bs.notna()]
    for row in out['B4_bmi']:
        row['BatSpeed'] = r1(bsp.loc[bb(bsp) == row['grp'], 'bs'].mean() * KMH)
    out['B4_age'] = table(pa, lambda t: cut(t.age_b, [25, 28, 31, 34], age_l), age_l)
    be = lambda t: cut(t.b.map(people.exp), [1, 3, 6, 10], exp_l)
    out['B4_exp'] = table(pa, be, exp_l)
    return out


# ---------------------------------------------------------------- 2. 검증
def diff_by(pa, key, cond_a, cond_b, min_a, min_b, var_x):
    """선수별 (조건 B의 xwOBA - 조건 A의 xwOBA)와 표본 오차 분산."""
    out = {}
    for pid, t in pa.groupby(key):
        a, b = t[cond_a(t)], t[cond_b(t)]
        if len(a) >= min_a and len(b) >= min_b:
            out[pid] = {'d': b.xw.mean() - a.xw.mean(), 'na': len(a), 'nb': len(b), 's2': var_x / len(a) + var_x / len(b)}
    return out


def split_half(pa, key, fn):
    """같은 선수의 경기를 홀수/짝수로 나눠 지표를 따로 구하고 상관을 본다."""
    g = pa[[key, 'g']].drop_duplicates().sort_values([key, 'g'])
    g['half'] = g.groupby(key).cumcount() % 2
    pa = pa.merge(g, on=[key, 'g'])
    o, e = fn(pa[pa.half == 1]), fn(pa[pa.half == 0])
    ids = [i for i in o if i in e]
    r = np.corrcoef([o[i]['d'] for i in ids], [e[i]['d'] for i in ids])[0, 1]
    return {'n': len(ids), 'r': r3(r), 'sb': r3(2 * r / (1 + r))}


def empirical_bayes(o):
    ds = np.array([v['d'] for v in o.values()])
    mu = ds.mean()
    tau2 = max(0.0, ds.var(ddof=1) - np.mean([v['s2'] for v in o.values()]))
    for v in o.values():
        v['w'] = tau2 / (tau2 + v['s2'])
        v['ds'] = mu + v['w'] * (v['d'] - mu)
    return {'mu': r3(mu), 'tau': r3(np.sqrt(tau2)), 'w': r2(np.mean([v['w'] for v in o.values()]))}


def ols(X, y):
    return np.linalg.lstsq(X, y, rcond=None)[0]


def cluster_boot(X, y, groups, reps, idx):
    """군집(선수) 단위로 다시 뽑아 계수의 95% 구간을 구한다."""
    codes, uniq = pd.factorize(groups)
    members = [np.flatnonzero(codes == i) for i in range(len(uniq))]
    est = []
    for _ in range(reps):
        pick = np.concatenate([members[i] for i in RNG.integers(0, len(uniq), len(uniq))])
        est.append(ols(X[pick], y[pick])[idx])
    est = np.array(est)
    return [[round(float(np.quantile(est[:, j], .025)), 4), round(float(np.quantile(est[:, j], .975)), 4)] for j in range(len(idx))]


def verify(pitches, pa, app, people):
    name = lambda i: people.full_name.get(i, str(i))
    pa_d = pa[pa.den == 1]
    var_x = pa_d.xw.var(ddof=1)
    out = {}

    # 재현: 6~7월 vs 8~9월
    rep = {}
    for lab, p in [('6~7월', P1), ('8~9월', P2)]:
        t = period(pa, p)
        sp = t[t.sp == 1]
        xwm = lambda s: r3(s.xw.sum() / s.den.sum())
        late = t[t.inn >= 6]
        rep[lab] = {'tto': [xwm(sp[sp.tto == 1]), xwm(sp[sp.tto == 2]), xwm(sp[sp.tto >= 3])],
                    'ttoK': [r1(sp[sp.tto == 1].k.mean() * 100), r1(sp[sp.tto == 2].k.mean() * 100), r1(sp[sp.tto >= 3].k.mean() * 100)],
                    'pan': [xwm(t[t.pan == 1]), xwm(t[t.pan == 2]), xwm(t[t.pan == 3]), xwm(t[t.pan >= 4])],
                    'sub': xwm(late[late.bst == 0]), 'st': xwm(late[late.bst == 1]),
                    'subK': r1(late[late.bst == 0].k.mean() * 100), 'stK': r1(late[late.bst == 1].k.mean() * 100)}
    out['replication'] = rep

    # 선수별 지표 정의
    sp_d = pa_d[(pa_d.sp == 1) & pa_d.tto.notna()]
    tto = lambda t, a, b: diff_by(t, 'p', lambda s: s.tto == 1, lambda s: s.tto >= 3, a, b, var_x)
    pan_d = pa_d[pa_d.pan.notna()]
    pan = lambda t, a, b: diff_by(t, 'b', lambda s: s.pan == 1, lambda s: s.pan >= 3, a, b, var_x)
    overall = lambda t: {p: {'d': s.xw.mean()} for p, s in t.groupby('p') if len(s) >= 150}
    out['reliability'] = {'tto': split_half(sp_d, 'p', lambda t: tto(t, 60, 30)),
                          'pan': split_half(pan_d, 'b', lambda t: pan(t, 40, 60)),
                          'pitcherXw': split_half(pa_d[pa_d.sp == 1], 'p', overall)}

    t1, t2 = tto(period(sp_d, P1), 60, 35), tto(period(sp_d, P2), 40, 20)
    out['eb_tto'] = empirical_bayes(t1)
    mu_t = np.mean([v['d'] for v in t1.values()])
    ids = [i for i in t1 if i in t2]
    raw, shr, fut = (np.array([t1[i]['d'] for i in ids]), np.array([t1[i]['ds'] for i in ids]), np.array([t2[i]['d'] for i in ids]))
    rmse = lambda a: r3(np.sqrt(np.mean((a - fut) ** 2)))
    out['oos_tto'] = {'n': len(ids), 'corrRaw': r3(np.corrcoef(raw, fut)[0, 1]), 'rmseRaw': rmse(raw), 'rmseShr': rmse(shr),
                      'rmseMean': rmse(np.full_like(fut, mu_t))}
    out['pairs'] = [[name(i), r3(t1[i]['d']), r3(t1[i]['ds']), r3(t2[i]['d'])] for i in ids]
    b1, b2 = pan(period(pan_d, P1), 45, 70), pan(period(pan_d, P2), 35, 50)
    out['eb_pan'] = empirical_bayes(b1)
    idb = [i for i in b1 if i in b2]
    fb = np.array([b2[i]['d'] for i in idb])
    out['oos_pan'] = {'n': len(idb), 'rmseRaw': r3(np.sqrt(np.mean((np.array([b1[i]['d'] for i in idb]) - fb) ** 2))),
                      'rmseShr': r3(np.sqrt(np.mean((np.array([b1[i]['ds'] for i in idb]) - fb) ** 2)))}

    # 체력 vs 익숙함: 타자·투수 수준은 200타석 사전값으로 보정한 시즌 xwOBA
    lg = pa_d.xw.mean()
    shrink = lambda k: pa_d.groupby(k).xw.agg(lambda s: (s.sum() + lg * 200) / (len(s) + 200))
    qb, qp = shrink('b'), shrink('p')
    s = pa_d[(pa_d.sp == 1) & pa_d.tto.notna() & pa_d.pc.notna()]
    X = np.column_stack([np.ones(len(s)), s.b.map(qb) - lg, s.p.map(qp) - lg, s.same, (s.tto == 2), (s.tto >= 3), s.pc / 10]).astype(float)
    beta = ols(X, s.xw.values)
    out['fatigue'] = {'n': int(len(s)), 't2': round(float(beta[4]), 4), 't3': round(float(beta[5]), 4), 'pc10': round(float(beta[6]), 4),
                      'ci': cluster_boot(X, s.xw.values, s.p.values, 150, [4, 5, 6])}

    # 경기 내 투구 수별 직구 구속 (그 경기 첫 15구 대비)
    ff = pitches[(pitches.pt == 'FF') & pitches.v.notna()].copy()
    base = ff[ff.pc <= 15].groupby(['g', 'p']).v.agg(['mean', 'size'])
    base = base[base['size'] >= 3]['mean']
    ff = ff.join(base.rename('base'), on=['g', 'p']).dropna(subset=['base'])
    labels = ['0~15구', '16~30구', '31~45구', '46~60구', '61~75구', '76~90구', '91~105구', '106구~']
    ff['bin'] = pd.cut(ff.pc, [-1, 15, 30, 45, 60, 75, 90, 105, np.inf], labels=labels)
    dec = ff.assign(dv=(ff.v - ff.base) * KMH).groupby('bin', observed=True).dv.agg(['mean', 'size'])
    out['decay'] = [[k, r2(v['mean']), int(v['size'])] for k, v in dec.iterrows() if k != '106구~']

    # 교체 출전 불이익 (6회 이후)
    late = pa_d[pa_d.inn >= 6]
    sub = (late.bst == 0).astype(float)
    Xc = np.column_stack([np.ones(len(late)), sub, late.b.map(qb) - lg, late.p.map(qp) - lg, late.same, 1 - late.sp]).astype(float)
    out['sub'] = {'gapRaw': round(float(ols(np.column_stack([np.ones(len(late)), sub]), late.xw.values)[1]), 4),
                  'gapCtl': round(float(ols(Xc, late.xw.values)[1]), 4),
                  'ci': cluster_boot(Xc, late.xw.values, late.b.values, 150, [1])[0],
                  'qbSub': r3(late.loc[sub == 1, 'b'].map(qb).mean()), 'qbSt': r3(late.loc[sub == 0, 'b'].map(qb).mean())}

    # 불펜 연투 구속 (등판 단위 부트스트랩)
    ap = app[(app.sp == 0) & (app.ffn >= 3) & app.rest.notna()]
    rows, diffs = [], []
    for pid, t in ap.groupby('p'):
        bb, oo = t[t.rest <= 1].ffv.values * KMH, t[t.rest >= 2].ffv.values * KMH
        if len(bb) < 8 or len(oo) < 15:
            continue
        dlt = bb.mean() - oo.mean()
        diffs.append(dlt)
        bs = np.sort([RNG.choice(bb, len(bb)).mean() - RNG.choice(oo, len(oo)).mean() for _ in range(1000)])
        rows.append([name(pid), len(bb), len(oo), r2(oo.mean()), r2(dlt), r2(bs[25]), r2(bs[974])])
    rows.sort(key=lambda r: r[4])
    diffs = np.array(diffs)
    lb = np.sort([RNG.choice(diffs, len(diffs)).mean() for _ in range(2000)])
    out['rp'] = {'n': len(rows), 'mean': r2(diffs.mean()), 'ci': [r2(lb[50]), r2(lb[1949])],
                 'sigDrop': sum(r[6] < 0 for r in rows), 'worst': rows[:6], 'best': rows[-3:]}

    # 선발 구속 시계열 경보: 첫 6경기 평균 기준, EWMA(0.3) + 단측 CUSUM(k=0.5, h=4 km/h)
    st = app[(app.sp == 1) & (app.ffn >= 15)].sort_values('d')
    alerts, series = [], {}
    for pid, t in st.groupby('p'):
        if len(t) < 12:
            continue
        v = t.ffv.values * KMH
        base = v[:6].mean()
        S, hit, ew, ewl = 0.0, None, base, []
        for i, x in enumerate(v):
            ew = 0.3 * x + 0.7 * ew
            ewl.append(r2(ew))
            if i < 6:
                continue
            S = max(0.0, S + (base - x) - 0.5)
            if hit is None and S > 4:
                hit = i
        series[name(pid)] = {'n': name(pid), 'd': [x[5:] for x in t.d], 'v': [r2(x) for x in v], 'ew': ewl, 'base': r2(base),
                             'alert': t.d.iloc[hit][5:] if hit is not None else None}
        if hit is not None:
            after = v[hit:]
            alerts.append([name(pid), len(v), r1(base), t.d.iloc[hit][5:], r1(after.mean()), r1(after.mean() - base), len(after)])
    alerts.sort(key=lambda r: r[5])
    out['cusum'] = {'starters': len(series), 'n_alerts': len(alerts)}
    out['alerts'] = alerts[:8]
    out['series'] = [series[n] for n in ['Dylan Cease', 'MacKenzie Gore', 'Paul Skenes'] if n in series]
    return out


def main():
    os.makedirs('results', exist_ok=True)
    pitches = pd.read_pickle('data/processed/pitches.pkl')
    pa = pd.read_pickle('data/processed/pa.pkl')
    app = pd.read_pickle('data/processed/apps.pkl')
    people = load_people()
    json.dump(league(pitches, pa, people), open('results/league.json', 'w'), ensure_ascii=False, indent=1)
    json.dump(verify(pitches, pa, app, people), open('results/v2.json', 'w'), ensure_ascii=False, indent=1)
    print('saved results/league.json, results/v2.json')


if __name__ == '__main__':
    main()
