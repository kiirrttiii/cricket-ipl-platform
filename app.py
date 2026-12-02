"""IPL win probability app. Run from the project folder with:  python -m streamlit run app.py"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import LinearRegression, LogisticRegression

BASE = Path(__file__).parent
CLEAN = BASE / 'data' / 'clean'
CHARTS = BASE / 'notebooks' / 'charts'
F1 = ['runs_so_far', 'balls_left', 'wickets_left', 'crr']        # first-innings clues
FC = ['runs_needed', 'balls_left', 'wickets_left', 'req_rate']   # chase clues

st.set_page_config(page_title='IPL win probability', layout='wide')


# ---------- data and models (loaded once, then cached) ----------
@st.cache_data
def load():
    m = pd.read_csv(CLEAN / 'matches.csv', dtype={'match_id': str})
    m['year'] = m['date'].str[:4].astype(int)
    b = pd.read_csv(CLEAN / 'balls.csv', dtype={'match_id': str, 'batter_id': str, 'bowler_id': str})
    b['legal'] = ((b['wides'] == 0) & (b['noballs'] == 0)).astype(int)
    first = pd.read_csv(CLEAN / 'first_innings_situations.csv', dtype={'match_id': str})
    first['crr'] = first['runs_so_far'] / ((120 - first['balls_left']).clip(lower=1) / 6)
    first['still_to_come'] = first['final_total'] - first['runs_so_far']
    chase = pd.read_csv(CLEAN / 'chase_situations.csv', dtype={'match_id': str})
    chase['req_rate'] = chase['runs_needed'] / (chase['balls_left'] / 6)
    card = pd.read_csv(CLEAN / 'scorecards.csv', dtype={'match_id': str, 'pid': str})
    return m, b, first, chase, card


PF = ['runs', 'balls', 'sixes', 'wickets', 'balls_bowled', 'conceded', 'won']   # scorecard clues


@st.cache_resource
def train_potm(_card):
    """Player-of-the-match model (as in notebook 02, M3b), learned from 2008-2025."""
    past = _card[_card['year'] <= 2025]
    return LogisticRegression(max_iter=2000).fit(past[PF], past['is_potm'])


@st.cache_resource
def train(_first, _chase, y0, y1):
    """Locked recipe: learn from five seasons (y0..y1)."""
    f = _first[_first['year'].between(y0, y1)]
    c = _chase[_chase['year'].between(y0, y1)]
    score_m = LinearRegression().fit(f[F1], f['still_to_come'])
    win1 = LogisticRegression(max_iter=1000).fit(f[F1], f['bat_first_won'])
    winc = LogisticRegression(max_iter=1000).fit(c[FC], c['chase_won'])
    return score_m, win1, winc


def match_balls(b, m, mid, win1, winc):
    """Every ball of one match with the batting team's win chance before/after it (as in notebook 02, M2)."""
    d = b[b['match_id'] == mid].merge(m[['match_id', 'winner']], on='match_id').copy()
    g = d.groupby('innings')
    d['runs_so_far'] = g['runs_total'].cumsum()
    d['balls_so_far'] = g['legal'].cumsum()
    d['wickets_left'] = 10 - g['is_wicket'].cumsum()
    d['balls_left'] = 120 - d['balls_so_far']
    d['crr'] = d['runs_so_far'] / (d['balls_so_far'].clip(lower=1) / 6)
    target = d.loc[d['innings'] == 1, 'runs_total'].sum() + 1
    d['runs_needed'] = target - d['runs_so_far']
    d['req_rate'] = d['runs_needed'] / (d['balls_left'].clip(lower=1) / 6)
    d['last_ball'] = ~d.duplicated('innings', keep='last')
    i1, i2 = d['innings'] == 1, d['innings'] == 2
    start = pd.DataFrame({'runs_needed': [target], 'balls_left': [120], 'wickets_left': [10], 'req_rate': [target / 20]})
    p_start = winc.predict_proba(start[FC])[0, 1]
    d['p_after'] = np.nan
    d.loc[i1, 'p_after'] = win1.predict_proba(d.loc[i1, F1])[:, 1]
    d.loc[i2, 'p_after'] = winc.predict_proba(d.loc[i2, FC])[:, 1]
    d.loc[i1 & d['last_ball'], 'p_after'] = 1 - p_start
    d.loc[i2 & d['last_ball'], 'p_after'] = (d['winner'] == d['batting_team']).astype(int)
    d['p_before'] = d.groupby('innings')['p_after'].shift(1)
    opening = pd.DataFrame({'runs_so_far': [0], 'balls_left': [120], 'wickets_left': [10], 'crr': [0.0]})
    d.loc[i1, 'p_before'] = d.loc[i1, 'p_before'].fillna(win1.predict_proba(opening[F1])[0, 1])
    d.loc[i2, 'p_before'] = d.loc[i2, 'p_before'].fillna(p_start)
    d['wpa'] = (d['p_after'] - d['p_before']) * 100
    # chasing team's chance on one scale, ball 1-240
    d['chaser_pct'] = np.where(i1, 1 - d['p_after'], d['p_after']) * 100
    d['x'] = np.where(i1, d['balls_so_far'], 120 + d['balls_so_far'])
    return d


m, b, first, chase, card = load()
page = st.sidebar.radio('Page', ['Live win probability', 'Replay a 2026 match', 'Project findings'])

# ---------- page 1: enter a situation ----------
if page == 'Live win probability':
    st.title('Who is winning right now?')
    score_m, win1, winc = train(first, chase, 2022, 2026)
    innings = st.radio('Innings', ['First innings', 'Chase'], horizontal=True)
    c1, c2, c3, c4 = st.columns(4)
    runs = c1.number_input('Runs so far', 0, 350, 90)
    overs = c2.number_input('Overs completed', 0, 19, 10)
    balls = c3.number_input('Balls into the current over', 0, 5, 0)
    wkts = c4.number_input('Wickets lost', 0, 9, 2)
    bowled = max(overs * 6 + balls, 1)
    balls_left, wickets_left = 120 - bowled, 10 - wkts

    if innings == 'First innings':
        x = pd.DataFrame({'runs_so_far': [runs], 'balls_left': [balls_left], 'wickets_left': [wickets_left],
                          'crr': [runs / (bowled / 6)]})
        proj = runs + score_m.predict(x[F1])[0]
        p = win1.predict_proba(x[F1])[0, 1]
        a, b_ = st.columns(2)
        a.metric('Projected final score', f'{proj:.0f}', help='Off by about 18 runs on average (2026 test)')
        b_.metric('Batting team win chance', f'{p * 100:.0f}%')
        st.caption('Rough guide only: the first-innings win chance failed its 2026 test '
                   '(big totals stopped being enough). The projected score held up.')
    else:
        target = st.number_input('Target', 1, 350, 181)
        need = target - runs
        if need <= 0:
            st.success('Target reached: the chasing team has won.')
        else:
            x = pd.DataFrame({'runs_needed': [need], 'balls_left': [balls_left], 'wickets_left': [wickets_left],
                              'req_rate': [need / (balls_left / 6)]})
            p = winc.predict_proba(x[FC])[0, 1]
            st.metric('Chasing team win chance', f'{p * 100:.0f}%',
                      help=f'Needs {need} off {balls_left} balls with {wickets_left} wickets left')
            st.caption('Beat a run-rate rule of thumb on the unseen 2026 season. Exact odds drift with each season.')
    st.caption('Models: logistic / linear regression on the scoreboard, trained on the 5 latest seasons (2022-2026).')

# ---------- page 2: replay a real 2026 match ----------
elif page == 'Replay a 2026 match':
    st.title('Replay a 2026 match, ball by ball')
    st.caption('Models trained on 2021-2025 only, so none of these matches were seen in training.')
    _, win1, winc = train(first, chase, 2021, 2025)
    ids = set(first['match_id']) & set(chase['match_id'])
    games = m[m['match_id'].isin(ids) & (m['year'] == 2026)].sort_values('date')
    labels = {r.match_id: f'{r.date}: {r.team1} vs {r.team2}' for r in games.itertuples()}
    mid = st.selectbox('Match', list(labels), format_func=labels.get)
    d = match_balls(b, m, mid, win1, winc)

    chaser = d.loc[d['innings'] == 2, 'batting_team'].iloc[0]
    bat_first = d.loc[d['innings'] == 1, 'batting_team'].iloc[0]
    wk = d[d['is_wicket'] == 1]
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(d['x'], d['chaser_pct'], color='#1f4e79', linewidth=2)
    ax.scatter(wk['x'], wk['chaser_pct'], color='#c0392b', zorder=3, label='Wicket')
    ax.axhline(50, color='grey', linestyle='--', linewidth=1)
    ax.axvline(120, color='black', linewidth=1)
    ax.set_ylim(0, 100)
    ax.set_xlim(0, 241)
    ax.set_xticks(range(0, 241, 24))
    ax.set_xticklabels(['0', '4', '8', '12', '16', '20 | 0', '4', '8', '12', '16', '20'])
    ax.set_xlabel(f'Overs ({bat_first} bat | {chaser} chase)')
    ax.set_ylabel(f'{chaser} win chance (%)')
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(frameon=False, loc='lower left')
    st.pyplot(fig)

    names = {**dict(zip(d['bowler_id'], d['bowler'])), **dict(zip(d['batter_id'], d['batter']))}
    swing = pd.concat([d.groupby('batter_id')['wpa'].sum(), -d.groupby('bowler_id')['wpa'].sum()]).groupby(level=0).sum()
    table = pd.DataFrame({'player': swing.index.map(names), 'win chance added (% points)': swing.round(1).values})
    st.subheader('Who swung this match?')
    st.caption('Each ball\'s change in win chance goes + to the batter and - to the bowler. '
               'Raw version: over-rewards whoever hits the winning runs; no credit for fielding.')
    left, right = st.columns(2)
    left.write('Helped their team most')
    left.dataframe(table.nlargest(5, 'win chance added (% points)'), hide_index=True)
    right.write('Hurt their team most')
    right.dataframe(table.nsmallest(5, 'win chance added (% points)'), hide_index=True)

    # Player of the match: the real award, the judges' formula, and the biggest swing
    st.subheader('Player of the match: was it deserved?')
    sc = card[card['match_id'] == mid].copy()
    if sc.empty or sc['is_potm'].sum() == 0:
        st.write('No player-of-the-match record for this match.')
    else:
        sc['chance'] = train_potm(card).predict_proba(sc[PF])[:, 1]
        actual = sc.loc[sc['is_potm'] == 1, 'player'].iloc[0]
        model_pick = sc.loc[sc['chance'].idxmax(), 'player']
        top = table.loc[table['win chance added (% points)'].idxmax()]
        a, b2, c = st.columns(3)
        a.metric('Actual award', actual)
        b2.metric('Model\'s pick (scorecard)', model_pick, help='How the judges usually decide: runs, wickets, economy, winning team')
        c.metric('Biggest swing (win chance)', top['player'], help=f"+{top['win chance added (% points)']} % points")
        if actual == top['player']:
            st.success('The award went to the player who swung the match most.')
        else:
            st.info(f'The award went to {actual}, but {top["player"]} moved the win chance most. '
                    'Scorecards and match impact measure different things (and win chance added over-rewards '
                    'whoever hits the winning runs).')

# ---------- page 3: findings ----------
else:
    st.title('Where does ML help in the IPL, and where does it not?')
    st.markdown('**Auction: no reliable edge.** A data-driven squad builder did no better than random valid squads '
                'in a replay of the 2025 auction; six of ten real teams did no better than random either.')
    st.image(str(CHARTS / 'auction_ladder.png'))
    st.markdown('**Inside a match: yes.** The chase model beat a run-rate rule on the unseen 2026 season '
                '(Brier 0.126 vs 0.144), but its percentages ran low in a season where chasing teams won 64%.')
    st.image(str(CHARTS / 'calibration.png'))
    st.image(str(CHARTS / 'whole_match_2026.png'))
    st.markdown('Full write-up: see README.md and the two notebooks.')
