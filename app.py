"""IPL analytics app. Run from the project folder with:  python -m streamlit run app.py"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.optimize import Bounds, LinearConstraint, milp
from sklearn.linear_model import LinearRegression, LogisticRegression

BASE = Path(__file__).parent
CLEAN = BASE / 'app_data' if (BASE / 'app_data').exists() else BASE / 'data' / 'clean'   # small copy for hosting
RAW = BASE / 'data' / 'raw'
CHARTS = BASE / 'notebooks' / 'charts'

F1 = ['runs_so_far', 'balls_left', 'wickets_left', 'crr']        # first-innings clues
FC_OLD = ['runs_needed', 'balls_left', 'wickets_left', 'req_rate']                  # chase scoreboard clues
FC = FC_OLD + ['bowl_left_econ']                                                   # + bowling still to come
F1P = F1 + ['bat_left_best', 'bat_left_sum', 'bowl_left_econ']                    # first innings + player clues
PF = ['runs', 'balls', 'sixes', 'wickets', 'balls_bowled', 'conceded', 'won']   # scorecard clues

# Auction rules and role limits, as in notebook 01
PURSE_2025 = {'PBKS': 110.5, 'RCB': 83, 'DC': 73, 'GT': 69, 'LSG': 69,
              'KKR': 51, 'CSK': 55, 'MI': 45, 'SRH': 45, 'RR': 41}
MIN_SQUAD, MAX_SQUAD, MAX_OVERSEAS = 18, 25, 8
ROLE_LIMITS = {'Opener / top order': (3, 5), 'Middle-order batter': (3, 5), 'Batting all-rounder': (2, 4),
               'Bowling all-rounder': (1, 3), 'New-ball pacer': (2, 4), 'Death-overs pacer': (2, 4),
               'Spinner': (2, 4)}
FALLBACK = {'BAT': 'Batter (unproven)', 'WK': 'Batter (unproven)',
            'BOWL': 'Bowler (unproven)', 'AR': 'All-rounder (unproven)'}

# Palette: teal with ball-red for wickets and warnings
PITCH, TURF, BALL, INK, CHALK, LINE = '#0F5E63', '#4F8A8E', '#B3261E', '#1C1F1D', '#F5F8F8', '#D3DEDF'

st.set_page_config(page_title='Outfield: IPL analytics', page_icon='🏏', layout='wide')
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Barlow:wght@400;500;600&family=Barlow+Condensed:wght@500;600;700&display=swap');
html, body, [class*="css"], .stMarkdown, p, li, label, input, textarea, button {{ font-family: 'Barlow', sans-serif; }}
h1, h2, h3 {{ font-family: 'Barlow Condensed', sans-serif !important; color: {PITCH} !important; letter-spacing: 0.01em; }}
h1 {{ font-size: 3.2rem !important; font-weight: 700 !important; line-height: 1.02 !important; }}
h2 {{ font-size: 1.9rem !important; font-weight: 600 !important; }}
h3 {{ font-size: 1.35rem !important; font-weight: 600 !important; }}
.block-container {{ max-width: 1100px; padding-top: 4.5rem; }}
/* app chrome: teal top bar with the page links, no developer buttons */
header[data-testid="stHeader"] {{ background: {PITCH}; height: 3.4rem; }}
header[data-testid="stHeader"] a, header[data-testid="stHeader"] span, header[data-testid="stHeader"] p {{ color: {CHALK} !important; }}
[data-testid="stToolbarActions"], [data-testid="stAppDeployButton"], [data-testid="stMainMenu"], .stDeployButton, #MainMenu, footer {{ display: none !important; }}
/* home page links as tiles */
[data-testid="stPageLink"] a {{ background: white; border: 1px solid {LINE}; border-radius: 6px; padding: 12px 16px; }}
[data-testid="stPageLink"] a:hover {{ border-color: {PITCH}; }}
[data-testid="stPageLink"] p {{ font-family: 'Barlow Condensed', sans-serif; font-size: 1.3rem; font-weight: 600; color: {PITCH}; }}
/* scoreboard panels */
.board {{ background: {PITCH}; color: {CHALK}; border-radius: 6px; padding: 18px 22px 14px; margin-bottom: 18px; }}
.board .num {{ font-family: 'Barlow Condensed', sans-serif; font-weight: 700; font-size: 4.6rem; line-height: 1; }}
.board .lab {{ font-size: 0.95rem; opacity: 0.85; margin-top: 6px; }}
.board.small .num {{ font-size: 2.6rem; }}
/* the live score line */
.score {{ background: {INK}; color: {CHALK}; border-radius: 6px; padding: 14px 22px; display: flex;
          justify-content: space-between; align-items: baseline; flex-wrap: wrap; gap: 8px; margin: 6px 0 14px; }}
.score .main {{ font-family: 'Barlow Condensed', sans-serif; font-weight: 700; font-size: 2.6rem; line-height: 1; }}
.score .side {{ font-size: 1rem; opacity: 0.85; }}
/* tug-of-war win bar */
.tug-labels {{ display: flex; justify-content: space-between; font-family: 'Barlow Condensed', sans-serif;
               font-weight: 600; font-size: 1.5rem; color: {INK}; }}
.tug-labels .pa {{ color: {PITCH}; }}
.tug {{ display: flex; height: 18px; border-radius: 9px; overflow: hidden; background: {LINE}; margin: 4px 0 4px; }}
.tug .a {{ background: {PITCH}; transition: width 0.4s ease; }}
.tug .b {{ background: #8C9A9B; flex: 1; }}
@media (prefers-reduced-motion: reduce) {{ .tug .a {{ transition: none; }} }}
.note {{ border-left: 3px solid {BALL}; padding: 8px 14px; background: #FBEDEC; color: {INK}; margin: 8px 0 16px; }}
.lede {{ font-size: 1.2rem; max-width: none; color: {INK}; line-height: 1.5; }}
.ball {{ font-size: 1.05rem; color: {INK}; margin: 2px 0 10px; }}
.ball.w {{ color: {BALL}; font-weight: 600; }}
</style>""", unsafe_allow_html=True)

SHORT = {'Royal Challengers Bengaluru': 'RCB', 'Royal Challengers Bangalore': 'RCB', 'Mumbai Indians': 'MI',
         'Chennai Super Kings': 'CSK', 'Kolkata Knight Riders': 'KKR', 'Rajasthan Royals': 'RR',
         'Delhi Capitals': 'DC', 'Punjab Kings': 'PBKS', 'Sunrisers Hyderabad': 'SRH',
         'Gujarat Titans': 'GT', 'Lucknow Super Giants': 'LSG'}
TEAMS = sorted(set(SHORT.values()))


def short(team):
    return SHORT.get(team, team)


def tug(team_a, p_a, team_b):
    """Win-chance bar: team_a (teal) against team_b."""
    st.markdown(f'<div class="tug-labels"><span class="pa">{team_a} {p_a:.0f}%</span>'
                f'<span>{100 - p_a:.0f}% {team_b}</span></div>'
                f'<div class="tug"><div class="a" style="width:{p_a:.1f}%"></div><div class="b"></div></div>',
                unsafe_allow_html=True)


def scoreline(main, side=''):
    st.markdown(f'<div class="score"><span class="main">{main}</span><span class="side">{side}</span></div>',
                unsafe_allow_html=True)


def board(number, label, small=False):
    """Scoreboard panel: the one bold element of the design."""
    st.markdown(f'<div class="board{" small" if small else ""}"><div class="num">{number}</div>'
                f'<div class="lab">{label}</div></div>', unsafe_allow_html=True)


def note(text):
    st.markdown(f'<div class="note">{text}</div>', unsafe_allow_html=True)


# ---------- match data and models ----------
@st.cache_data
def load_match():
    m = pd.read_csv(CLEAN / 'matches.csv', dtype={'match_id': str})
    m['year'] = m['date'].str[:4].astype(int)
    b = pd.read_csv(CLEAN / 'balls.csv', dtype={'match_id': str, 'batter_id': str, 'bowler_id': str})
    b['legal'] = ((b['wides'] == 0) & (b['noballs'] == 0)).astype(int)
    first = pd.read_csv(CLEAN / 'first_innings_situations.csv', dtype={'match_id': str})
    first['crr'] = first['runs_so_far'] / ((120 - first['balls_left']).clip(lower=1) / 6)
    first['still_to_come'] = first['final_total'] - first['runs_so_far']
    chase = pd.read_csv(CLEAN / 'chase_situations_players.csv', dtype={'match_id': str})   # notebook 02, P4
    first_p = pd.read_csv(CLEAN / 'first_innings_players.csv', dtype={'match_id': str})   # notebook 02, P9
    card = pd.read_csv(CLEAN / 'scorecards.csv', dtype={'match_id': str, 'pid': str})
    return m, b, first, chase, first_p, card


@st.cache_resource
def train(_first, _chase, _first_p, y0, y1):
    """Locked recipes, learned from five seasons (y0..y1)."""
    f = _first[_first['year'].between(y0, y1)]
    c = _chase[_chase['year'].between(y0, y1)]
    fp = _first_p[_first_p['year'].between(y0, y1)]
    return {'score': LinearRegression().fit(f[F1], f['still_to_come']),               # projected score, scoreboard
            'score_p': LinearRegression().fit(fp[F1P], fp['still_to_come']),         # projected score, + players
            'win1': LogisticRegression(max_iter=1000).fit(f[F1], f['bat_first_won']),  # first-innings win %
            'chase': LogisticRegression(max_iter=2000).fit(c[FC], c['chase_won']),     # chase win %, + bowling left
            'chase_old': LogisticRegression(max_iter=2000).fit(c[FC_OLD], c['chase_won'])}  # for WPA


@st.cache_resource
def train_potm(_card):
    past = _card[_card['year'] <= 2025]
    return LogisticRegression(max_iter=2000).fit(past[PF], past['is_potm'])


def match_balls(b, m, first_p, chase, mid, mods):
    """Every ball of one match with the batting team's win chance before/after it (notebook 02, M2 + M4)."""
    d = b[(b['match_id'] == mid) & (b['innings'] <= 2)].merge(m[['match_id', 'winner']], on='match_id').copy()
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
    clues = pd.concat([
        first_p[first_p['match_id'] == mid][['over', 'ball_in_over', 'bat_left_best', 'bat_left_sum', 'bowl_left_econ']].assign(innings=1),
        chase[chase['match_id'] == mid][['over', 'ball_in_over', 'bowl_left_econ']].assign(innings=2)
    ]).drop_duplicates(['innings', 'over', 'ball_in_over'], keep='last')
    d = d.merge(clues, on=['innings', 'over', 'ball_in_over'], how='left')
    for col in ['bat_left_best', 'bat_left_sum', 'bowl_left_econ']:
        d[col] = d.groupby('innings')[col].transform(lambda s: s.ffill().bfill())
    i1, i2 = d['innings'] == 1, d['innings'] == 2
    econ0 = d.loc[i2, 'bowl_left_econ'].dropna()
    econ0 = econ0.iloc[0] if len(econ0) else chase['bowl_left_econ'].median()
    d.loc[i2, 'bowl_left_econ'] = d.loc[i2, 'bowl_left_econ'].fillna(econ0)
    win1 = mods['win1']
    start = pd.DataFrame({'runs_needed': [target], 'balls_left': [120], 'wickets_left': [10], 'req_rate': [target / 20],
                          'bowl_left_econ': [econ0]})
    opening = pd.DataFrame({'runs_so_far': [0], 'balls_left': [120], 'wickets_left': [10], 'crr': [0.0]})

    def path(chase_model, fc):
        """Batting team's win chance after and before every ball, using the given chase model."""
        p_start = chase_model.predict_proba(start[fc])[0, 1]
        after = pd.Series(np.nan, index=d.index)
        after[i1] = win1.predict_proba(d.loc[i1, F1])[:, 1]
        after[i2] = chase_model.predict_proba(d.loc[i2, fc])[:, 1]
        after[i1 & d['last_ball']] = 1 - p_start
        after[i2 & d['last_ball']] = (d.loc[i2 & d['last_ball'], 'winner'] == d.loc[i2 & d['last_ball'], 'batting_team']).astype(int)
        before = after.groupby(d['innings']).shift(1)
        before[i1] = before[i1].fillna(win1.predict_proba(opening[F1])[0, 1])
        before[i2] = before[i2].fillna(p_start)
        return after, before

    d['p_after'], d['p_before'] = path(mods['chase'], FC)           # the curve: chase model + bowling left
    old_after, old_before = path(mods['chase_old'], FC_OLD)         # WPA: scoreboard-only model (fair to good bowlers)
    d['wpa'] = (old_after - old_before) * 100
    d['proj'] = np.nan                                              # first innings: projected total, + player clues
    ok = i1 & d[F1P].notna().all(axis=1)
    if ok.any():
        d.loc[ok, 'proj'] = d.loc[ok, 'runs_so_far'] + mods['score_p'].predict(d.loc[ok, F1P])
    d['chaser_pct'] = np.where(i1, 1 - d['p_after'], d['p_after']) * 100
    d['x'] = np.where(i1, d['balls_so_far'], 120 + d['balls_so_far'])
    d['label'] = (d['innings'].map({1: '1st inns', 2: 'Chase'}) + ' ' + d['over'].astype(str) + '.'
                  + d['ball_in_over'].astype(str) + ': ' + d['batter'] + ' vs ' + d['bowler']
                  + ', ' + d['runs_total'].astype(str) + ' run(s)' + np.where(d['is_wicket'] == 1, ', WICKET', ''))
    return d


# ---------- auction data ----------
@st.cache_data
def load_auction():
    pools = pd.read_csv(CLEAN / 'pools_2022_2025.csv', dtype={'identifier': str})
    roles = pd.read_csv(CLEAN / 'roles_2025_auction.csv', dtype={'player_id': str})
    pool = pools[pools['auction_year'] == 2025].copy()
    pool = pool.merge(roles[['player_id', 'role']].rename(columns={'player_id': 'identifier', 'role': 'play_role'}),
                      on='identifier', how='left')
    pool['play_role'] = pool['play_role'].fillna(pool['role'].str.strip().map(FALLBACK))
    # Newcomer rule (O6): newcomers get the typical value of newcomers sold in 2022-2024
    early = pools[(pools['status'] == 'sold') & pools['auction_year'].between(2022, 2024) & (pools['has_history'] == 0)]
    newcomer_value = early['actual_impact'].fillna(0).mean()
    # The full 2025 auction list (sold + unsold) if notebook 01 saved it; otherwise sold players only
    full = (CLEAN / 'guide_list_2025.csv').exists()
    if full:
        guide = pd.read_csv(CLEAN / 'guide_list_2025.csv', dtype={'identifier': str})
    else:
        guide = pool[pool['status'] == 'sold'][['player', 'identifier', 'play_role', 'overseas', 'has_history', 'pred_impact']].copy()
        raw_file = CLEAN / 'auction_2025.csv' if (CLEAN / 'auction_2025.csv').exists() else RAW / 'auctions' / 'auction_2025.csv'
        raw = pd.read_csv(raw_file).drop_duplicates()
        raw['player'] = raw['Players'].str.strip()
        raw['base_cr'] = pd.to_numeric(raw['Base'].astype(str).str.replace(r'[^0-9.]', '', regex=True), errors='coerce')
        guide = guide.merge(raw[['player', 'base_cr']].drop_duplicates('player'), on='player', how='left')
    return pool, guide, newcomer_value, full


def build_squad(pool, team, newcomer_value):
    """Notebook 01, step 4c + O6: best predicted squad within money, size, overseas and role rules."""
    kept = pool[(pool['status'] == 'retained') & (pool['team'] == team)]
    avail = pool[pool['status'] == 'sold'].reset_index(drop=True)
    score = avail['pred_impact'].where(avail['has_history'] == 1, newcomer_value - 0.01 * avail['price_cr']).to_numpy()
    n = len(avail)
    rows = [avail['price_cr'].to_numpy(), np.ones(n), avail['overseas'].fillna(0).to_numpy()]
    lb = [0, max(0, MIN_SQUAD - len(kept)), 0]
    ub = [PURSE_2025[team], MAX_SQUAD - len(kept), MAX_OVERSEAS - kept['overseas'].fillna(0).sum()]
    for role, (lo, hi) in ROLE_LIMITS.items():
        have = (kept['play_role'] == role).sum()
        rows.append((avail['play_role'] == role).astype(int).to_numpy())
        lb.append(max(0, lo - have))
        ub.append(max(0, hi - have))
    res = milp(c=-score, constraints=LinearConstraint(np.vstack(rows), lb=lb, ub=ub),
               integrality=np.ones(n), bounds=Bounds(0, 1), options={'time_limit': 20})
    return kept, (avail[res.x.round() == 1] if res.x is not None else None), avail


@st.cache_data(show_spinner=False)
def squad_for(team):
    """The model's squad for one team: read from the notebook's saved file, or worked out here if it's missing."""
    pool, _, newcomer_value, _ = load_auction()
    saved = CLEAN / 'squads_2025.csv'
    if not saved.exists():
        return build_squad(pool, team, newcomer_value)
    squads = pd.read_csv(saved, dtype={'identifier': str})
    kept = pool[(pool['status'] == 'retained') & (pool['team'] == team)]
    avail = pool[pool['status'] == 'sold'].reset_index(drop=True)
    bought = squads[squads['squad_team'] == team].drop(columns='squad_team')
    return kept, (bought if len(bought) else None), avail


m, b, first, chase, first_p, card = load_match()


# ---------- home ----------
def home():
    st.title('Read an IPL match the way the numbers do')
    st.markdown('<p class="lede">Win chances after every ball, the players who really swung each game, and an honest '
                'look at whether data can beat the auction. Built on every IPL ball since 2008.</p>',
                unsafe_allow_html=True)
    a, b_, c = st.columns(3)
    with a:
        board('0.108', 'Chase model Brier score on the unseen 2026 season (run-rate rule: 0.144; lower is better)', small=True)
    with b_:
        board('18.5', 'Runs off, on average, when projecting a first-innings total in 2026 (rule of thumb: 29.3)', small=True)
    with c:
        board('6 / 10', 'Real IPL teams whose 2025 auction buys did no better than random squads', small=True)
    st.markdown('### Start here')
    x, y = st.columns(2)
    with x:
        st.page_link(PAGES['live'], label='Match centre: who is winning right now?', icon='🏏', width='stretch')
        st.caption('Type in the score of any match in progress.')
        st.page_link(PAGES['replay'], label='Replay a 2026 match, ball by ball', icon='⏪', width='stretch')
        st.caption('Scrub through a real game, see who swung it, and check the player-of-the-match award.')
    with y:
        st.page_link(PAGES['guide'], label='Pre-auction guide', icon='📋', width='stretch')
        st.caption('Role gaps and targets for the 2025 mega auction. For fun, with warnings.')
        st.page_link(PAGES['builder'], label='Squad builder', icon='🧮', width='stretch')
        st.caption('What would the model have bought, and how did that go?')
        st.page_link(PAGES['found'], label='What we found', icon='📈', width='stretch')
        st.caption('The charts behind the conclusions.')


# ---------- match centre ----------
def live():
    st.title('Match centre')
    mods = train(first, chase, first_p, 2022, 2026)
    t1, t2 = st.columns(2)
    bat = t1.selectbox('Batting now', TEAMS, index=TEAMS.index('RCB'))
    bowl = t2.selectbox('Bowling', [t for t in TEAMS if t != bat], index=0)
    innings = st.segmented_control('Innings', ['First innings', 'Chase'], default='First innings')
    c1, c2, c3, c4 = st.columns(4)
    runs = c1.number_input('Runs', 0, 350, 90)
    wkts = c2.number_input('Wickets lost', 0, 9, 2)
    overs = c3.number_input('Overs completed', 0, 19, 10)
    balls = c4.number_input('Balls into the over', 0, 5, 0)
    bowled = max(overs * 6 + balls, 1)
    balls_left, wickets_left = 120 - bowled, 10 - wkts

    if innings == 'Chase':
        target = st.number_input('Target', 1, 350, 181)
        q25, q50, q75 = chase['bowl_left_econ'].quantile([0.25, 0.5, 0.75])
        bowling = st.segmented_control(f'{bowl}\'s bowling still to come',
                                       ['Strong: best bowlers have overs left', 'Average', 'Weak: best bowlers used up'],
                                       default='Average')
        bowl_econ = {'Strong: best bowlers have overs left': q25, 'Average': q50,
                     'Weak: best bowlers used up': q75}.get(bowling, q50)
        need = target - runs
        scoreline(f'{bat} {runs}/{wkts}', f'{overs}.{balls} overs · target {target}')
        if need <= 0:
            st.success(f'Target reached: {bat} have won.')
            return
        x = pd.DataFrame({'runs_needed': [need], 'balls_left': [balls_left], 'wickets_left': [wickets_left],
                          'req_rate': [need / (balls_left / 6)], 'bowl_left_econ': [bowl_econ]})
        p = mods['chase'].predict_proba(x[FC])[0, 1] * 100
        tug(bat, p, bowl)
        st.caption(f'{need} needed off {balls_left} balls, required rate {need / (balls_left / 6):.1f} an over. '
                   'The model uses the scoreboard plus how good the remaining bowling is; it beat a run-rate rule on the unseen 2026 season.')
    else:
        x = pd.DataFrame({'runs_so_far': [runs], 'balls_left': [balls_left], 'wickets_left': [wickets_left],
                          'crr': [runs / (bowled / 6)]})
        proj = runs + mods['score'].predict(x[F1])[0]
        p = mods['win1'].predict_proba(x[F1])[0, 1] * 100
        scoreline(f'{bat} {runs}/{wkts}', f'{overs}.{balls} overs · run rate {runs / (bowled / 6):.1f}')
        left, right = st.columns([3, 2])
        with left:
            board(f'{proj:.0f}', f'Projected total for {bat}. Usually lands between {proj - 18:.0f} and {proj + 18:.0f}: '
                                 'in the unseen 2026 season it was about 18 runs off on average.')
        with right:
            board(f'{runs / (bowled / 6) * 20:.0f}', 'Simple rule of thumb: current run rate × 20 overs '
                                                      '(about 29 runs off on average in 2026)', small=True)
        tug(bat, p, bowl)
        note('The projected total held up in the 2026 test (about 18 runs off on average). The first-innings win '
             'chance did not: in 2026 record totals stopped being enough, so treat it as a rough guide.')
    st.caption('Models trained on the five latest seasons (2022–2026). The chase model also uses how good the remaining bowling is; '
               'the first-innings models read the scoreboard only.')


# ---------- replay ----------
def replay():
    st.title('Replay a 2026 match')
    mods = train(first, chase, first_p, 2021, 2025)
    ids = set(first['match_id']) & set(chase['match_id'])
    games = m[m['match_id'].isin(ids) & (m['year'] == 2026)].sort_values('date')
    labels = {r.match_id: f'{r.date}: {r.team1} vs {r.team2}' for r in games.itertuples()}
    default = next((i for i, r in enumerate(games.itertuples()) if r.date == '2026-05-10'
                    and {'Royal Challengers Bengaluru', 'Mumbai Indians'} == {r.team1, r.team2}), 0)
    mid = st.selectbox('Match', list(labels), index=default, format_func=labels.get)
    d = match_balls(b, m, first_p, chase, mid, mods).reset_index(drop=True)
    bat_first = d.loc[d['innings'] == 1, 'batting_team'].iloc[0]
    chaser = d.loc[d['innings'] == 2, 'batting_team'].iloc[0]
    winner = d['winner'].iloc[0]
    tot = d.groupby('innings').agg(r=('runs_total', 'sum'), w=('is_wicket', 'sum'))
    st.markdown(f'**{short(bat_first)} {tot.loc[1, "r"]}/{tot.loc[1, "w"]}** · '
                f'**{short(chaser)} {tot.loc[2, "r"]}/{tot.loc[2, "w"]}** · {winner} won')
    st.caption('Models trained on 2021–2025 only, so this match was never seen in training. The win curve and the '
               'projected total also know which batters and bowlers are still to come.')

    i = st.slider('Move through the match, ball by ball', 1, len(d), len(d)) - 1
    row = d.iloc[i]
    team = row['batting_team']
    overs_txt = f'{int(row["balls_so_far"]) // 6}.{int(row["balls_so_far"]) % 6}'
    side = f'{overs_txt} overs'
    if row['innings'] == 2 and i == len(d) - 1:
        side += f' · {short(winner)} won'
    elif row['innings'] == 2:
        side += f' · need {int(row["runs_needed"])} off {int(row["balls_left"])}'
    elif row['last_ball']:
        side += f' · target {int(tot.loc[1, "r"]) + 1}'
    elif pd.notna(row.get('proj')):
        side += f' · on track for about {row["proj"]:.0f}'
    scoreline(f'{short(team)} {int(row["runs_so_far"])}/{10 - int(row["wickets_left"])}', side)
    tug(short(chaser), row['chaser_pct'], short(bat_first))
    st.markdown(f'<p class="ball{" w" if row["is_wicket"] == 1 else ""}">This ball: {row["label"]}</p>',
                unsafe_allow_html=True)

    wk = d[d['is_wicket'] == 1]
    fig = go.Figure()
    fig.add_hline(y=50, line_dash='dot', line_color='#9AABAC')
    fig.add_vline(x=120, line_color=INK, line_width=1)
    fig.add_vline(x=row['x'], line_color=BALL, line_width=1.5, line_dash='dash')
    fig.add_trace(go.Scatter(x=d['x'], y=d['chaser_pct'], mode='lines', line=dict(color=PITCH, width=2.5),
                             text=d['label'], hovertemplate='%{text}<br>' + short(chaser) + ': %{y:.0f}%<extra></extra>',
                             name=f'{short(chaser)} win chance'))
    fig.add_trace(go.Scatter(x=wk['x'], y=wk['chaser_pct'], mode='markers', marker=dict(color=BALL, size=9),
                             text=wk['label'], hovertemplate='%{text}<extra></extra>', name='Wicket'))
    fig.update_layout(height=330, margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor='white', paper_bgcolor='white',
                      font=dict(family='Barlow, sans-serif', color=INK), legend=dict(orientation='h', y=1.1),
                      yaxis=dict(range=[0, 100], title=f'{short(chaser)} win chance (%)', gridcolor=LINE),
                      xaxis=dict(range=[0, 241], tickvals=list(range(0, 241, 24)),
                                 ticktext=['0', '4', '8', '12', '16', '20 | 0', '4', '8', '12', '16', '20'],
                                 title=f'Overs: {short(bat_first)} bat, then {short(chaser)} chase', gridcolor=LINE))
    st.plotly_chart(fig, width='stretch')

    names = {**dict(zip(d['bowler_id'], d['bowler'])), **dict(zip(d['batter_id'], d['batter']))}
    swing = pd.concat([d.groupby('batter_id')['wpa'].sum(), -d.groupby('bowler_id')['wpa'].sum()]).groupby(level=0).sum()
    table = pd.DataFrame({'Player': swing.index.map(names), 'Win chance added (% points)': swing.round(1).values})
    st.markdown('### Who swung this match?')
    st.caption('Each ball\'s change in win chance goes to the batter (+) and the bowler (−), measured with the '
               'scoreboard-only model so good bowlers get full credit. It over-rewards whoever hits the winning runs '
               'and gives no credit for fielding.')
    left, right = st.columns(2)
    left.markdown('**Helped their team most**')
    left.dataframe(table.nlargest(5, 'Win chance added (% points)'), hide_index=True, width='stretch')
    right.markdown('**Hurt their team most**')
    right.dataframe(table.nsmallest(5, 'Win chance added (% points)'), hide_index=True, width='stretch')

    st.markdown('### Player of the match: was it deserved?')
    sc = card[card['match_id'] == mid].copy()
    if sc.empty or sc['is_potm'].sum() == 0:
        st.write('There is no player-of-the-match record for this match.')
        return
    sc['chance'] = train_potm(card).predict_proba(sc[PF])[:, 1]
    actual = sc.loc[sc['is_potm'] == 1, 'player'].iloc[0]
    model_pick = sc.loc[sc['chance'].idxmax(), 'player']
    top = table.loc[table['Win chance added (% points)'].idxmax()]
    a, b_, c = st.columns(3)
    with a:
        board(actual, 'Actual award', small=True)
    with b_:
        board(model_pick, 'The judges\' usual formula would pick (runs, wickets, economy, winning team)', small=True)
    with c:
        board(top['Player'], f"Biggest swing in win chance (+{top['Win chance added (% points)']} points)", small=True)
    if actual == top['Player']:
        st.success('The award went to the player who swung the match most.')
    else:
        st.info(f'The award went to {actual}, but {top["Player"]} moved the win chance most. '
                'Scorecards and match impact measure different things.')


# ---------- pre-auction guide ----------
def guide_page():
    st.title('Pre-auction guide')
    st.markdown('<p class="lede">The 2025 mega auction, the night before: what is your squad missing, '
                'and who is worth a look?</p>', unsafe_allow_html=True)
    note('<b>For fun, not for real bidding.</b> Our tests showed that public stats give no reliable edge at the '
         'auction: among players who reach it, predictions barely beat chance, and the final 2026 test failed. '
         'Use the role gaps; take the hint column with a large pinch of salt.')
    pool, guide, _, full = load_auction()
    if not full:
        st.caption('Showing players who were sold in 2025. Save the full list (with unsold players) from notebook 01 '
                   'to see everyone who was in the auction.')
    team = st.segmented_control('Your team', sorted(PURSE_2025), default='RCB')
    if not team:
        return
    kept = pool[(pool['status'] == 'retained') & (pool['team'] == team)]
    a, b_, c = st.columns(3)
    with a:
        board(f'₹{PURSE_2025[team]} cr', 'Money left after retentions', small=True)
    with b_:
        board(MAX_SQUAD - len(kept), 'Squad slots left', small=True)
    with c:
        board(int(MAX_OVERSEAS - kept['overseas'].fillna(0).sum()), 'Overseas slots left', small=True)
    st.write('Kept: ' + ', '.join(kept['player']))

    gaps = pd.DataFrame([{'Role': r, 'Have': int((kept['play_role'] == r).sum()), 'Min': lo, 'Max': hi}
                         for r, (lo, hi) in ROLE_LIMITS.items()])
    gaps['Must buy'] = (gaps['Min'] - gaps['Have']).clip(lower=0)
    st.markdown('### What the squad is missing')
    st.dataframe(gaps, hide_index=True, width='stretch')

    g = guide.copy()
    g['Evidence'] = np.where(g['has_history'] == 1, 'Played IPL last season', 'Newcomer: use your own judgement')
    g['Hint'] = g['pred_impact'].where(g['has_history'] == 1).round(1)
    g['Overseas'] = g['overseas'].map({1: 'Yes', 0: 'No'}).fillna('Unknown')
    g['Base price (₹ cr)'] = g['base_cr']
    st.markdown('### Who to look at')
    for role in gaps.loc[gaps['Must buy'] > 0, 'Role']:
        opts = g[g['play_role'] == role].sort_values('Hint', ascending=False, na_position='last')
        with st.expander(f'{role}: need at least {int(gaps.set_index("Role").loc[role, "Must buy"])}'):
            st.dataframe(opts[['player', 'Overseas', 'Base price (₹ cr)', 'Evidence', 'Hint']]
                         .rename(columns={'player': 'Player'}).head(8), hide_index=True, width='stretch')


# ---------- squad builder ----------
def builder_page():
    st.title('Squad builder')
    st.markdown('<p class="lede">Give the model a team\'s 2025 budget and the IPL rules. What would it buy, '
                'and how would that have gone?</p>', unsafe_allow_html=True)
    note('<b>For fun, not for real bidding.</b> In the 2025 replay this builder did no better than random valid '
         'squads (average −79 vs −78), and the final 2026 test failed. It shows how the optimiser works, not a '
         'winning strategy. It assumes every player costs what they really sold for in 2025.')
    team = st.segmented_control('Team', sorted(PURSE_2025), default='RCB')
    if not team:
        return
    with st.spinner(f'Building the best squad for {team}...'):
        kept, bought, avail = squad_for(team)
    if bought is None:
        st.error('No squad fits all the rules with this budget. Try another team.')
        return
    real = avail[avail['team'] == team]
    a, b_, c = st.columns(3)
    with a:
        board(f'₹{bought["price_cr"].sum():.1f} cr', f'Spent of ₹{PURSE_2025[team]} cr', small=True)
    with b_:
        board(len(kept) + len(bought), 'Players in the squad (kept + bought)', small=True)
    with c:
        board(int(kept['overseas'].fillna(0).sum() + bought['overseas'].fillna(0).sum()), 'Overseas players', small=True)
    show = bought[['player', 'play_role', 'price_cr', 'overseas', 'pred_impact']].rename(columns={
        'player': 'Player', 'play_role': 'Role', 'price_cr': 'Price (₹ cr)', 'overseas': 'Overseas',
        'pred_impact': 'Predicted impact'}).sort_values('Price (₹ cr)', ascending=False)
    show['Overseas'] = show['Overseas'].map({1: 'Yes', 0: 'No'})
    show['Predicted impact'] = show['Predicted impact'].round(1)
    st.markdown('### The model\'s buys')
    st.dataframe(show, hide_index=True, width='stretch')
    st.markdown('### How it actually went in 2025')
    x, y = st.columns(2)
    with x:
        board(f'{bought["actual_impact"].fillna(0).sum():+.0f}', 'Model\'s buys: actual 2025 impact', small=True)
    with y:
        board(f'{real["actual_impact"].fillna(0).sum():+.0f}', f'{team}\'s real buys: actual 2025 impact', small=True)
    st.caption('Impact = runs added plus runs saved and extra wickets, compared with an average player. '
               'Players who did not play count as 0.')


# ---------- findings ----------
def found():
    st.title('What we found')
    st.markdown('### At the auction: no reliable edge')
    st.markdown('<p class="lede">With the same money and rules, the data-driven builder did no better than random '
                'squads. The four best real auction rooms clearly beat chance; six of ten did not.</p>',
                unsafe_allow_html=True)
    st.image(str(CHARTS / 'auction_ladder.png'), width='stretch')
    st.markdown('### Inside a match: the models read the game')
    st.markdown('<p class="lede">The chase model, which also knows how good the remaining bowling is, beat a run-rate rule on the unseen 2026 season (Brier 0.108 vs 0.144). Its percentages ran '
                'low in a season where chasing teams won 64% of matches.</p>', unsafe_allow_html=True)
    left, right = st.columns(2)
    left.image(str(CHARTS / 'calibration.png'), width='stretch')
    right.image(str(CHARTS / 'whole_match_2026.png'), width='stretch')
    st.caption('Data: Cricsheet ball-by-ball. Full write-up: README.md and the two notebooks.')


PAGES = {'home': st.Page(home, title='Home', icon='🏠', default=True),
         'live': st.Page(live, title='Match centre', icon='🏏', url_path='match-centre'),
         'replay': st.Page(replay, title='Replay', icon='⏪', url_path='replay'),
         'guide': st.Page(guide_page, title='Auction guide', icon='📋', url_path='auction-guide'),
         'builder': st.Page(builder_page, title='Squad builder', icon='🧮', url_path='squad-builder'),
         'found': st.Page(found, title='What we found', icon='📈', url_path='findings')}
st.navigation(list(PAGES.values()), position='top').run()
