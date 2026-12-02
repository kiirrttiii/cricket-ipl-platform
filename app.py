"""IPL analytics app. Run from the project folder with:  python -m streamlit run app.py"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.optimize import Bounds, LinearConstraint, milp
from sklearn.linear_model import LinearRegression, LogisticRegression

BASE = Path(__file__).parent
CLEAN = BASE / 'data' / 'clean'
RAW = BASE / 'data' / 'raw'
CHARTS = BASE / 'notebooks' / 'charts'

F1 = ['runs_so_far', 'balls_left', 'wickets_left', 'crr']        # first-innings clues
FC = ['runs_needed', 'balls_left', 'wickets_left', 'req_rate']   # chase clues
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

# Palette: an outfield in daylight
PITCH, TURF, BALL, INK, CHALK, LINE = '#1E4D3A', '#5E8C6A', '#B3261E', '#1C1F1D', '#F6F7F4', '#D5DDD5'

st.set_page_config(page_title='Outfield: IPL analytics', page_icon='🏏', layout='wide')
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Barlow:wght@400;500;600&family=Barlow+Condensed:wght@500;600;700&display=swap');
html, body, [class*="css"], .stMarkdown, .stText, p, li, label, input, textarea, button {{ font-family: 'Barlow', sans-serif; }}
h1, h2, h3 {{ font-family: 'Barlow Condensed', sans-serif !important; color: {PITCH} !important; letter-spacing: 0.01em; }}
h1 {{ font-size: 3rem !important; font-weight: 700 !important; line-height: 1.05 !important; }}
h2 {{ font-size: 1.9rem !important; font-weight: 600 !important; }}
h3 {{ font-size: 1.35rem !important; font-weight: 600 !important; }}
.block-container {{ max-width: 1150px; padding-top: 2.2rem; }}
section[data-testid="stSidebar"] {{ background: {PITCH}; }}
section[data-testid="stSidebar"] * {{ color: {CHALK} !important; }}
.board {{ background: {PITCH}; color: {CHALK}; border-radius: 6px; padding: 18px 22px 14px; margin-bottom: 18px; min-height: 100%; }}
.board .num {{ font-family: 'Barlow Condensed', sans-serif; font-weight: 700; font-size: 4.6rem; line-height: 1; }}
.board .lab {{ font-size: 0.95rem; opacity: 0.85; margin-top: 6px; }}
.board.small .num {{ font-size: 2.6rem; }}
.note {{ border-left: 3px solid {BALL}; padding: 8px 14px; background: #FBEDEC; color: {INK}; margin: 8px 0 16px; }}
.lede {{ font-size: 1.15rem; max-width: 70ch; color: {INK}; }}
div[data-testid="stMetricValue"] {{ font-family: 'Barlow Condensed', sans-serif; color: {PITCH}; }}
</style>""", unsafe_allow_html=True)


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
    chase = pd.read_csv(CLEAN / 'chase_situations.csv', dtype={'match_id': str})
    chase['req_rate'] = chase['runs_needed'] / (chase['balls_left'] / 6)
    card = pd.read_csv(CLEAN / 'scorecards.csv', dtype={'match_id': str, 'pid': str})
    return m, b, first, chase, card


@st.cache_resource
def train(_first, _chase, y0, y1):
    """Locked recipe: learn from five seasons (y0..y1)."""
    f = _first[_first['year'].between(y0, y1)]
    c = _chase[_chase['year'].between(y0, y1)]
    return (LinearRegression().fit(f[F1], f['still_to_come']),
            LogisticRegression(max_iter=1000).fit(f[F1], f['bat_first_won']),
            LogisticRegression(max_iter=1000).fit(c[FC], c['chase_won']))


@st.cache_resource
def train_potm(_card):
    past = _card[_card['year'] <= 2025]
    return LogisticRegression(max_iter=2000).fit(past[PF], past['is_potm'])


def match_balls(b, m, mid, win1, winc):
    """Every ball of one match with the batting team's win chance before/after it (notebook 02, M2)."""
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
        raw = pd.read_csv(RAW / 'auctions' / 'auction_2025.csv').drop_duplicates()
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
               integrality=np.ones(n), bounds=Bounds(0, 1))
    return kept, (avail[res.x.round() == 1] if res.success else None), avail


m, b, first, chase, card = load_match()
page = st.sidebar.radio('Go to', ['Home', 'Live win chance', 'Replay a 2026 match',
                                  'Pre-auction guide', 'Squad builder', 'What we found'])
st.sidebar.caption('Ball-by-ball data: Cricsheet. Models: logistic and linear regression, K-Means, optimisation.')

# ---------- home ----------
if page == 'Home':
    st.title('Where does machine learning help in the IPL, and where does it not?')
    st.markdown('<p class="lede">Every IPL ball since 2008, five auctions and nine other T20 leagues. '
                'Inside a match, the models read the game better than a commentator\'s rule of thumb. '
                'At the auction, they found no reliable edge over the teams.</p>', unsafe_allow_html=True)
    a, b_, c = st.columns(3)
    with a:
        board('0.126', 'Chase model Brier score on the unseen 2026 season (run-rate rule: 0.144; lower is better)', small=True)
    with b_:
        board('18.5', 'Runs off, on average, when projecting a first-innings total in 2026 (rule of thumb: 29.3)', small=True)
    with c:
        board('6 / 10', 'Real IPL teams whose 2025 auction buys did no better than random squads', small=True)
    st.markdown('### What you can do here')
    st.markdown('- **Live win chance**: enter a score and see who is winning right now.\n'
                '- **Replay a 2026 match**: the win chance after every ball, who swung it, and whether the '
                'player-of-the-match award agreed.\n'
                '- **Pre-auction guide** and **Squad builder**: try the auction tools on the 2025 mega auction, '
                'with an honest warning about how far to trust them.\n'
                '- **What we found**: the charts behind the conclusions.')

# ---------- live win chance ----------
elif page == 'Live win chance':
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
        with a:
            board(f'{proj:.0f}', 'Projected final score (off by about 18 runs on average)')
        with b_:
            board(f'{p * 100:.0f}%', 'Batting team\'s win chance')
        note('Treat the first-innings win chance as a rough guide: it failed its 2026 test, '
             'when record totals stopped being enough. The projected score held up.')
    else:
        target = st.number_input('Target', 1, 350, 181)
        need = target - runs
        if need <= 0:
            st.success('Target reached: the chasing team has won.')
        else:
            x = pd.DataFrame({'runs_needed': [need], 'balls_left': [balls_left], 'wickets_left': [wickets_left],
                              'req_rate': [need / (balls_left / 6)]})
            p = winc.predict_proba(x[FC])[0, 1]
            board(f'{p * 100:.0f}%', f'Chasing team\'s win chance: {need} needed off {balls_left} balls, '
                                     f'{wickets_left} wickets in hand')
            st.caption('Beat a run-rate rule of thumb on the unseen 2026 season. The exact odds shift with each season.')
    st.caption('Trained on the five latest seasons (2022–2026).')

# ---------- replay a 2026 match ----------
elif page == 'Replay a 2026 match':
    st.title('Replay a 2026 match, ball by ball')
    st.caption('Models trained on 2021–2025 only, so none of these matches were seen in training.')
    _, win1, winc = train(first, chase, 2021, 2025)
    ids = set(first['match_id']) & set(chase['match_id'])
    games = m[m['match_id'].isin(ids) & (m['year'] == 2026)].sort_values('date')
    labels = {r.match_id: f'{r.date}: {r.team1} vs {r.team2}' for r in games.itertuples()}
    default = next((i for i, r in enumerate(games.itertuples()) if r.date == '2026-05-10'
                    and {'Royal Challengers Bengaluru', 'Mumbai Indians'} == {r.team1, r.team2}), 0)
    mid = st.selectbox('Match', list(labels), index=default, format_func=labels.get)
    d = match_balls(b, m, mid, win1, winc)
    chaser = d.loc[d['innings'] == 2, 'batting_team'].iloc[0]
    bat_first = d.loc[d['innings'] == 1, 'batting_team'].iloc[0]

    wk = d[d['is_wicket'] == 1]
    fig = go.Figure()
    fig.add_hline(y=50, line_dash='dot', line_color='#9AA59C')
    fig.add_vline(x=120, line_color=INK, line_width=1)
    fig.add_trace(go.Scatter(x=d['x'], y=d['chaser_pct'], mode='lines', line=dict(color=PITCH, width=2.5),
                             text=d['label'], hovertemplate='%{text}<br>' + chaser + ': %{y:.0f}%<extra></extra>',
                             name=f'{chaser} win chance'))
    fig.add_trace(go.Scatter(x=wk['x'], y=wk['chaser_pct'], mode='markers', marker=dict(color=BALL, size=9),
                             text=wk['label'], hovertemplate='%{text}<extra></extra>', name='Wicket'))
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=30, b=10), plot_bgcolor='white', paper_bgcolor='white',
                      font=dict(family='Barlow, sans-serif', color=INK), legend=dict(orientation='h', y=1.12),
                      yaxis=dict(range=[0, 100], title=f'{chaser} win chance (%)', gridcolor=LINE),
                      xaxis=dict(range=[0, 241], tickvals=list(range(0, 241, 24)),
                                 ticktext=['0', '4', '8', '12', '16', '20 | 0', '4', '8', '12', '16', '20'],
                                 title=f'Overs: {bat_first} bat, then {chaser} chase', gridcolor=LINE))
    st.plotly_chart(fig, width='stretch')

    names = {**dict(zip(d['bowler_id'], d['bowler'])), **dict(zip(d['batter_id'], d['batter']))}
    swing = pd.concat([d.groupby('batter_id')['wpa'].sum(), -d.groupby('bowler_id')['wpa'].sum()]).groupby(level=0).sum()
    table = pd.DataFrame({'Player': swing.index.map(names), 'Win chance added (% points)': swing.round(1).values})
    st.markdown('### Who swung this match?')
    st.caption('Each ball\'s change in win chance goes to the batter (+) and the bowler (−). '
               'This raw version over-rewards whoever hits the winning runs and gives no credit for fielding.')
    left, right = st.columns(2)
    left.markdown('**Helped their team most**')
    left.dataframe(table.nlargest(5, 'Win chance added (% points)'), hide_index=True, width='stretch')
    right.markdown('**Hurt their team most**')
    right.dataframe(table.nsmallest(5, 'Win chance added (% points)'), hide_index=True, width='stretch')

    st.markdown('### Player of the match: was it deserved?')
    sc = card[card['match_id'] == mid].copy()
    if sc.empty or sc['is_potm'].sum() == 0:
        st.write('There is no player-of-the-match record for this match.')
    else:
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
elif page == 'Pre-auction guide':
    st.title('Pre-auction guide: 2025 mega auction')
    note('<b>For fun, not for real bidding.</b> Our tests showed that public stats give no reliable edge at the '
         'auction: among players who reach it, predictions barely beat chance, and the final 2026 test failed. '
         'Use the role gaps; take the "hint" column with a large pinch of salt.')
    pool, guide, newcomer_value, full = load_auction()
    if not full:
        st.caption('Showing players who were sold in 2025. Save the full list (with unsold players) from notebook 01 '
                   'to see everyone who was in the auction.')
    team = st.selectbox('Team', sorted(PURSE_2025), index=sorted(PURSE_2025).index('RCB'))
    kept = pool[(pool['status'] == 'retained') & (pool['team'] == team)]
    a, b_, c = st.columns(3)
    with a:
        board(f'₹{PURSE_2025[team]} cr', 'Money left after retentions', small=True)
    with b_:
        board(MAX_SQUAD - len(kept), 'Squad slots left', small=True)
    with c:
        board(int(MAX_OVERSEAS - kept['overseas'].fillna(0).sum()), 'Overseas slots left', small=True)
    st.write('Kept players: ' + ', '.join(kept['player']))

    gaps = pd.DataFrame([{'Role': r, 'Have': int((kept['play_role'] == r).sum()), 'Min': lo, 'Max': hi}
                         for r, (lo, hi) in ROLE_LIMITS.items()])
    gaps['Must buy'] = (gaps['Min'] - gaps['Have']).clip(lower=0)
    st.markdown('### Role gaps')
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
elif page == 'Squad builder':
    st.title('Squad builder: what would the model have bought?')
    note('<b>For fun, not for real bidding.</b> In the 2025 replay this builder did no better than random valid '
         'squads (average −79 vs −78), and the final 2026 test failed. It shows how the optimiser works, not a '
         'winning strategy. It also assumes every player costs what they really sold for in 2025.')
    pool, _, newcomer_value, _ = load_auction()
    team = st.selectbox('Team', sorted(PURSE_2025), index=sorted(PURSE_2025).index('RCB'))
    if st.button('Build squad', type='primary'):
        kept, bought, avail = build_squad(pool, team, newcomer_value)
        if bought is None:
            st.error('No squad fits all the rules with this budget. Try another team.')
        else:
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
            builder_actual = bought['actual_impact'].fillna(0).sum()
            real_actual = real['actual_impact'].fillna(0).sum()
            x, y = st.columns(2)
            with x:
                board(f'{builder_actual:+.0f}', 'Model\'s buys: actual 2025 impact', small=True)
            with y:
                board(f'{real_actual:+.0f}', f'{team}\'s real buys: actual 2025 impact', small=True)
            st.caption('Impact = runs added plus runs saved and extra wickets, compared with an average player. '
                       'Players who did not play count as 0.')

# ---------- findings ----------
else:
    st.title('What we found')
    st.markdown('### At the auction: no reliable edge')
    st.markdown('<p class="lede">With the same money and rules, the data-driven builder did no better than random '
                'squads. The four best real auction rooms clearly beat chance; six of ten did not.</p>',
                unsafe_allow_html=True)
    st.image(str(CHARTS / 'auction_ladder.png'), width='stretch')
    st.markdown('### Inside a match: the models read the game')
    st.markdown('<p class="lede">The chase model beat a run-rate rule on the unseen 2026 season. Its percentages ran '
                'low in a season where chasing teams won 64% of matches.</p>', unsafe_allow_html=True)
    left, right = st.columns(2)
    left.image(str(CHARTS / 'calibration.png'), width='stretch')
    right.image(str(CHARTS / 'whole_match_2026.png'), width='stretch')
    st.caption('Full write-up: README.md and the two notebooks.')
