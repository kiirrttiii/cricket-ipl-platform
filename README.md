# Cricket intelligence: where does machine learning help in the IPL, and where doesn't it?
**Live app:** https://kirti-ipl.streamlit.app/ (may take 30–60 seconds to wake up)
An IPL analytics project built on ball-by-ball data from every IPL match (2008–2026), five auctions (2022–2026) and nine other T20 competitions. It asks two questions and tests both honestly, with time-based splits, simple baselines and one sealed final test on the 2026 season.

1. **At the auction:** can public match statistics pick better players than IPL teams do?
   **No reliable edge.** Teams keep (retain) the obvious stars; among the players who actually reach the auction, past stats barely predict who will do well, and the final test on 2026 confirmed it.
2. **Inside a match:** can a model read the game, ball by ball?
   **Yes.** Win-probability models beat commentator-style rules of thumb on seasons they had never seen. They also let us measure which players really swung each match, and test how the player-of-the-match award is decided.

---

## Headline results

### The auction: data-driven picking was no better than chance

![Auction ladder](notebooks/charts/auction_ladder.png)

In a replay of the 2025 mega auction, a squad builder (an optimiser that picks the best predicted squad within each team's budget, squad-size, overseas and role rules) did **no better than random valid squads** (average actual impact per team: builder −79, random −78). The four best real auction rooms (RCB, MI, PBKS, GT) clearly beat chance, but **six of the ten real teams did no better than random squads either.**

Why: across the whole player pool the predictions correlate with reality (0.23), but among the players who were actually sold at the auction the correlation is **0.03**. The useful information is already used up by retention.

### Inside a match: win probability works, but the odds drift with each season

![Whole-match win probability](notebooks/charts/whole_match_2026.png)

| Chasing-team win probability (Brier score, lower = better) | Validation 2023–25 | Final test 2026 |
|---|---|---|
| Always say the average | 0.253 | 0.252 |
| Rule of thumb: required run rate | 0.158 | 0.144 |
| Logistic regression on the scoreboard (runs needed, balls left, wickets left, required rate) | 0.143 | 0.126 |
| **+ how good the bowling still to come is** | **0.140** | **0.108** |

![Calibration](notebooks/charts/calibration.png)

**First innings (final test on 2026):**
- **Projected final score held up:** the model was off by **18.5 runs** on average, vs **29.3** for the "run rate × 20 overs" rule and 33.4 for always guessing the average.
- **First-innings win % did not:** Brier **0.252**, slightly *worse* than always guessing the average (0.246). In 2026 first-innings totals were the highest ever (196 on average, vs 180 in 2021–25), yet the team batting first won only **36%** of matches (48% before). The model had learned "a big first-innings total usually wins", and in 2026 it didn't.

The chase model ranks situations well on an unseen season, but its exact percentages ran low in 2026, when chasing teams won 64% of matches compared with about 50% in the previous four seasons. Seasons swing by 10–15 points, and no model trained on the past can see that coming.

### Does it help to know who is on the field?

The basic win models only read the scoreboard. Each player was given a rating built only from matches **before** each game (career runs per innings; career economy), and three clues were added after every ball: the best batter still available, the total batting still available, and how good the remaining bowling overs are (each bowler can bowl at most four).

| | Chase win % (Brier) | First-innings projected score (runs off) | First-innings win % (Brier) |
|---|---|---|---|
| Validation 2023–25: scoreboard only | 0.1427 | 18.5 | **0.219** |
| Validation 2023–25: with player clues (best version) | **0.1403** (bowling left) | **17.9** (all three) | 0.220–0.228 (worse) |
| 2026: scoreboard only | 0.1255 | 18.5 (bias −3.4) | — |
| 2026: with player clues | **0.1084** | 18.5 (bias **−0.6**) | — |

- **Bowling still to come helps the chase model**, most of all late in a chase (Brier in the last five overs of 2026: 0.073 → 0.060). The 2026 gain is much larger than on validation, probably partly because career economy also tracks how batting-friendly the era is, so it shouldn't be oversold.
- **Batting still to come didn't help the chase model:** it overlaps almost completely with "wickets left" (correlation 0.95), and adding it made predictions worse and the weights flip to nonsensical signs (multicollinearity). It did help the **projected score** a little, and removed most of its 2026 under-estimate.
- **First-innings win % got worse** with any player clue, so it stays scoreboard-only.
- **Win probability added still uses the scoreboard-only model on purpose.** The player-aware model already "expects" a good bowler to bowl well, so he would get almost no credit for doing exactly that. A better predictor isn't always a better measuring stick.

### Who really swung the match, and does the award agree?

- **Win probability added (WPA):** each ball's change in win chance is credited to the batter (+) and the bowler (−). After adjusting for 2026's batting-friendly "inflation", the season's most influential players included Vaibhav Suryavanshi, Bhuvneshwar Kumar, Abhishek Sharma and Sunil Narine.
- **Player of the match** follows a simple formula: runs plus about 13–20 runs per wicket, for a player on the winning team. That formula predicts the award about **62–67%** of the time, and a model can't beat it. Judges value a **top-order wicket at about 16 runs** and any other wicket at about 11.
- The award went to the player who swung the match most in only **49%** of 2026 matches (top 3: 80%). WPA has its own bias: it over-rewards whoever hits the winning runs.

---

## What's inside

| Part | What it does | ML used |
|---|---|---|
| Data foundation | Parses 1,243 IPL matches, cleans five auction files with different formats, links auction names to player IDs (about 90% linked) | Fuzzy matching, data validation |
| Player roles | Groups players into 7 playing roles from where and how often they bat and bowl | K-Means clustering |
| Player impact | Runs added vs an average batter; runs saved and extra wickets vs an average bowler, per phase and season | Feature engineering |
| Auction squad builder | Predicts next-season impact and builds the best squad within IPL rules; replayed on the 2025 auction against real teams and random squads | Linear regression, mixed-integer optimisation |
| Other leagues | Adds recent form from 9 T20 competitions (5,857 matches, 1.3M balls) | Feature engineering, leakage control |
| Pre-auction guide | For a team: role gaps and a target list from the full auction list, with the model's score shown only as a low-confidence hint | — |
| Chase win probability | Win chance after every ball of a chase, including how good the bowling still to come is | Logistic regression, Brier score, calibration, leakage-safe player ratings |
| First-innings models | Projected final score (works on 2026; the replay version also knows who is still to bat and bowl) and win chance while the first team bats (failed the 2026 test) | Linear and logistic regression |
| Win probability added | Who moved the win chance most, per match and season | Built on the win models |
| Player of the match | Predicts the award from the scorecard and compares it with WPA | Logistic regression |

### Things that were tried and dropped (kept in the notebooks on purpose)

- **Fair-price model:** predicting auction prices. The market valued stars better than the model did.
- **Shrinkage toward the average:** made the auction replay worse, because it cut stars and lifted unknowns.
- **Gradient boosting** for win probability: fit the training seasons better but did slightly worse on new ones (validation Brier 0.1446 vs 0.1427). About the same as logistic regression on 2026 (0.1238 vs 0.1255, reported for information only), so the simpler model was kept.

---

## How the results were kept honest

- **Time-based splits only:** models learn from earlier seasons and are checked on later ones. No random splits.
- **Baselines everywhere:** every model is compared with a simple rule (the average, a run-rate rule, random squads, "top scorer of the winning team").
- **A sealed final test:** decisions were made on validation seasons; 2026 was run once at the end. Where a result was shown after the fact (e.g. gradient boosting on 2026), it's labelled "for information only".
- **Drift handled openly:** first-innings scores rose from about 171 (2022) to about 192 (2025), so the win models learn from the five most recent seasons.

## Limitations

- Rain-affected, tied and no-result matches are removed from the win-probability data.
- The 2025 auction replay only uses players who were sold; the pre-auction guide uses the full list (sold and unsold).
- Other-league form is measured against each league's own average; league strength isn't adjusted.
- No retention lists or purses were available for 2026, so the 2026 auction test is a simpler picking test.
- The batting rating (career runs per innings) is crude: it misses strike rate, finishing ability and how set a batter is in the current innings. Who is on strike isn't modelled. The match centre's projected score and first-innings win % use the scoreboard only, because the line-ups would have to be typed in; the replay's projected score uses the player clues.
- Player ratings use IPL matches only; bowling economy partly reflects the scoring era.
- WPA gives no credit for fielding and over-rewards finishers.

## Future work

- Update win probabilities during a season as results come in.
- A better batting clue: current-innings form (runs and balls faced so far) and strike-rate-based ratings.
- A live auction-day tracker (money, slots, overseas spots, maximum safe bid).

---

## Run it yourself

```bash
python -m venv .venv
.venv\Scripts\activate           # Windows (macOS/Linux: source .venv/bin/activate)
python -m pip install -r requirements.txt
```

Then run the notebooks in order:

1. `notebooks/01_data_foundation.ipynb`: downloads and cleans the data, auction analysis, chase win probability, charts. The other-league download takes a few minutes. After the first run, use the "Run this instead" cell to load the saved data.
2. `notebooks/02_match_models.ipynb`: first-innings models, whole-match curve, win probability added, player of the match, and the player-aware models (M4), which save `chase_situations_players.csv` and `first_innings_players.csv` for the app.

**The app** (after running both notebooks once, so `data/clean/` exists):

```bash
python -m streamlit run app.py
```

Pages: a live win-chance calculator (first innings or chase); a ball-by-ball replay of any 2026 match with who swung it and whether the player-of-the-match award agreed; a pre-auction guide and a squad builder for the 2025 mega auction (clearly labelled as for fun, given the auction findings); and the project findings.

Downloaded and generated data goes to `data/` (not in the repository); charts are saved to `notebooks/charts/`.

```
cricket-ipl-platform/
├── README.md
├── app.py                 # Streamlit app
├── .streamlit/config.toml # app colours
├── requirements.txt
├── .gitignore
├── data/                  # created by notebook 01, not in the repository
│   ├── raw/
│   └── clean/
└── notebooks/
    ├── 01_data_foundation.ipynb
    ├── 02_match_models.ipynb
    └── charts/            # PNGs used in this README
```

## Data

- Ball-by-ball match data and the player register: [Cricsheet](https://cricsheet.org). See their site for licence terms.
- IPL auction results 2022–2026: public auction datasets, cleaned and combined in notebook 01.

## About

Individual machine-learning project for the MSc in Business Analytics and AI at Vlerick Business School. Built with AI assistance.
