# ChessLens Mongolia

ChessLens helps a player find useful moments in a chess game. Upload a PGN, see what Stockfish recommends, inspect the position before a costly move, and follow a short engine line. Add your age and FIDE rating to the review and the Mongolian peer data suggests a puzzle level; one click opens that training level. Puzzle training now has Easy, Medium, Hard, and Expert levels, progressively stronger hints, rated multi-move tactics, legal destination markers, and a clean-solve streak. The Mongolia section also has cohort comparisons and a Higher-or-Lower mini-game using anonymous player profiles.

## Start the Streamlit app

Use Python 3.11 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
brew install stockfish
streamlit run app.py
```

On Linux, install Stockfish with your system package manager, such as `sudo apt install stockfish`. If Stockfish is installed somewhere else, set `STOCKFISH_EXECUTABLE` to its full path.

## Get a PGN from Chess.com

Open a completed game and click **Share** in the analysis panel. Choose the **PGN** tab and download the file. Upload the `.pgn` file on the Review a game page. A screenshot or game URL does not contain the move data required for analysis. You can also paste PGN text or load the built-in demo.

## Puzzle set

Easy and Medium include short composed checkmates. Hard and Expert also include a curated set of multi-move tactical puzzles with ratings, themes, and links to the source games. The included records are from the [Lichess public puzzle database](https://database.lichess.org/#puzzles); the sample file and its original puzzle IDs are in `data/lichess_puzzle_pack.csv`. Hard is rated 1,600–2,199 and Expert 2,200 or higher. These puzzle ratings are puzzle difficulty ratings, not FIDE player ratings.

## Compare games

Upload multiple PGNs (an archive can contain more than one game). For a fair comparison, use games from the same player, select the player's color, and keep engine depth the same. Average evaluation loss and errors per 40 turns are progress signals; they do not prove that ChessLens caused improvement.

## Jupyter notebooks

The notebooks show data collection and cleaning for the FIDE Mongolia snapshots and the Chess.com sample. The FIDE notebook also builds a locally trained two-year rating-change model, tests it on player IDs kept out of training, compares it with an age-and-rating-matched baseline, and clusters multi-year player trajectories.

```bash
python -m pip install -r requirements-notebooks.txt
jupyter lab
```

Run `01_fide_mongolia_v2.ipynb` for the Mongolia player analysis and `02_chesscom_sample_v2.ipynb` for the online sample. The Streamlit app reads the cleaned CSV files in `data/`.

## Deploy on Streamlit Community Cloud

Push this folder to a GitHub repository, select `app.py` as the main file, and deploy. Streamlit installs Python dependencies from `requirements.txt` and the system Stockfish package from `packages.txt`.

## Data-science questions

**Can Mongolian FIDE rating histories estimate a player's rating change over two years more accurately than a simple estimate from similar local players? What kinds of rating trajectories appear in the data?**

The rating lab compares a Random Forest model with the median two-year rating change among players in the same five-year age band and 200-point rating band. A grouped holdout keeps whole player IDs unseen during evaluation. It reports MAE and RMSE on the same test players, then lets a visitor compare both estimates using age, rating, sex, and games listed. The player-types page clusters annualized rating change and its volatility for people with at least three January snapshots. Existing age-cohort views remain available as local context. FIDE data adds a Mongolia-trained forecast and player-history comparison to the learning experience; it does not change Stockfish's move calculations or prove that the website improves chess performance.

## Limits

FIDE lists do not represent every chess player in Mongolia and exclude unknown ages from age comparisons. Each snapshot contains a changing player group. The rating model is a historical estimate, not a promise; the games field is zero for many records and may provide limited signal. Clusters describe rating-list patterns, not causes of improvement, and inactive players may be underrepresented. The provided datasets contain player ratings and summaries, not game moves. Engine evaluations depend on Stockfish version and analysis depth. Puzzle positions are for practice and are not extracted from the Mongolia datasets. A credible claim that the app improves play would need multiple learners, before-and-after PGNs, and ideally a control group.
# chess2
