from pathlib import Path
import hashlib
import io
import os
import random
import re
import shutil

import numpy as np
import pandas as pd
import streamlit as st

try:
    from sklearn.cluster import KMeans
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.metrics import mean_absolute_error, mean_squared_error
    from sklearn.model_selection import GroupShuffleSplit
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
except ImportError:
    KMeans = None

try:
    import chess
    import chess.engine
    import chess.pgn
except ImportError:
    chess = None


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
st.set_page_config(page_title="ChessLens Mongolia", page_icon="♟", layout="wide")

st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Manrope:wght@400;500;600;700;800&display=swap');
:root{--paper:#f2f1e9;--surface:#fffefa;--ink:#17271f;--muted:#5b6961;--line:#d9dfd5;--green:#1d5b46;--forest:#14291f;--lime:#d8ef9d;--red:#a83e37;--amber:#a66a16}
.stApp{background:var(--paper);color:var(--ink);font-family:Manrope,sans-serif}.block-container{max-width:1440px;padding:1.5rem 3rem 3rem}.stApp [data-testid="stMainBlockContainer"]{padding-top:1.6rem}
[data-testid="stSidebar"]{background:linear-gradient(165deg,#12271e 0%,#1b382b 100%);border-right:0}[data-testid="stSidebar"] *{color:#eef2e9}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p{color:#bbc9bf!important;font-size:.82rem;line-height:1.5}
[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"]{gap:.35rem}
[data-testid="stSidebar"] [data-testid="stRadio"] label{background:transparent;border:1px solid transparent;border-radius:11px;padding:.65rem .8rem;margin:.12rem 0;transition:all .15s ease}
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked){background:#d8ef9d;border-color:#d8ef9d;color:#17271f!important;box-shadow:0 4px 14px #08170f55}
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) *{color:#17271f!important}
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover{background:#ffffff13;border-color:#ffffff22}
[data-testid="stSidebar"] [data-testid="stRadio"] label>div:first-child{display:none!important}
[data-testid="stSidebar"] [data-testid="stRadio"] [data-testid="stWidgetLabel"]{display:none}
.brand{display:flex;align-items:center;gap:.75rem;margin:.4rem 0 1rem;color:#f8f5e9}.brand-icon{display:grid;place-items:center;width:44px;height:44px;border-radius:14px;background:#d8ef9d;color:#14291f;font-size:1.55rem;box-shadow:0 6px 18px #07150f55}.brand-name{font-size:1.13rem;font-weight:800;letter-spacing:.08em}.brand-sub{font:500 .6rem 'DM Mono',monospace;color:#b9c7bd;letter-spacing:.14em}.sidebar-kicker{font:500 .65rem 'DM Mono',monospace;letter-spacing:.12em;color:#a9bbae;text-transform:uppercase;margin:.65rem 0 .4rem}
h1,h2,h3{color:var(--ink);letter-spacing:-.04em}.hero{position:relative;overflow:hidden;padding:2rem 2.2rem 2.1rem;border:1px solid #d6dfd3;border-radius:22px;margin-bottom:1.4rem;background:radial-gradient(circle at 92% 12%,#dbe9d6 0,transparent 33%),linear-gradient(115deg,#fffefa 0%,#f4f5ed 72%,#eaf0e5 100%);box-shadow:0 10px 28px #1e33200b}.hero:after{content:'♞';position:absolute;right:3%;top:-48%;font-size:19rem;line-height:1;color:#1d5b4609;pointer-events:none}.hero h1{position:relative;z-index:1;font-size:clamp(2.5rem,5vw,4.1rem);line-height:1.02;margin:.6rem 0;font-weight:800;max-width:900px}.hero p{position:relative;z-index:1;color:var(--muted);max-width:760px;font-size:1.04rem;line-height:1.65;margin:.65rem 0 0}.eyebrow{position:relative;z-index:1;display:inline-flex;align-items:center;color:var(--green);font:500 .72rem 'DM Mono',monospace;letter-spacing:.11em;text-transform:uppercase;background:#e7efe3;border:1px solid #d7e2d2;border-radius:999px;padding:.38rem .7rem}
[data-testid="stMetric"]{background:var(--surface);border:1px solid var(--line);border-radius:16px;padding:1rem 1.2rem;box-shadow:0 5px 18px #1e332008}[data-testid="stMetricLabel"]{color:var(--muted)!important;font-weight:600}[data-testid="stMetricValue"]{color:var(--ink)!important;font-weight:800;letter-spacing:-.03em}
.note{background:linear-gradient(120deg,#e8f0e5,#f6f6ef);border:1px solid #d2dfd0;border-left:4px solid var(--green);border-radius:12px;padding:1rem 1.15rem;color:var(--ink);line-height:1.6;box-shadow:0 4px 16px #1e332008}.muted{color:var(--muted)}
[data-testid="stFileUploaderDropzone"]{background:var(--surface)!important;border:1px dashed #809084!important;border-radius:14px!important}[data-testid="stFileUploaderDropzone"] *{color:var(--ink)!important}
[data-testid="stTextArea"] textarea,[data-testid="stTextInput"] input{background:var(--surface)!important;color:var(--ink)!important;border:1px solid #aab8ae!important;border-radius:10px!important}
[data-testid="stExpander"] details>summary{background:var(--surface)!important;color:var(--ink)!important;border:1px solid var(--line)!important;border-radius:11px!important}
[data-testid="stDataFrame"]{border:1px solid var(--line);border-radius:12px;overflow:hidden;box-shadow:0 4px 16px #1e332008}
button[kind="primary"]{background:var(--green)!important;color:white!important;border:0!important;border-radius:10px!important;font-weight:700!important;box-shadow:0 5px 14px #1d5b4622!important;transition:transform .14s ease,box-shadow .14s ease!important}button[kind="primary"]:hover{transform:translateY(-1px);box-shadow:0 8px 18px #1d5b4630!important}
button[kind="secondary"]{background:var(--surface)!important;color:var(--ink)!important;border:1px solid #b4c0b4!important;border-radius:10px!important}
[data-baseweb="select"]>div{background:var(--surface)!important;color:var(--ink)!important;border-color:#aab8ae!important;border-radius:9px!important}
[data-baseweb="tab-list"]{gap:.45rem;border-bottom:1px solid var(--line);padding-bottom:.35rem}[data-baseweb="tab"]{height:44px;border-radius:10px 10px 0 0;background:transparent;color:var(--muted);font-weight:700;padding:0 1rem}[data-baseweb="tab"][aria-selected="true"]{background:#e2ecdf;color:var(--green);border-bottom:3px solid var(--green)}
[data-testid="stAlert"]{border-radius:12px!important}[data-testid="stCode"]{border-radius:12px!important}[data-testid="stCaptionContainer"] p{color:var(--muted)!important}
.stApp [data-testid="stMain"] [data-testid="stRadio"] [role="radiogroup"]{gap:.45rem;flex-wrap:wrap}.stApp [data-testid="stMain"] [data-testid="stRadio"] label{background:#fffefa;border:1px solid var(--line);border-radius:999px;padding:.45rem .85rem;transition:all .15s ease}.stApp [data-testid="stMain"] [data-testid="stRadio"] label:has(input:checked){background:#e2ecdf;border-color:#9db69c;color:var(--green)}.stApp [data-testid="stMain"] [data-testid="stRadio"] label:hover{border-color:#7f9b83}
.stApp hr{border-color:var(--line)!important;margin:1.25rem 0}
.board{display:grid;grid-template-columns:repeat(8,1fr);width:min(100%,480px);aspect-ratio:1;border:5px solid #32473b;border-radius:8px;overflow:hidden;background:#fff;margin:.5rem 0 1rem}.sq{position:relative;display:flex;align-items:center;justify-content:center;aspect-ratio:1;font-size:clamp(1.6rem,4vw,3.1rem);line-height:1}.light{background:#f0e6d2}.dark{background:#759568}.whitepiece .glyph{color:#fff;-webkit-text-stroke:1.8px #17251e;paint-order:stroke fill;text-shadow:0 1px 2px #17251e}.blackpiece .glyph{color:#17251e;-webkit-text-stroke:.6px #fff;text-shadow:0 0 2px #fff}.coord{position:absolute;font:500 clamp(.45rem,1vw,.65rem) 'DM Mono',monospace;opacity:.68}.coord.file{right:4px;bottom:2px}.coord.rank{left:4px;top:2px}.sq.from-hint{box-shadow:inset 0 0 0 5px #e3ae42}.sq.to-hint{box-shadow:inset 0 0 0 5px #1d5b46}
.stApp [class*="st-key-puzzle_board"]{width:min(100%,800px)!important;max-width:800px!important;margin-inline:auto!important}.stApp [class*="st-key-puzzle_board"] [data-testid="stVerticalBlock"]{gap:0!important;row-gap:0!important}.stApp [class*="st-key-puzzle_board"] [data-testid="stElementContainer"]{margin:0!important;padding:0!important}.stApp [class*="st-key-puzzle_board"] [data-testid="stHorizontalBlock"]{gap:0!important;margin:0 0 -1rem!important;min-height:0!important}.stApp [class*="st-key-puzzle_board"] [data-testid="column"]{padding:0!important;min-width:0!important}.stApp [class*="st-key-puzzle_board"] [data-testid="stButton"]{margin:0!important;padding:0!important}.stApp [class*="st-key-puzzle_board"] [data-testid="stButton"] button{width:100%!important;height:auto!important;min-height:0!important;aspect-ratio:1/1!important;padding:0!important;margin:0!important;border-radius:0!important;border:1px solid #344638!important;display:flex!important;align-items:center!important;justify-content:center!important}.stApp [class*="st-key-puzzle_board"] [data-testid="stButton"] p{font-size:clamp(34px,4vw,64px)!important;line-height:1!important;margin:0!important;padding:0!important}
.stApp [data-testid="stHorizontalBlock"]:has([class*="st-key-puz_"]){gap:0!important;margin:0!important;min-height:0!important}.stApp [data-testid="stElementContainer"]:has([data-testid="stHorizontalBlock"] [class*="st-key-puz_"]){margin:0!important;padding:0!important}.stApp [data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] [data-testid="stHorizontalBlock"] [class*="st-key-puz_"]){gap:0!important;row-gap:0!important}
@media(max-width:700px){.block-container{padding:1rem 1rem 2rem}.hero h1{font-size:2.5rem}}
footer{visibility:hidden}
.stApp [class*="st-key-puzzle_board"] [class*="st-key-reset_"] [data-testid="stButton"] button,.stApp [class*="st-key-puzzle_board"] [class*="st-key-hint_"] [data-testid="stButton"] button{width:100%!important;aspect-ratio:auto!important;height:auto!important;min-height:2.75rem!important;max-width:11rem!important;padding:.5rem .85rem!important;font-size:.95rem!important;-webkit-text-stroke:0!important;border-radius:10px!important;line-height:1.2!important}.stApp [class*="st-key-puzzle_board"] [class*="st-key-reset_"] [data-testid="stButton"] p,.stApp [class*="st-key-puzzle_board"] [class*="st-key-hint_"] [data-testid="stButton"] p{font-size:.92rem!important;line-height:1.2!important;margin:0!important;padding:0!important}
.move-card{background:#f1f5ec;border:1px solid #d3dfd0;border-left:4px solid #1d5b46;border-radius:12px;padding:.8rem 1rem;margin:.5rem 0 1rem}.move-card small{display:block;color:#66756c;font:600 .67rem 'DM Mono',monospace;letter-spacing:.1em;text-transform:uppercase}.move-card strong{display:block;color:#17271f;font-size:1.8rem;line-height:1.2;margin:.15rem 0}.move-card p{color:#30483a;font-size:1rem;font-weight:650;margin:.25rem 0}.move-card span{color:#66756c;font-size:.8rem}.puzzle-panel{background:linear-gradient(145deg,#fffefa,#f4f7ef);border:1px solid #d4ded1;border-radius:18px;padding:1.1rem 1.2rem;box-shadow:0 8px 24px #17271f0c;margin:.55rem 0 1rem}.puzzle-kicker{font:600 .68rem 'DM Mono',monospace;letter-spacing:.13em;text-transform:uppercase;color:#47725c;margin-bottom:.45rem}.puzzle-title{font-size:1.24rem;font-weight:800;letter-spacing:-.035em;color:#17271f}.puzzle-description{color:#5b6961;line-height:1.55;margin-top:.35rem}.puzzle-chip{display:inline-flex;align-items:center;border:1px solid #d3ddcf;background:#edf3e8;border-radius:999px;padding:.27rem .62rem;color:#1d5b46;font:600 .72rem 'DM Mono',monospace;margin:.2rem .2rem .2rem 0}.puzzle-board-frame{padding:.45rem;background:#fffefa;border:1px solid #d7dfd3;border-radius:16px;box-shadow:0 16px 34px #1e332014}.stApp [class*="st-key-puzzle_board_frame"]{padding:.6rem!important;background:#fffefa;border:1px solid #d7dfd3;border-radius:16px;box-shadow:0 16px 34px #1e332014}.stApp [class*="st-key-puzzle_board"] [data-testid="stButton"] button{transition:filter .12s ease,box-shadow .12s ease!important;position:relative!important}.stApp [class*="st-key-puzzle_board"] [data-testid="stButton"] button:hover{filter:brightness(1.08);box-shadow:inset 0 0 0 3px #d8ef9d!important}
</style>""", unsafe_allow_html=True)


@st.cache_data
def load_csv(name):
    path = DATA / name
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


@st.cache_data(show_spinner=False)
def rating_lab_data(csv_path):
    """Build comparable January-to-January two-year records and grouped holdout metrics."""
    raw = pd.read_csv(csv_path)
    jan = raw[pd.to_numeric(raw["list_month"], errors="coerce").eq(1)].copy()
    rows = []
    years = sorted(pd.to_numeric(jan["list_year"], errors="coerce").dropna().unique())
    for start_year in years:
        end_year = start_year + 2
        start = jan[pd.to_numeric(jan["list_year"], errors="coerce").eq(start_year)].copy()
        end = jan[pd.to_numeric(jan["list_year"], errors="coerce").eq(end_year)].copy()
        if start.empty or end.empty:
            continue
        pair = start.merge(end, on="player_id", suffixes=("_start", "_end"))
        pair["age"] = pd.to_numeric(pair["age_start"], errors="coerce")
        pair["rating"] = pd.to_numeric(pair["rating_start"], errors="coerce")
        pair["games"] = pd.to_numeric(pair["games_start"], errors="coerce")
        pair["sex"] = pair["sex_start"].fillna("Unknown").astype(str)
        pair["rating_change"] = pd.to_numeric(pair["rating_end"], errors="coerce") - pair["rating"]
        pair["period"] = f"{int(start_year)}–{int(end_year)}"
        rows.append(pair[["player_id", "age", "rating", "games", "sex", "rating_change", "period"]])
    data = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    if not data.empty:
        data = data.dropna(subset=["age", "rating", "rating_change"])
        data["games"] = data["games"].fillna(0)
    if KMeans is None or data["player_id"].nunique() < 8:
        return data, None, None, None
    features = ["age", "rating", "sex", "games"]
    X, y = data[features], data["rating_change"]
    split = GroupShuffleSplit(n_splits=1, test_size=.25, random_state=42)
    train_idx, test_idx = next(split.split(X, y, groups=data["player_id"]))
    numeric = make_pipeline(SimpleImputer(strategy="median"))
    categorical = OneHotEncoder(handle_unknown="ignore")
    prep = ColumnTransformer([
        ("numeric", numeric, ["age", "rating", "games"]),
        ("sex", categorical, ["sex"]),
    ])
    model = make_pipeline(prep, RandomForestRegressor(
        n_estimators=250, min_samples_leaf=6, max_features=.9,
        random_state=42, n_jobs=1,
    ))
    model.fit(X.iloc[train_idx], y.iloc[train_idx])
    test = data.iloc[test_idx].copy()
    test["ml_change"] = model.predict(X.iloc[test_idx])
    train = data.iloc[train_idx].copy()
    train["age_band"] = (train["age"] // 5).astype(int)
    train["rating_band"] = (train["rating"] // 200).astype(int)
    age_rating_median = train.groupby(["age_band", "rating_band"])["rating_change"].median()
    age_median = train.groupby("age_band")["rating_change"].median()
    global_median = float(train["rating_change"].median())
    test["age_band"] = (test["age"] // 5).astype(int)
    test["rating_band"] = (test["rating"] // 200).astype(int)
    test["similar_change"] = [
        age_rating_median.get((a, r), age_median.get(a, global_median))
        for a, r in zip(test["age_band"], test["rating_band"])
    ]
    metrics = {}
    for label, column in [("ML model", "ml_change"), ("Similar players", "similar_change")]:
        metrics[label] = {
            "MAE": float(mean_absolute_error(test["rating_change"], test[column])),
            "RMSE": float(mean_squared_error(test["rating_change"], test[column]) ** .5),
        }
    model.fit(X, y)
    return data, test, metrics, model


@st.cache_data(show_spinner=False)
def trajectory_clusters(csv_path):
    """Cluster local players with at least three January rating snapshots."""
    raw = pd.read_csv(csv_path)
    jan = raw[pd.to_numeric(raw["list_month"], errors="coerce").eq(1)].copy()
    jan["list_year"] = pd.to_numeric(jan["list_year"], errors="coerce")
    jan["rating"] = pd.to_numeric(jan["rating"], errors="coerce")
    history = jan.pivot_table(index="player_id", columns="list_year", values="rating", aggfunc="first")
    history = history.reindex(columns=[2020, 2022, 2024, 2026])
    rows = []
    for player_id, row in history.iterrows():
        observed = row.dropna()
        if len(observed) < 3:
            continue
        years = observed.index.to_numpy(dtype=float)
        ratings = observed.to_numpy(dtype=float)
        annual_changes = np.diff(ratings) / np.diff(years)
        slope = float(np.polyfit(years, ratings, 1)[0])
        rows.append({"Player ID": player_id, "Snapshots": len(observed),
                     "Annual rating change": slope,
                     "Change volatility": float(np.std(annual_changes)),
                     "Declining": slope < -10})
    result = pd.DataFrame(rows)
    if KMeans is None or len(result) < 12:
        return result
    scaled = StandardScaler().fit_transform(result[["Annual rating change", "Change volatility"]])
    result["cluster_id"] = KMeans(n_clusters=3, n_init=20, random_state=42).fit_predict(scaled)
    order = result.groupby("cluster_id")["Annual rating change"].median().sort_values().index.tolist()
    labels = {order[0]: "Slow / flat", order[1]: "Steady risers", order[2]: "Fast risers"}
    result["Player type"] = result["cluster_id"].map(labels)
    return result


def engine_path():
    candidates = [os.getenv("STOCKFISH_EXECUTABLE"), shutil.which("stockfish"), "/usr/games/stockfish", "/opt/homebrew/bin/stockfish", "/usr/local/bin/stockfish"]
    return next((path for path in candidates if path and Path(path).exists()), None)


def strip_variations(text):
    out, depth, brace, line_comment, tag = [], 0, False, False, False
    for char in text:
        if line_comment:
            if char in "\r\n":
                line_comment = False
                if depth == 0: out.append(char)
            continue
        if brace:
            if char == "}": brace = False
            continue
        if tag:
            out.append(char)
            if char == "]": tag = False
            continue
        if char == "[" and depth == 0:
            tag = True; out.append(char); continue
        if char == "{" and depth == 0: brace = True; continue
        if char == ";" and depth == 0: line_comment = True; continue
        if char == "(": depth += 1; continue
        if char == ")":
            if depth: depth -= 1
            continue
        if depth == 0: out.append(char)
    return "".join(out)


def parse_games(text):
    def read_all(payload):
        stream, games = io.StringIO(payload), []
        while True:
            game = chess.pgn.read_game(stream)
            if game is None: break
            if list(game.mainline_moves()): games.append(game)
        return games
    try:
        games = read_all(text)
        if games and not any(game.errors for game in games): return games
    except Exception:
        games = []
    try: games = read_all(strip_variations(text))
    except Exception: games = []
    if games: return games
    raise ValueError("I couldn't find readable chess moves. Export a PGN file or paste the move list, then try again.")


def move_quality(loss, matched_best):
    if matched_best: return "Best move"
    if loss < .15: return "Very close"
    if loss < .5: return "Small miss"
    if loss < 1.0: return "Inaccuracy"
    if loss < 2.0: return "Mistake"
    return "Blunder"


def explain_quality(label, loss):
    if label == "Best move": return "This matched Stockfish's top choice at the selected depth."
    if label == "Very close": return "The engine found only a tiny difference from its top choice."
    if label == "Small miss": return "A reasonable move, with a small opportunity left behind."
    if label == "Inaccuracy": return f"The move gave up about {loss:.1f} pawns of evaluation. Compare it with the suggested move."
    if label == "Mistake": return "A valuable chance was missed. Replay the best line below and see what changed."
    return "This move caused a large swing. Look at the engine line before moving on."


def san_line(board, moves, limit=5):
    position, tokens = board.copy(), []
    for move in moves[:limit]:
        tokens.append(position.san(move)); position.push(move)
    return " ".join(tokens)


def plain_move_instruction(fen, san):
    """Translate chess notation into a source-square to destination-square instruction."""
    try:
        board = chess.Board(fen)
        move = board.parse_san(str(san))
        piece = board.piece_at(move.from_square)
        piece_name = chess.piece_name(piece.piece_type) if piece else "piece"
        start, target = chess.square_name(move.from_square), chess.square_name(move.to_square)
        if board.is_castling(move):
            side = "king-side" if chess.square_file(move.to_square) > chess.square_file(move.from_square) else "queen-side"
            return f"Castle {side}: move your king from {start} to {target}."
        verb = f"Move your {piece_name}"
        if board.is_capture(move):
            captured = board.piece_at(move.to_square)
            captured_name = chess.piece_name(captured.piece_type) if captured else "piece"
            verb = f"Capture the {captured_name} with your {piece_name}"
        if move.promotion:
            return f"Move your pawn from {start} to {target} and promote it to a {chess.piece_name(move.promotion)}."
        return f"{verb} from {start} to {target}."
    except (ValueError, TypeError, chess.InvalidMoveError):
        return f"Play {san}."


def explain_engine_line(fen, san_text):
    """Translate a SAN engine line into individual, readable move instructions."""
    board = chess.Board(fen)
    rows = []
    for san in str(san_text).split():
        try:
            move = board.parse_san(san)
        except ValueError:
            break
        side = "White" if board.turn == chess.WHITE else "Black"
        rows.append({"Line step": len(rows) + 1, "Side": side, "Chess notation": san,
                     "Move in plain English": plain_move_instruction(board.fen(), san),
                     "From → to": f"{chess.square_name(move.from_square)} → {chess.square_name(move.to_square)}"})
        board.push(move)
    return pd.DataFrame(rows)


def analyze_game(game, engine, depth, max_plies):
    board, rows = game.board(), []
    for ply, move in enumerate(list(game.mainline_moves())[:max_plies], start=1):
        side, before = board.turn, board.copy()
        before_info = engine.analyse(before, chess.engine.Limit(depth=depth))
        best_line = before_info.get("pv", [])
        if not best_line: break
        best_move = best_line[0]
        before_score = before_info["score"].pov(side).score(mate_score=10000)
        played_san = before.san(move)
        board.push(move)
        after_info = engine.analyse(board, chess.engine.Limit(depth=depth))
        after_score = after_info["score"].pov(side).score(mate_score=10000)
        loss = max(0, (before_score - after_score) / 100)
        matched = move == best_move
        label = move_quality(loss, matched)
        rows.append({
            "Ply": ply, "Move": f"{(ply + 1)//2}{'.' if side else '...'} {played_san}",
            "Side": "White" if side else "Black", "Rating": label,
            "Played": played_san, "Engine move": before.san(best_move),
            "Evaluation loss": round(loss, 2), "Explanation": explain_quality(label, loss),
            "Best line": san_line(before, best_line), "Before FEN": before.fen(),
            "After FEN": board.fen(), "Before score": round(before_score / 100, 2),
            "After score": round(after_score / 100, 2),
        })
    return pd.DataFrame(rows)


def board_html(fen, highlight_san=None):
    board = chess.Board(fen)
    highlighted = None
    if highlight_san:
        try:
            suggested = board.parse_san(highlight_san)
            highlighted = (suggested.from_square, suggested.to_square)
        except ValueError:
            pass
    glyph = {"K":"♔","Q":"♕","R":"♖","B":"♗","N":"♘","P":"♙","k":"♚","q":"♛","r":"♜","b":"♝","n":"♞","p":"♟"}
    cells = []
    for rank in range(7, -1, -1):
        for file in range(8):
            square = chess.square(file, rank); piece = board.piece_at(square)
            tone = "light" if (rank + file) % 2 else "dark"
            color = "whitepiece" if piece and piece.color else "blackpiece"
            figure = glyph[piece.symbol()] if piece else ""
            hint_class = ""
            if highlighted and square == highlighted[0]: hint_class = " from-hint"
            elif highlighted and square == highlighted[1]: hint_class = " to-hint"
            file_label = f"<span class='coord file'>{chess.FILE_NAMES[file]}</span>" if rank == 0 else ""
            rank_label = f"<span class='coord rank'>{rank+1}</span>" if file == 0 else ""
            cells.append(f"<div class='sq {tone} {color}{hint_class}'><span class='glyph'>{figure}</span>{file_label}{rank_label}</div>")
    return "<div class='board'>" + "".join(cells) + "</div>"


PUZZLES = [
    {"level":"Easy","name":"Queen and king team up","fen":"6k1/8/5KQ1/8/8/8/8/8 w - - 0 1","line":["g6g7"],"hint":"Give check with the queen while your king protects it.","goal":"Mate in 1"},
    {"level":"Easy","name":"Close the net","fen":"7k/8/6K1/8/8/8/8/5Q2 w - - 0 1","line":["f1f8"],"hint":"Find a queen check that covers every escape square.","goal":"Mate in 1"},
    {"level":"Easy","name":"King protects the queen","fen":"k7/8/2K5/1Q6/8/8/8/8 w - - 0 1","line":["b5b7"],"hint":"Your king controls the square beside the black king.","goal":"Mate in 1"},
    {"level":"Easy","name":"Rook cuts off the king","fen":"8/8/1n6/2b5/5R2/2K5/8/1qk4b w - - 0 1","line":["f4f1"],"hint":"Find a rook check that the black king cannot escape.","goal":"Mate in 1"},
    {"level":"Medium","name":"Rook lifts with check","fen":"8/4R2p/2N5/8/k7/8/K7/8 w - - 0 1","line":["e7e5","h7h5","e5a5"],"hint":"Start with a rook check and keep the king boxed in.","goal":"Mate in 2"},
    {"level":"Medium","name":"Queen corridor","fen":"8/2Q5/2P5/7k/8/8/7K/4Q3 w - - 0 1","line":["c7h7","h5g4","e1g3"],"hint":"Drive the king toward the second queen.","goal":"Mate in 2"},
    {"level":"Medium","name":"Two queens coordinate","fen":"4N1kq/3pK3/8/8/4Q3/8/8/2Q5 w - - 0 1","line":["e4g6","h8g7","g6g7"],"hint":"Check with one queen; notice how the other can finish.","goal":"Mate in 2"},
    {"level":"Medium","name":"Rook and knight net","fen":"6N1/8/8/1Q6/3K4/N6P/8/3k4 w - - 0 1","line":["d4e3","d1e1","b5b1"],"hint":"Bring your king into the attack with a forcing move.","goal":"Mate in 2"},
    {"level":"Hard","name":"Bishop capture","fen":"4k3/8/8/QK6/8/6R1/3b4/1R5B w - - 0 1","line":["a5d2","e8f8","b1e1","f8f7","d2f4"],"hint":"Look beyond checks. Can you remove a key defender first?","goal":"Mate in 3"},
    {"level":"Hard","name":"Queen decoy","fen":"Q3q3/1K6/6k1/3R4/8/1Q6/8/8 w - - 0 1","line":["a8e8","g6g7","d5g5","g7f6","e8d8"],"hint":"Can you force the king toward the rook before the final queen move?","goal":"Mate in 3"},
    {"level":"Hard","name":"Rook transfer","fen":"8/4KQ2/1r1r4/8/7k/8/3R4/2R5 w - - 0 1","line":["c1h1","h4g3","h1g1","g3h3","f7h5"],"hint":"Find the rook move that starts a sequence of forcing checks.","goal":"Mate in 3"},
    {"level":"Hard","name":"Knight and queen net","fen":"7Q/2N5/5r2/7K/8/7k/8/4N3 w - - 0 1","line":["h5g5","f6h6","h8h6","h3g3","h6h4"],"hint":"The first move is a king move. How does it limit the replies?","goal":"Mate in 3"},
] 


def add_public_puzzles(puzzles):
    """Load selected open puzzle records as rated multi-move tactical challenges."""
    path = DATA / "lichess_puzzle_pack.csv"
    if chess is None or not path.exists():
        return puzzles
    try:
        rows = pd.read_csv(path).to_dict("records")
    except (OSError, pd.errors.ParserError):
        return puzzles
    theme_names = {
        "attraction": "Attraction", "crushing": "Winning tactic", "discoveredAttack": "Discovered attack",
        "fork": "Fork", "deflection": "Deflection", "pin": "Pin", "intermezzo": "Zwischen-move",
        "sacrifice": "Sacrifice", "exposedKing": "Exposed king", "mateIn2": "Mate in 2",
        "mateIn3": "Mate in 3", "mateIn4": "Mate in 4",
    }
    added = []
    for row in rows:
        try:
            board = chess.Board(str(row["FEN"]))
            # Lichess stores the opponent's last move first; apply it before showing the puzzle.
            if not board.is_valid() or board.turn != chess.BLACK:
                continue
            full_line = [chess.Move.from_uci(token) for token in str(row["Moves"]).split()]
            if not full_line or full_line[0] not in board.legal_moves:
                continue
            board.push(full_line[0])
            if board.turn != chess.WHITE:
                continue
            solution = full_line[1:]
            verify = board.copy()
            for move in solution:
                if move not in verify.legal_moves:
                    raise ValueError("illegal solution")
                verify.push(move)
            user_move_count = (len(solution) + 1) // 2
            if user_move_count < 2:
                continue
            rating = int(row["Rating"])
            level = "Expert" if rating >= 2200 else "Hard" if rating >= 1600 else None
            if not level:
                continue
            themes = str(row.get("Themes", "tactics")).split()
            readable = [theme_names[tag] for tag in themes if tag in theme_names]
            theme = readable[0] if readable else "Tactical sequence"
            first_move = solution[0]
            piece = board.piece_at(first_move.from_square)
            piece_name = chess.piece_name(piece.piece_type).lower() if piece else "piece"
            san = board.san(first_move)
            added.append({
                "level": level, "name": f"{theme} · {row['PuzzleId']}",
                "fen": board.fen(), "line": [move.uci() for move in solution],
                "hint": [f"Theme: {theme.lower()}. Look for forcing checks, captures, and threats.",
                         f"The key move starts with your {piece_name} on {chess.square_name(first_move.from_square)}.",
                         f"Try {san} ({chess.square_name(first_move.from_square)} to {chess.square_name(first_move.to_square)})."],
                "goal": f"Tactical line · {user_move_count} moves", "rating": rating,
                "themes": " · ".join(readable) if readable else "Tactics",
                "source": str(row.get("GameUrl", "")), "id": f"lichess_{row['PuzzleId']}",
            })
        except (ValueError, TypeError, KeyError, chess.InvalidMoveError):
            continue
    return puzzles + added


PUZZLES = add_public_puzzles(PUZZLES)


@st.fragment
def puzzle_board(puzzle_id, puzzle):
    if st.session_state.get("active_puzzle") != puzzle_id:
        st.session_state.active_puzzle = puzzle_id
        st.session_state.puzzle_fen = puzzle["fen"]
        st.session_state.puzzle_selected = None
        st.session_state.puzzle_line_index = 0
        st.session_state.puzzle_message = ""
        st.session_state.puzzle_hint_count = 0
        st.session_state.puzzle_mistakes = 0
        st.session_state.puzzle_done = False
    left, right = st.columns(2)
    with left:
        if st.button("↻ Reset", key=f"reset_{puzzle_id}"):
            st.session_state.puzzle_fen = puzzle["fen"]
            st.session_state.puzzle_selected = None
            st.session_state.puzzle_line_index = 0
            st.session_state.puzzle_hint_count = 0
            st.session_state.puzzle_mistakes = 0
            st.session_state.puzzle_done = False
            st.session_state.puzzle_message = "Puzzle reset."
    with right:
        hints = puzzle["hint"] if isinstance(puzzle["hint"], list) else [puzzle["hint"]]
        hint_count = st.session_state.get("puzzle_hint_count", 0)
        hint_label = "Show hint" if hint_count == 0 else f"Stronger hint · {min(hint_count + 1, len(hints))}/{len(hints)}"
        if st.button(hint_label, key=f"hint_{puzzle_id}", disabled=st.session_state.get("puzzle_done", False) or hint_count >= len(hints)):
            st.session_state.puzzle_hint_count = hint_count + 1
    if st.session_state.get("puzzle_hint_count", 0):
        hint_idx = min(st.session_state.puzzle_hint_count - 1, len(hints) - 1)
        st.info(hints[hint_idx])
    board = chess.Board(st.session_state.puzzle_fen)
    pieces = {"K":"♔","Q":"♕","R":"♖","B":"♗","N":"♘","P":"♙","k":"♚","q":"♛","r":"♜","b":"♝","n":"♞","p":"♟"}
    destinations = {move.to_square for move in board.legal_moves if move.from_square == st.session_state.puzzle_selected} if st.session_state.puzzle_selected is not None else set()
    changed, styles = False, []
    with st.container(key="puzzle_board"):
        for rank in range(7, -1, -1):
            columns = st.columns(8, gap=None)
            for file in range(8):
                square = chess.square(file, rank); piece = board.piece_at(square)
                light = (rank + file) % 2 == 1
                background = "#f0e6d2" if light else "#759568"
                if st.session_state.puzzle_selected == square: background = "#d8ef9d"
                if square in destinations: background = "#d4e6a0" if piece is None else "#e4b1a8"
                foreground = "#fff" if piece and piece.color else "#182923"
                outline = "#182923" if piece and piece.color else "#fff"
                key = f"puz_{puzzle_id}_{rank}_{file}"
                styles.append(f".st-key-{key} button{{background:{background}!important;color:{foreground}!important;-webkit-text-stroke:1.5px {outline};paint-order:stroke fill;border-radius:0!important;width:100%!important;height:auto!important;min-height:0!important;aspect-ratio:1/1!important;padding:0!important;margin:0!important;display:flex!important;align-items:center!important;justify-content:center!important;font-size:clamp(38px,4.4vw,66px)!important;line-height:1!important}}.st-key-{key} [data-testid='stElementContainer']{{margin:0!important;padding:0!important}}.st-key-{key} p{{font-size:clamp(38px,4.4vw,66px)!important;line-height:1!important;margin:0!important;padding:0!important}}")
                if square in destinations and not piece:
                    styles.append(f".st-key-{key} p{{font-size:clamp(14px,2vw,24px)!important;color:#1d5b46!important;-webkit-text-stroke:0!important;text-shadow:0 1px 2px #fff!important}}")
                if file == 0:
                    styles.append(f".st-key-{key} button::before{{content:'{rank+1}';position:absolute;top:2px;left:4px;font:600 clamp(8px,.8vw,11px) 'DM Mono',monospace;color:#17271f99;-webkit-text-stroke:0;line-height:1}}")
                if rank == 0:
                    styles.append(f".st-key-{key} button::after{{content:'{chess.FILE_NAMES[file]}';position:absolute;right:4px;bottom:2px;font:600 clamp(8px,.8vw,11px) 'DM Mono',monospace;color:#17271f99;-webkit-text-stroke:0;line-height:1}}")
                with columns[file]:
                    label = pieces.get(piece.symbol()," ") if piece else ("•" if square in destinations else " ")
                    with st.container(key=key): clicked = st.button(label, key=f"square_{puzzle_id}_{rank}_{file}", use_container_width=True)
                if not clicked or st.session_state.get("puzzle_done", False): continue
                changed = True
                selected = st.session_state.puzzle_selected
                if selected is None:
                    if piece and piece.color == board.turn:
                        st.session_state.puzzle_selected = square
                        st.session_state.puzzle_message = f"Selected {chess.square_name(square)}. Green dots show legal destinations."
                    else: st.session_state.puzzle_message = "Select one of your pieces first."
                    continue
                if square == selected:
                    st.session_state.puzzle_selected = None; st.session_state.puzzle_message = "Selection cleared."; continue
                move = chess.Move(selected, square)
                mover = board.piece_at(selected)
                if mover and mover.piece_type == chess.PAWN and chess.square_rank(square) == 7: move.promotion = chess.QUEEN
                if move not in board.legal_moves:
                    if piece and piece.color == board.turn:
                        st.session_state.puzzle_selected = square
                        st.session_state.puzzle_message = f"Selected {chess.square_name(square)}. Green dots show legal destinations."
                    else: st.session_state.puzzle_message = "That piece cannot move there."
                    continue
                expected = chess.Move.from_uci(puzzle["line"][st.session_state.puzzle_line_index])
                if move != expected:
                    st.session_state.puzzle_selected = None
                    st.session_state.puzzle_mistakes = st.session_state.get("puzzle_mistakes", 0) + 1
                    st.session_state.puzzle_message = "That move is legal, but this puzzle has a stronger forcing move. Check for checks, captures, and threats."
                    continue
                san = board.san(move); board.push(move)
                st.session_state.puzzle_fen = board.fen(); st.session_state.puzzle_selected = None
                st.session_state.puzzle_line_index += 1
                if board.is_checkmate() or st.session_state.puzzle_line_index >= len(puzzle["line"]):
                    ending = "checkmate" if board.is_checkmate() else "you found the full tactical line"
                    st.session_state.puzzle_message = f"Solved — {san}; {ending}!"
                    st.session_state.puzzle_done = True
                    st.session_state.puzzles_solved = st.session_state.get("puzzles_solved", 0) + 1
                    st.session_state.puzzle_streak = st.session_state.get("puzzle_streak", 0) + 1 if st.session_state.get("puzzle_mistakes", 0) == 0 else 0
                    continue
                if st.session_state.puzzle_line_index < len(puzzle["line"]):
                    reply = chess.Move.from_uci(puzzle["line"][st.session_state.puzzle_line_index])
                    reply_san = board.san(reply); board.push(reply)
                    st.session_state.puzzle_fen = board.fen(); st.session_state.puzzle_line_index += 1
                    st.session_state.puzzle_message = f"Good move: {san}. Opponent replies {reply_san}. Now find your next move."
    st.markdown("<style>"+"".join(styles)+"</style>",unsafe_allow_html=True)
    if changed: st.rerun(scope="fragment")
    if st.session_state.puzzle_message.startswith("Solved"): st.success(st.session_state.puzzle_message)
    elif st.session_state.puzzle_message: st.info(st.session_state.puzzle_message)


if "pending_navigation" in st.session_state:
    st.session_state["page_nav"] = st.session_state.pop("pending_navigation")
    suggested = st.session_state.pop("pending_puzzle_level", None)
    if suggested: st.session_state["puzzle_level"] = suggested

with st.sidebar:
    st.markdown("<div class='brand'><span class='brand-icon'>♞</span><span><span class='brand-name'>CHESSLENS</span><br><span class='brand-sub'>MONGOLIA CHESS LAB</span></span></div>", unsafe_allow_html=True)
    st.caption("Analyze games · train tactics · explore local chess")
    st.markdown("<div class='sidebar-kicker'>YOUR WORKSPACE</div>",unsafe_allow_html=True)
    page = st.radio("Go to", ["Review a game", "Puzzle training", "Mongolia chess data", "Project guide"], label_visibility="collapsed",key="page_nav")
    st.markdown("---")
    st.caption("Upload a PGN to begin. Screenshots and game links are not PGN files.")


if page == "Review a game":
    st.markdown("<div class='hero'><div class='eyebrow'>YOUR GAME · YOUR NEXT IMPROVEMENT</div><h1>See what to practice next.</h1><p>Load a game. ChessLens will point to the moves that changed the evaluation, show a stronger alternative, and let you inspect the position.</p></div>", unsafe_allow_html=True)
    source = st.radio("How do you want to load the game?", ["Upload a PGN", "Paste PGN text", "Try the demo"], horizontal=True)
    demo = '''[Event "ChessLens demo"]\n[Site "Mongolia"]\n[Date "2026.01.01"]\n[White "Player"]\n[Black "Opponent"]\n[Result "*"]\n\n1. e4 e5 2. Nf3 Nc6 3. Bc4 Bc5 4. c3 Nf6 5. d4 exd4 6. cxd4 Bb4+ 7. Nc3 Nxe4 8. O-O Bxc3 9. d5 Bf6 10. Re1 Ne7 *\n'''
    content = ""
    if source == "Upload a PGN":
        file = st.file_uploader("Choose a .pgn or .txt file", type=["pgn","txt"], key="single_pgn")
        if file: content = file.getvalue().decode("utf-8", errors="replace")
        st.caption("On Chess.com, open the completed game, choose Share, then PGN → Download. Upload that file here.")
    elif source == "Paste PGN text":
        content = st.text_area("Paste the moves exported from Chess.com or Lichess", height=150, placeholder='[Event "My game"]\n\n1. e4 e5 2. Nf3 Nc6 ...')
    else:
        content = demo
        st.info("Demo game loaded. Use it to see how the review works before adding your own game.")

    games = []
    if content.strip() and chess is None:
        st.error("Install the project packages first: `python -m pip install -r requirements.txt`.")
    elif content.strip():
        try: games = parse_games(content)
        except ValueError as error: st.warning(str(error))
    if games:
        chosen = 0
        if len(games) > 1:
            chosen = st.selectbox("This PGN contains multiple games", range(len(games)), format_func=lambda index: f"Game {index + 1}: {games[index].headers.get('White','White')} vs {games[index].headers.get('Black','Black')}")
            game = games[chosen]
        else: game = games[0]
        moves = list(game.mainline_moves()); headers = game.headers
        m1, m2, m3 = st.columns(3)
        m1.metric("Game length", f"{(len(moves)+1)//2} moves")
        m2.metric("White", headers.get("White", "Unknown"))
        m3.metric("Result", {"1-0":"White won","0-1":"Black won","1/2-1/2":"Draw","*":"In progress"}.get(headers.get("Result","*"),headers.get("Result","*")))
        local_profile=None
        local_fide=load_csv("fide_mongolia_clean.csv")
        if not local_fide.empty:
            local_fide["age"]=pd.to_numeric(local_fide["age"],errors="coerce")
            local_fide["rating"]=pd.to_numeric(local_fide["rating"],errors="coerce")
            with st.expander("🇲🇳 Personalize this review with Mongolian FIDE data"):
                st.caption("Optional: compare your rating with Mongolian players in your age band. This sets a suggested puzzle starting level beside your engine review.")
                use_local=st.checkbox("Add my age and FIDE rating",key="review_use_local_profile")
                if use_local:
                    local_dates=sorted(local_fide["list_text"].dropna().astype(str).unique())
                    p1,p2,p3=st.columns([1.2,1,1.2])
                    snapshot=p1.selectbox("FIDE snapshot",local_dates,index=len(local_dates)-1,key="review_fide_snapshot")
                    player_age=p2.slider("Your age",5,90,18,key="review_fide_age")
                    player_rating=p3.number_input("Your FIDE rating",1000,3000,1500,25,key="review_fide_rating")
                    if player_age<14: peer_group="Under 14"
                    elif player_age<18: peer_group="14-17"
                    elif player_age<26: peer_group="18-25"
                    elif player_age<41: peer_group="26-40"
                    elif player_age<61: peer_group="41-60"
                    else: peer_group="Over 60"
                    snapshot_data=local_fide[local_fide["list_text"].astype(str).eq(snapshot)]
                    peer_ratings=snapshot_data.loc[snapshot_data["age_group"].eq(peer_group)&snapshot_data["rating"].notna(),"rating"]
                    if not peer_ratings.empty:
                        local_percentile=float((peer_ratings<=player_rating).mean()*100)
                        suggested_level="Easy" if local_percentile<33 else "Medium" if local_percentile<75 else "Hard"
                        local_profile={"percentile":local_percentile,"peer_group":peer_group,"count":len(peer_ratings),"snapshot":snapshot,"suggested_level":suggested_level,"rating":player_rating,"median":float(peer_ratings.median())}
                        x1,x2=st.columns(2)
                        x1.metric("Your place in this local age band",f"{local_percentile:.0f}%",f"of {len(peer_ratings):,} players")
                        x2.metric("Same-band median rating",f"{peer_ratings.median():.0f}",f"your rating {player_rating-peer_ratings.median():+.0f} points")
                        st.caption(f"Suggested puzzle starting level: {suggested_level}. This is a local-rating-based starting suggestion; adjust it if it feels too easy or hard.")
                    else: st.warning(f"No rated players with known ages in the {peer_group} band for {snapshot}.")
        with st.expander("Analysis settings", expanded=False):
            depth = st.slider("Engine depth", 8, 18, 10, help="Deeper analysis takes longer. Use the same depth when comparing games.")
            max_plies = st.slider("How many individual turns to analyze", 10, 160, min(60, max(10, len(moves))), step=10)
            st.caption("An individual turn is one move by White or Black. Forty individual turns are twenty full move pairs.")
        engine = engine_path()
        if not engine: st.warning("Stockfish was not found. Install it with `brew install stockfish`, then restart ChessLens.")
        else:
            signature = hashlib.sha256(f"{content}{chosen}{depth}{max_plies}".encode()).hexdigest()
            if st.button("Analyze my game", type="primary", use_container_width=True):
                try:
                    with st.spinner("Stockfish is checking the positions. This can take a little while…"):
                        with chess.engine.SimpleEngine.popen_uci(engine) as bot:
                            bot.configure({"Threads":1,"Hash":64})
                            result = analyze_game(game, bot, depth, max_plies)
                    st.session_state.review_signature = signature
                    st.session_state.review_result = result
                except Exception as error: st.error(f"Analysis couldn't finish: {error}")
            result = st.session_state.get("review_result") if st.session_state.get("review_signature") == signature else None
            if result is not None and not result.empty:
                st.markdown("### Your review")
                counts = result["Rating"].value_counts()
                c1,c2,c3,c4 = st.columns(4)
                c1.metric("Best moves", int(counts.get("Best move",0)), f"of {len(result)} analyzed")
                c2.metric("Mistakes", int(counts.get("Mistake",0)))
                c3.metric("Blunders", int(counts.get("Blunder",0)))
                c4.metric("Average loss", f"{result['Evaluation loss'].mean():.2f} pawns")
                st.caption("Best move means the move matched Stockfish's first choice at this depth. It is an engine comparison, not a grade of your chess skill.")
                if local_profile:
                    biggest=result.sort_values("Evaluation loss",ascending=False).iloc[0]
                    st.markdown(f"<div class='note'><b>Your Mongolia-aware next step:</b> your rating is above about <b>{local_profile['percentile']:.0f}%</b> of FIDE-listed players aged <b>{local_profile['peer_group']}</b> in {local_profile['snapshot']}. Start with <b>{local_profile['suggested_level']}</b> puzzles, then review <b>{biggest['Move']}</b> where this game lost {biggest['Evaluation loss']:.2f} pawns. Your engine move suggestions still come from this PGN and Stockfish.</div>",unsafe_allow_html=True)
                    if st.button(f"Start {local_profile['suggested_level']} puzzles",type="primary",key="review_to_local_puzzles"):
                        st.session_state.pending_navigation="Puzzle training"
                        st.session_state.pending_puzzle_level=local_profile["suggested_level"]
                        st.rerun()
                st.markdown("#### Start with the moments that matter")
                critical = result[result["Evaluation loss"] >= .5].sort_values("Evaluation loss", ascending=False)
                focus = critical if not critical.empty else result.sort_values("Evaluation loss", ascending=False).head(min(5,len(result)))
                move_ids = focus["Ply"].astype(int).tolist()
                def move_choice_label(ply):
                    selected = result[result["Ply"].eq(ply)].iloc[0]
                    plain = plain_move_instruction(selected["Before FEN"], selected["Played"])
                    return f"{selected['Move']} · {plain} · {selected['Rating']} · lost {selected['Evaluation loss']:.2f} pawns"
                selected_ply = st.selectbox("Choose a move to review", move_ids, format_func=move_choice_label)
                row = result[result["Ply"].eq(selected_ply)].iloc[0]
                col_board,col_coach = st.columns([1,1.1])
                with col_board:
                    st.markdown("**Position before the move**")
                    st.markdown(board_html(row["Before FEN"], row["Engine move"]), unsafe_allow_html=True)
                    st.caption(f"Gold square = start · green square = destination. {row['Side']} played {row['Played']}.")
                with col_coach:
                    st.markdown("**What to learn from it**")
                    st.markdown(f"<div class='note'><b>{row['Rating']}</b><br>{row['Explanation']}</div>", unsafe_allow_html=True)
                    suggestion_text=plain_move_instruction(row["Before FEN"],row["Engine move"])
                    st.markdown(f"<div class='move-card'><small>Stockfish's suggested move · notation</small><strong>{row['Engine move']}</strong><p>{suggestion_text}</p><span>Gold square = where to start · green square = where to move</span></div>",unsafe_allow_html=True)
                    st.metric("Evaluation lost after the played move",f"{row['Evaluation loss']:.2f} pawns")
                    st.markdown("**Move-by-move explanation**")
                    line_table=explain_engine_line(row["Before FEN"],row["Best line"])
                    st.dataframe(line_table,use_container_width=True,hide_index=True,height=min(340,42*(len(line_table)+1)))
                    with st.expander("Show standard chess notation"):
                        st.code(row["Best line"], language=None)
                    st.caption(f"Evaluation from {row['Side']}'s point of view: {row['Before score']:+.2f} before → {row['After score']:+.2f} after the played move.")
                with st.expander("See all analyzed moves"):
                    st.dataframe(result[["Move","Side","Rating","Engine move","Evaluation loss","Explanation"]], use_container_width=True, hide_index=True)
                chart = result.set_index("Move")["Evaluation loss"]
                st.markdown("#### Which moves changed the game most?")
                st.caption("Longer bars mark positions to revisit. Loss is measured in pawns from the mover's point of view.")
                st.bar_chart(chart, color="#1d5b46", height=260)
                st.download_button("Download move review (CSV)", result.drop(columns=["Before FEN","After FEN"],errors="ignore").to_csv(index=False).encode(), "chesslens_review.csv", "text/csv")
    else:
        if source != "Upload a PGN" or not st.session_state.get("single_pgn"):
            st.markdown("<div class='note'><b>What is a PGN?</b> It's a small text file containing the moves from a chess game. A screenshot or game URL does not include the move data ChessLens needs.</div>", unsafe_allow_html=True)

    with st.expander("Compare multiple games to track progress"):
        st.write("Upload games from the same player. Keep engine depth fixed and select the same color to compare their move decisions over time.")
        comparison_files = st.file_uploader("Select PGN files (multiple games in one archive are supported)", type=["pgn","txt"], accept_multiple_files=True, key="progress_uploads")
        if comparison_files:
            color = st.radio("Player's color", ["White","Black","All moves"], horizontal=True, key="progress_color")
            compare_depth = st.slider("Depth for every game",8,14,10,key="progress_depth")
            compare_plies = st.slider("Maximum half-moves per game",20,120,40,step=20,key="progress_plies")
            progress_signature=hashlib.sha256(("|".join(f"{f.name}:{hashlib.sha256(f.getvalue()).hexdigest()}" for f in comparison_files)+color+str(compare_depth)+str(compare_plies)).encode()).hexdigest()
            if st.session_state.get("progress_signature") != progress_signature: st.session_state.pop("progress_summary",None)
            if st.button("Compare my games", type="primary", key="run_progress"):
                try:
                    items=[]; seq=0
                    for uploaded in comparison_files:
                        for number,parsed in enumerate(parse_games(uploaded.getvalue().decode("utf-8",errors="replace")),1):
                            date=parsed.headers.get("Date","")
                            date=date if re.fullmatch(r"\d{4}\.\d{2}\.\d{2}",date) else None
                            players=f"{parsed.headers.get('White','White')} vs {parsed.headers.get('Black','Black')}"
                            items.append({"game":parsed,"date":date,"label":f"{players} · {date or uploaded.name + ' #' + str(number)}","order":seq}); seq+=1
                    if items and all(item["date"] for item in items): items.sort(key=lambda item:(item["date"],item["order"]))
                    if len(items)>10: items=items[:10]
                    if len(items)<2: st.warning("Add at least two games to compare. Upload games in oldest-first order when their PGNs do not include dates.")
                    elif not engine_path(): st.warning("Install Stockfish with `brew install stockfish` to compare games.")
                    else:
                        summaries=[]; progress=st.progress(0,text="Preparing game comparison…")
                        with st.spinner(f"Analyzing {len(items)} games at the same depth…"):
                            with chess.engine.SimpleEngine.popen_uci(engine_path()) as bot:
                                bot.configure({"Threads":1,"Hash":64})
                                for number,item in enumerate(items,1):
                                    moves=analyze_game(item["game"],bot,compare_depth,compare_plies)
                                    if color!="All moves": moves=moves[moves["Side"].eq(color)]
                                    if moves.empty: continue
                                    count=len(moves); errors=int(moves["Rating"].isin(["Mistake","Blunder"]).sum())
                                    summaries.append({"Game":item["label"],"Analyzed turns":count,"Average loss (pawns)":round(moves["Evaluation loss"].mean(),2),"Best move rate (%)":round(moves["Rating"].eq("Best move").mean()*100,1),"Mistakes + blunders":errors,"Major errors per 40 turns":round(40*errors/count,1)})
                                    progress.progress(number/len(items),text=f"Analyzed {number} of {len(items)} games")
                        if len(summaries)>=2:
                            st.session_state.progress_summary=pd.DataFrame(summaries)
                            st.session_state.progress_signature=progress_signature
                        else: st.warning("Not enough analyzed moves for a comparison. Choose longer games.")
                except Exception as error: st.error(f"Could not compare these games: {error}")
            summary=st.session_state.get("progress_summary") if st.session_state.get("progress_signature")==progress_signature else None
            if summary is not None:
                first=float(summary.iloc[0]["Average loss (pawns)"]); last=float(summary.iloc[-1]["Average loss (pawns)"])
                if last<first: st.success(f"Average loss moved from {first:.2f} to {last:.2f} pawns across these games.")
                elif last>first: st.info(f"Average loss moved from {first:.2f} to {last:.2f} pawns. Check the highest-loss moments in those games.")
                else: st.info(f"Average loss was {last:.2f} pawns in the first and latest game.")
                st.caption("A change is a progress signal, not proof the app caused improvement. Game results and position difficulty differ.")
                st.dataframe(summary,use_container_width=True,hide_index=True)
                st.line_chart(summary.set_index("Game")["Average loss (pawns)"],color="#1d5b46",height=230)
                st.bar_chart(summary.set_index("Game")[["Mistakes + blunders","Major errors per 40 turns"]],height=230)
                st.download_button("Download progress comparison",summary.to_csv(index=False).encode(),"chesslens_progress.csv","text/csv",key="progress_csv")


elif page == "Puzzle training":
    st.markdown("<div class='hero'><div class='eyebrow'>CHESSLENS TRAINING ROOM</div><h1>Find the move that changes everything.</h1><p>Work through tactical positions from quick checkmates to multi-move combinations. Choose a difficulty that makes you think, use progressive hints when you need them, and track your clean solves.</p></div>", unsafe_allow_html=True)
    if chess is None: st.error("Install the packages in requirements.txt before playing.")
    else:
        level = st.radio("Choose your challenge", ["Easy","Medium","Hard","Expert"], horizontal=True,key="puzzle_level")
        level_counts = {name:sum(p["level"]==name for p in PUZZLES) for name in ["Easy","Medium","Hard","Expert"]}
        count_cols=st.columns(4)
        for col,name in zip(count_cols,["Easy","Medium","Hard","Expert"]):
            col.metric(name,f"{level_counts[name]} puzzles",help={"Easy":"Mate in one · build the pattern","Medium":"Mate in two · calculate replies","Hard":"Rated tactics · 1,600–2,199","Expert":"Rated tactics · 2,200+"}[name])
        selection = [(i,p) for i,p in enumerate(PUZZLES) if p["level"] == level]
        choice_key=f"puzzle_choice_{level}"
        if st.button("⤨ Surprise me with a puzzle",key="shuffle_puzzle"):
            st.session_state[choice_key]=random.randrange(len(selection))
        chosen = st.selectbox("Choose a puzzle", range(len(selection)), format_func=lambda i:f"{i+1} of {len(selection)} · {selection[i][1]['name']}"+(f" · {selection[i][1]['rating']}" if selection[i][1].get("rating") else ""), key=choice_key)
        puzzle_id,puzzle = selection[chosen]
        puzzle_id=puzzle.get("id",str(puzzle_id))
        themes=puzzle.get("themes","Checkmate pattern")
        rating_chip=f"♟ Lichess {puzzle['rating']}" if puzzle.get("rating") else "♟ ChessLens composition"
        st.markdown(f"<div class='puzzle-panel'><div class='puzzle-kicker'>{level} challenge · {chosen+1} of {len(selection)}</div><div class='puzzle-title'>{puzzle['name']}</div><div style='margin:.45rem 0'><span class='puzzle-chip'>{rating_chip}</span><span class='puzzle-chip'>{puzzle['goal']}</span><span class='puzzle-chip'>{themes}</span></div><div class='puzzle-description'>Find the forcing line. The opponent will play the selected reply after your correct move.</div></div>",unsafe_allow_html=True)
        left,right=st.columns([1.2,1])
        with left:
            user_moves=(len(puzzle["line"])+1)//2
            made=max(0,(st.session_state.get("puzzle_line_index",0)//2)+1)
            if st.session_state.get("active_puzzle")==puzzle_id and not st.session_state.get("puzzle_done",False):
                st.progress(min(1.0,(made-1)/max(1,user_moves)),text=f"Find your move · step {min(made,user_moves)} of {user_moves}")
            st.caption("Select a piece, then choose a highlighted destination. The board marks captures in red.")
            with st.container(key="puzzle_board_frame"):
                puzzle_board(puzzle_id,puzzle)
        with right:
            st.markdown("### Your session")
            score_a,score_b=st.columns(2)
            score_a.metric("Solved",st.session_state.get("puzzles_solved",0))
            score_b.metric("Clean streak",st.session_state.get("puzzle_streak",0))
            st.metric("Misses on this puzzle",st.session_state.get("puzzle_mistakes",0))
            st.markdown("### A good solving routine")
            st.write("**1 · Checks** Can you give check?\n\n**2 · Captures** Is a valuable piece loose?\n\n**3 · Threats** Can you create a double attack, pin, or mating threat?")
            st.caption("Hints get more specific with each click. A wrong try is a chance to recheck the position.")
            if puzzle.get("source"):
                st.link_button("Open original game ↗",puzzle["source"],use_container_width=True)
                st.caption("Curated from Lichess's CC0 public puzzle database. Original puzzle IDs and game links are retained.")
            else:
                st.caption("Composed mating positions. FIDE data supplies local player context, not puzzle positions.")


elif page == "Mongolia chess data":
    st.markdown("<div class='hero'><div class='eyebrow'>THE LOCAL CHESS LANDSCAPE</div><h1>Chess in Mongolia, by the numbers.</h1><p>FIDE rating lists show who is visible in rated chess. This is the local context for a chess-learning app; Stockfish separately studies the moves in a player's own PGN.</p></div>", unsafe_allow_html=True)
    st.markdown("<div class='note'><b>Try the Mongolia rating game:</b> In <i>Guess the rating</i>, compare two anonymous real FIDE profiles and see if you can spot the higher rating.</div>",unsafe_allow_html=True)
    fide=load_csv("fide_mongolia_clean.csv")
    if fide.empty: st.error("Missing data/fide_mongolia_clean.csv. Keep the data folder beside app.py.")
    else:
        fide["age"] = pd.to_numeric(fide["age"],errors="coerce")
        fide["rating"] = pd.to_numeric(fide["rating"],errors="coerce")
        dates=sorted(fide["list_text"].dropna().astype(str).unique())
        date=st.selectbox("Choose a FIDE list",dates,index=len(dates)-1)
        current=fide[fide["list_text"].astype(str).eq(date)].copy()
        known=current[current["age"].notna()].copy()
        known["Cohort"]=known["age"].map(lambda age:"Under 18" if age<18 else "18+")
        junior_count=int(known["age"].lt(18).sum()); share=100*junior_count/len(known) if len(known) else 0
        a,b,c=st.columns(3)
        a.metric("FIDE-listed players",f"{current['player_id'].nunique():,}")
        b.metric("Median rating",f"{current['rating'].median():,.0f}")
        c.metric("Under-18 share",f"{share:.1f}%",f"{junior_count:,} of known ages")
        tab_trend,tab_cohorts,tab_profile,tab_benchmark,tab_duel,tab_records,tab_forecast,tab_types=st.tabs(["Age trend","Compare cohorts","Player profile","Local rating benchmark","Guess the rating","Player records","Rating lab","Player types"])
        all_known=fide.dropna(subset=["age","rating"]).copy()
        all_known["Cohort"]=all_known["age"].map(lambda age:"Under 18" if age<18 else "18+")
        totals=all_known.groupby(["list_text","Cohort"]).size().unstack(fill_value=0)
        shares=totals.div(totals.sum(axis=1),axis=0).mul(100).reindex(dates)
        cohort_stats=all_known.groupby(["list_text","Cohort"]).agg(Players=("rating","size"),Median_rating=("rating","median"))
        cohort_stats["Active_share"]=(all_known.assign(active_yes=all_known["active"].astype(str).str.lower().eq("yes").astype(int)).groupby(["list_text","Cohort"])["active_yes"].mean()*100)
        median_trend=cohort_stats["Median_rating"].unstack("Cohort").reindex(dates)
        active_trend=cohort_stats["Active_share"].unstack("Cohort").reindex(dates)
        with tab_trend:
            st.subheader("Are young players making up a larger share?")
            st.line_chart(shares[["Under 18","18+"]],color=["#1d5b46","#bb7a26"],height=330)
            beginning=float(shares["Under 18"].iloc[0]); ending=float(shares["Under 18"].iloc[-1]); lowdate=shares["Under 18"].idxmin(); low=float(shares.loc[lowdate,"Under 18"])
            st.markdown(f"<div class='note'>Under-18 share was <b>{beginning:.1f}%</b> in {dates[0]}, fell to <b>{low:.1f}%</b> in {lowdate}, and reached <b>{ending:.1f}%</b> in {dates[-1]}. These are snapshots, not a yearly series.</div>",unsafe_allow_html=True)
            st.caption("Share uses records with a known birth year. A change in the FIDE-listed group does not tell us why participation changed.")
        with tab_cohorts:
            st.subheader("Under-18 players and adults: what differs?")
            gap=median_trend["18+"]-median_trend["Under 18"]
            first_year,last_year=dates[0],dates[-1]
            gap_start=float(gap.loc[first_year]); gap_end=float(gap.loc[last_year])
            c1,c2,c3=st.columns(3)
            c1.metric(f"Under-18 median · {last_year}",f"{median_trend.loc[last_year,'Under 18']:.0f}")
            c2.metric(f"Adult median · {last_year}",f"{median_trend.loc[last_year,'18+']:.0f}")
            c3.metric("Adult–junior rating gap",f"{gap_end:.0f} points",f"{gap_start-gap_end:+.0f} points vs {first_year}")
            st.markdown("**Median rating across FIDE snapshots**")
            st.line_chart(median_trend[["Under 18","18+"]],color=["#1d5b46","#bb7a26"],height=300)
            st.markdown("**Share marked active in each age group**")
            st.line_chart(active_trend[["Under 18","18+"]],color=["#1d5b46","#bb7a26"],height=260)
            active_j=float(active_trend.loc[last_year,"Under 18"]); active_a=float(active_trend.loc[last_year,"18+"])
            st.markdown(f"<div class='note'><b>Finding:</b> the median rating gap between adults and under-18 players changed from <b>{gap_start:.0f}</b> points in {first_year} to <b>{gap_end:.0f}</b> in {last_year}. In the latest list, <b>{active_j:.1f}%</b> of under-18 records and <b>{active_a:.1f}%</b> of adult records are marked active.</div>",unsafe_allow_html=True)
            st.caption("These are different player groups in each snapshot, not progress scores for the same people. The result helps describe the local audience; it cannot show that ChessLens improves ratings.")
            st.markdown("**How this comparison shapes ChessLens:** the age-band benchmark and anonymous FIDE rating game let local visitors explore these group differences using the same underlying data.")
            stats_table=cohort_stats.reset_index().rename(columns={"list_text":"FIDE list","Cohort":"Age cohort","Players":"Player records","Median_rating":"Median FIDE rating","Active_share":"Marked active (%)"})
            st.dataframe(stats_table,use_container_width=True,hide_index=True)
            st.download_button("Download cohort comparison (CSV)",stats_table.to_csv(index=False).encode(),"mongolia_age_cohort_comparison.csv","text/csv")
        with tab_profile:
            c1,c2=st.columns(2)
            with c1:
                st.subheader(f"Age groups · {date}")
                st.bar_chart(current["age_group"].fillna("Unknown").value_counts().sort_index(),horizontal=True,color="#1d5b46",height=300)
            with c2:
                st.subheader(f"Median rating by age cohort · {date}")
                st.bar_chart(known.groupby("Cohort")["rating"].median(),color="#bb7a26",height=300)
            st.markdown(f"<div class='note'><b>How this local data is used:</b> The under-18 group is <b>{share:.1f}%</b> of this list's known ages. The local FIDE histories also power a two-year rating forecast and player-trajectory clusters, while the benchmark compares visitors with same-age Mongolian players.</div>",unsafe_allow_html=True)
        with tab_benchmark:
            st.subheader("Compare your rating with local peers")
            st.write(f"Enter your age and current FIDE rating. ChessLens will compare your rating with players in the **{date} FIDE list** who are in the same age band.")
            age=st.slider("Your age",5,90,18,key="benchmark_age")
            your_rating=st.number_input("Your current FIDE rating",min_value=1000,max_value=3000,value=1500,step=25,key="benchmark_rating")
            if age<14: age_group="Under 14"
            elif age<18: age_group="14-17"
            elif age<26: age_group="18-25"
            elif age<41: age_group="26-40"
            elif age<61: age_group="41-60"
            else: age_group="Over 60"
            peers=current[(current["age_group"]==age_group)&current["rating"].notna()]["rating"]
            if peers.empty:
                st.warning(f"There are no records in the {age_group} band for this list.")
            else:
                median=float(peers.median()); upper=float(peers.quantile(.75)); percentile=float((peers<=your_rating).mean()*100)
                a,b,c=st.columns(3)
                a.metric("Your local percentile",f"{percentile:.0f}%",f"among {len(peers):,} players aged {age_group}")
                b.metric("Peer-group median",f"{median:.0f}",f"your rating is {your_rating-median:+.0f} points")
                c.metric("Upper-quartile benchmark",f"{upper:.0f}",f"{max(0,upper-your_rating):.0f} points away" if your_rating<upper else "you meet this benchmark")
                bins=list(range(1000,3101,100)); counts=pd.cut(peers.clip(1000,3000),bins=bins,right=False,include_lowest=True).value_counts().sort_index()
                nonzero=counts[counts>0]
                low=min(int(nonzero.index[0].left),(int(your_rating)//100)*100)
                high=max(int(nonzero.index[-1].right),(int(your_rating)//100)*100+100)
                counts=counts[(counts.index.map(lambda band:band.left>=low))&(counts.index.map(lambda band:band.right<=high))]
                hist=pd.DataFrame({"Rating band":[f"{int(interval.left)}–{int(interval.right)}" for interval in counts.index],"Players":counts.values})
                st.markdown("**How ratings are distributed in your age band**")
                st.bar_chart(hist.set_index("Rating band"),color="#1d5b46",height=280)
                st.markdown(f"<div class='note'><b>Your comparison:</b> Your rating matches or exceeds about <b>{percentile:.0f}%</b> of players in the <b>{age_group}</b> band in this FIDE list. The benchmark is descriptive; it does not predict how well you will play a particular game.</div>",unsafe_allow_html=True)
                st.caption("Your entered age and rating are used for this comparison only; they are not added to the FIDE dataset or saved to a project file. This benchmark covers FIDE-listed players, not every chess player in Mongolia.")
        with tab_duel:
            st.subheader("Higher or lower? · Mongolia FIDE edition")
            st.write(f"Two anonymous players from the **{date}** FIDE list. Guess which one has the higher rating.")
            mode=st.radio("Round style",["Warm-up · ratings far apart","Close call · ratings within 100"],horizontal=True,key="duel_mode")
            pair_key=(date,mode)
            def new_pair():
                records=current.dropna(subset=["rating"]).to_dict("records")
                selected=None
                for _ in range(300):
                    a,b=random.sample(records,2); gap=abs(float(a["rating"])-float(b["rating"]))
                    if (mode.startswith("Warm-up") and gap>=250) or (mode.startswith("Close") and 0<gap<=100):
                        selected=[a,b]; break
                if selected is None: selected=random.sample(records,2)
                return selected
            if st.session_state.get("duel_key")!=pair_key or "duel_pair" not in st.session_state:
                st.session_state.duel_key=pair_key; st.session_state.duel_pair=new_pair(); st.session_state.duel_result=None
            if st.button("Shuffle players",key="shuffle_duel"):
                st.session_state.duel_pair=new_pair(); st.session_state.duel_result=None
            player_a,player_b=st.session_state.duel_pair
            card_a,card_b=st.columns(2)
            for col,label,player in [(card_a,"A",player_a),(card_b,"B",player_b)]:
                with col:
                    title=str(player.get("title","none"))
                    title="No FIDE title listed" if title.lower() in {"none","nan",""} else title
                    age_band=str(player.get("age_group","Age unknown"))
                    st.markdown(f"<div class='note'><div class='eyebrow'>PLAYER {label}</div><h2>{title}</h2><p>Age group: <b>{age_band}</b></p></div>",unsafe_allow_html=True)
            guess_a,guess_b=st.columns(2)
            locked=st.session_state.duel_result is not None
            chose_a=guess_a.button("A has the higher rating",key="guess_a",use_container_width=True,disabled=locked)
            chose_b=guess_b.button("B has the higher rating",key="guess_b",use_container_width=True,disabled=locked)
            if chose_a or chose_b:
                guess="A" if chose_a else "B"
                higher="A" if float(player_a["rating"])>float(player_b["rating"]) else "B"
                correct=guess==higher
                st.session_state.duel_result={"correct":correct,"guess":guess,"higher":higher}
                st.session_state.duel_rounds=st.session_state.get("duel_rounds",0)+1
                st.session_state.duel_correct=st.session_state.get("duel_correct",0)+int(correct)
                st.session_state.duel_streak=st.session_state.get("duel_streak",0)+1 if correct else 0
                st.session_state.duel_best= max(st.session_state.get("duel_best",0),st.session_state.duel_streak)
            result=st.session_state.duel_result
            if result:
                gap=abs(float(player_a["rating"])-float(player_b["rating"]))
                if result["correct"]: st.success(f"Rating radar! Player {result['higher']} is higher-rated.")
                else: st.info(f"The rating goblin got you. Player {result['higher']} is higher-rated this round.")
                st.write(f"**Player A:** {float(player_a['rating']):.0f} · **Player B:** {float(player_b['rating']):.0f} · **Gap:** {gap:.0f} points")
                st.caption("Player names are anonymized in this project dataset. Each round samples actual FIDE-listed profiles.")
            score_a,score_b,score_c=st.columns(3)
            score_a.metric("Correct guesses",st.session_state.get("duel_correct",0),f"of {st.session_state.get('duel_rounds',0)} rounds")
            score_b.metric("Current streak",st.session_state.get("duel_streak",0))
            score_c.metric("Best streak",st.session_state.get("duel_best",0))
            st.caption("Warm-up pairs differ by at least 250 rating points. Close-call pairs are within 100 points. Both use the selected FIDE snapshot.")
        with tab_records:
            st.subheader("Explore the selected list")
            age_filter=st.multiselect("Age groups",sorted(current["age_group"].fillna("Unknown").unique()),default=sorted(current["age_group"].fillna("Unknown").unique()))
            view=current[current["age_group"].fillna("Unknown").isin(age_filter)].copy()
            cols=[col for col in ["player_id","rating","title","sex","age","age_group","active","games"] if col in view]
            st.dataframe(view[cols].sort_values("rating",ascending=False),use_container_width=True,hide_index=True)
            st.download_button("Download this filtered list",view[cols].to_csv(index=False).encode(),f"mongolia_fide_{date}.csv","text/csv")
        with tab_forecast:
            st.subheader("Can local player history improve a two-year rating estimate?")
            st.write("We train a model on Mongolian FIDE players' age, rating, sex, and games listed in a January snapshot. We compare its predictions with a simple estimate from players in the same age and rating bands.")
            if KMeans is None:
                st.error("The rating lab needs scikit-learn. Install the packages from requirements.txt and restart Streamlit.")
            else:
                with st.spinner("Preparing the player-separated evaluation…"):
                    transitions, held_out, score, forecast_model = rating_lab_data(str(DATA / "fide_mongolia_clean.csv"))
                if held_out is None or held_out.empty:
                    st.warning("There are not enough linked two-year player records to evaluate a forecast.")
                else:
                    test_players=held_out["player_id"].nunique()
                    total_players=transitions["player_id"].nunique()
                    model_mae=score["ML model"]["MAE"]; baseline_mae=score["Similar players"]["MAE"]
                    model_rmse=score["ML model"]["RMSE"]; baseline_rmse=score["Similar players"]["RMSE"]
                    m1,m2,m3=st.columns(3)
                    m1.metric("Unseen players tested",f"{test_players:,}",f"from {total_players:,} total players")
                    m2.metric("ML model · typical error",f"{model_mae:.0f} points","MAE · lower is better")
                    m3.metric("Similar-player · typical error",f"{baseline_mae:.0f} points","MAE · lower is better")
                    metric_frame=pd.DataFrame({"Method":["ML model","Similar players"],
                                               "Mean absolute error (points)":[model_mae,baseline_mae],
                                               "Root mean squared error (points)":[model_rmse,baseline_rmse]})
                    st.markdown("**Same held-out players, same two-year records**")
                    st.dataframe(metric_frame.style.format({"Mean absolute error (points)":"{:.1f}","Root mean squared error (points)":"{:.1f}"}),use_container_width=True,hide_index=True)
                    if model_mae < baseline_mae:
                        st.success(f"In this held-out test, the ML model reduced typical error by {baseline_mae-model_mae:.0f} rating points compared with the similar-player baseline.")
                    else:
                        st.info(f"In this held-out test, similar players had lower typical error by {model_mae-baseline_mae:.0f} points. The ML model's RMSE was {model_rmse:.0f} vs {baseline_rmse:.0f}, so it made fewer very large errors overall." if model_rmse < baseline_rmse else f"In this held-out test, the similar-player method did better on both reported error measures. That is a useful result: a more complex model is not automatically better.")
                    st.caption("Evaluation holds out entire player IDs (25%, random seed 42), so one player's earlier records cannot appear in training while their later record is in the test set. Records use January-to-January two-year pairs only; November 2026 is not treated as a two-year interval.")
                    st.markdown("#### Try a local estimate")
                    f1,f2,f3,f4=st.columns(4)
                    with f1: input_age=st.number_input("Age now",min_value=5,max_value=90,value=18,key="forecast_age")
                    with f2: input_rating=st.number_input("FIDE rating now",min_value=1000,max_value=3000,value=1500,step=25,key="forecast_rating")
                    with f3: input_sex=st.selectbox("Sex in FIDE record",["M","F","Unknown"],key="forecast_sex")
                    with f4: input_games=st.number_input("Games listed in current snapshot",min_value=0,max_value=200,value=0,key="forecast_games")
                    prediction=pd.DataFrame([{"age":input_age,"rating":input_rating,"sex":input_sex,"games":input_games}])
                    predicted_change=float(forecast_model.predict(prediction)[0])
                    predicted_rating=int(round(input_rating+predicted_change))
                    all_train=transitions.copy()
                    all_train["age_band"]=(all_train["age"]//5).astype(int);all_train["rating_band"]=(all_train["rating"]//200).astype(int)
                    pair_median=all_train.groupby(["age_band","rating_band"])["rating_change"].median()
                    age_median=all_train.groupby("age_band")["rating_change"].median()
                    peer_delta=float(pair_median.get((int(input_age)//5,int(input_rating)//200),age_median.get(int(input_age)//5,all_train["rating_change"].median())))
                    peer_rating=int(round(input_rating+peer_delta))
                    p1,p2=st.columns(2)
                    p1.metric("Local-history model estimate",f"{predicted_rating:,}",f"{predicted_change:+.0f} points over two years")
                    p2.metric("Similar-player estimate",f"{peer_rating:,}",f"{peer_delta:+.0f} points over two years")
                    st.caption(f"Historical validation MAE is about {model_mae:.0f} points. Estimates summarize past Mongolian FIDE transitions; they are not a guarantee of an individual result. Data covers {', '.join(sorted(transitions['period'].unique()))}.")
                    zero_games_share=float(transitions["games"].eq(0).mean()*100)
                    st.caption(f"Data note: the games field is zero in {zero_games_share:.0f}% of the starting snapshots, so it carries limited information for many players. The model uses it as recorded and does not infer missing games.")
                    st.download_button("Download the holdout comparison",metric_frame.to_csv(index=False).encode(),"mongolia_rating_model_holdout.csv","text/csv")
        with tab_types:
            st.subheader("What kinds of rating trajectories appear in the local data?")
            st.write("K-means groups players by their annualized rating change and how much that change varies between January lists. The labels are added afterward by sorting clusters from slower to faster change.")
            if KMeans is None:
                st.error("Player clustering needs scikit-learn. Install the packages from requirements.txt and restart Streamlit.")
            else:
                with st.spinner("Grouping linked player histories…"):
                    paths=trajectory_clusters(str(DATA / "fide_mongolia_clean.csv"))
                if paths.empty or "Player type" not in paths:
                    st.warning("There are not enough multi-snapshot histories for clustering.")
                else:
                    counts=paths["Player type"].value_counts().reindex(["Slow / flat","Steady risers","Fast risers"],fill_value=0)
                    c1,c2,c3=st.columns(3)
                    c1.metric("Players with 3+ January snapshots",f"{len(paths):,}")
                    c2.metric("Largest group",str(counts.idxmax()),f"{counts.max():,} players")
                    c3.metric("Declining trajectories",f"{paths['Declining'].sum():,}",f"{paths['Declining'].mean()*100:.1f}% below −10 points/year")
                    chart=paths[["Player type","Annual rating change","Change volatility"]].rename(columns={"Player type":"Trajectory group"})
                    st.markdown("**Each dot is an anonymized player history**")
                    st.scatter_chart(chart,x="Annual rating change",y="Change volatility",color="Trajectory group",size=45)
                    summary=paths.groupby("Player type").agg(Players=("Player ID","size"),Median_annual_change=("Annual rating change","median"),Median_volatility=("Change volatility","median")).reindex(["Slow / flat","Steady risers","Fast risers"]).reset_index().rename(columns={"Player type":"Trajectory group","Median_annual_change":"Median rating points / year","Median_volatility":"Median change variation"})
                    st.dataframe(summary.style.format({"Median rating points / year":"{:.1f}","Median change variation":"{:.1f}"}),use_container_width=True,hide_index=True)
                    selected_type=st.selectbox("Inspect a group",["Slow / flat","Steady risers","Fast risers"],key="trajectory_filter")
                    detail=paths[paths["Player type"].eq(selected_type)].sort_values("Annual rating change",ascending=False)
                    st.dataframe(detail[["Player ID","Snapshots","Annual rating change","Change volatility","Declining"]].rename(columns={"Annual rating change":"Rating points / year","Change volatility":"Change variation"}),use_container_width=True,hide_index=True)
                    st.caption("The clustering uses January 2020, 2022, 2024, and 2026 snapshots, with actual elapsed years accounted for. It describes observed FIDE ratings, not playing strength in every game or a cause of improvement. People who disappear from later lists may be underrepresented; IDs are anonymized.")
        st.caption("Dataset: cleaned FIDE standard-rating lists included in this project. Players without birth years are excluded only from age comparisons.")


else:
    st.markdown("<div class='hero'><div class='eyebrow'>DATA SCIENCE PROJECT</div><h1>What this project asks.</h1><p>A chess coach is more useful when it shows a player what to do next—and when its data story has a clear local purpose.</p></div>", unsafe_allow_html=True)
    left,right=st.columns(2)
    with left:
        st.markdown("### Project question")
        st.write("Can Mongolian FIDE rating histories make useful two-year rating estimates, and how do those estimates compare with a simple method based on similar local players?")
        st.markdown("### Two kinds of analysis")
        st.write("**The local dataset directly powers Rating lab and Player types:** the app trains on Mongolian two-year rating changes, tests on held-out player IDs, compares its error with a similar-player baseline, and clusters local rating trajectories. In game review, age and rating are compared with local peers to suggest a starting puzzle level. Stockfish finds move suggestions from the uploaded PGN; FIDE data adds local context and a local player-history model, but does not contain chess moves.")
        st.markdown("### How to demonstrate it")
        st.write("1. Open Rating lab and explain that whole player IDs were held out from training.\n2. Compare MAE and RMSE for the model and similar-player baseline.\n3. Open Player types and explain the three local rating-history groups.\n4. Analyze a PGN to show how Stockfish move advice and Mongolian peer context have different roles.")
    with right:
        st.markdown("### Data cleaning and method")
        st.write("The included Jupyter notebook builds two-year January-to-January records and trajectory features. The rating model uses age, rating, sex, and listed games. Evaluation separates players by ID and compares the ML model with a five-year-age and 200-point-rating median-change baseline. Missing birth years are excluded from age comparisons.")
        st.markdown("### Limits")
        st.write("FIDE lists include rated players, not everyone who plays chess in Mongolia. The rating forecast is historical, and the games field is zero for many records. Clusters describe observed list histories, not causes. FIDE data does not include PGN games. Stockfish scores depend on engine depth, and a lower loss across uploaded games is a progress signal—not proof the app caused improvement. A stronger effectiveness study would follow many learners before and after practice using consistent settings.")
        report=load_csv("fide_cleaning_report.csv")
        if not report.empty:
            with st.expander("FIDE data cleaning report"):
                st.dataframe(report,use_container_width=True,hide_index=True)

st.markdown("<div style='margin-top:3rem;padding-top:1rem;border-top:1px solid #d8ded5;color:#55645d;font-size:.78rem'>CHESSLENS MONGOLIA · PGN COACHING · TACTICS PRACTICE · FIDE DATA</div>",unsafe_allow_html=True)
