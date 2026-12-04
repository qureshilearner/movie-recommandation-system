"""Cinematch - a single-file movie recommendation app.

Run:   pip install streamlit pandas scikit-learn nltk requests
       streamlit run app.py

Needs the TMDB 5000 files `movies.csv` and `credits.csv` next to this file (or in
./data/original/). If they are missing, the page lets you upload them.
Posters are optional: set TMDB_API_KEY (env var or Streamlit secrets) to enable them.

The recommender is your notebook's algorithm, unchanged: merge -> tags (overview +
genres + keywords + top-3 cast + director, spaces removed, lower-cased, Porter-stemmed)
-> CountVectorizer(5000, english stop words) -> cosine similarity.
"""
import difflib
import functools
import html
import json
import os
import re
import time
from pathlib import Path

import pandas as pd
import requests
import streamlit as st
from nltk.stem.porter import PorterStemmer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import nltk

for resource in ["stopwords", "punkt", "punkt_tab"]:
    nltk.download(resource, quiet=True)
    # try:
    #     nltk.data.find(
    #         f"corpora/{resource}" if resource == "stopwords"
    #         else f"tokenizers/{resource}"
    #     )
    # except LookupError:
    #     nltk.download(resource, quiet=True)

TOP_N = 10
DEFAULT_TITLE = "The Dark Knight Rises"
HERE = Path(__file__).resolve().parent

st.set_page_config(page_title="Cinematch - Movie Recommendations", page_icon="🎬", layout="wide")

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600;9..144,700&family=DM+Sans:wght@400;500;700&display=swap');
:root{--bg:#0d0c0b;--surface:#171513;--surface-2:#211e1a;--line:#2e2a25;--text:#f2ece3;--muted:#a39a8e;--accent:#e9b44c;--ink:#1a1305;
--display:'Fraunces',Georgia,'Times New Roman',serif;--body:'DM Sans',system-ui,-apple-system,'Segoe UI',Roboto,sans-serif}
html,body,.stApp,[data-testid="stAppViewContainer"]{background:var(--bg)!important;color:var(--text);font-family:var(--body)}
[data-testid="stHeader"]{background:transparent}[data-testid="stToolbar"],[data-testid="stDecoration"],footer{display:none!important}
.block-container{max-width:1180px;padding-top:1.4rem;padding-bottom:2rem}
.stApp :is(h1,h2,h3,h4),.stApp :is(h1,h2,h3,h4) span{font-family:var(--display)!important;letter-spacing:-.01em;font-weight:700!important}
p,li,label,span,div{font-family:var(--body)}a{color:var(--accent)!important}
.hero{position:relative;border-radius:24px;overflow:hidden;min-height:400px;margin-bottom:1.1rem;border:1px solid var(--line);
background:radial-gradient(1200px 420px at 85% -10%,#3a2a12 0%,transparent 60%),linear-gradient(135deg,#1c1813,#0d0c0b);background-size:cover;background-position:center 25%}
.hero::before{content:"";position:absolute;inset:0;background:linear-gradient(90deg,rgba(13,12,11,.97) 0%,rgba(13,12,11,.8) 46%,rgba(13,12,11,.25) 100%)}
.hero.no-bd::after{content:"";position:absolute;right:-80px;top:50%;width:480px;height:480px;transform:translateY(-50%);border-radius:50%;pointer-events:none;
background:radial-gradient(circle,rgba(233,180,76,.18) 0 7%,transparent 7.5% 20%,rgba(233,180,76,.14) 20.5% 22%,transparent 22.5% 38%,rgba(233,180,76,.10) 38.5% 39.8%,transparent 40% 58%,rgba(233,180,76,.07) 58.5% 59.5%,transparent 60%)}
.hero-inner{position:relative;z-index:1;padding:54px 52px;max-width:760px}
.brand{letter-spacing:.32em;font-size:.78rem;color:var(--accent);font-weight:700;margin-bottom:18px}
.hero h1{font-size:clamp(2.1rem,5vw,3.6rem);line-height:1.05;margin:0 0 16px}
.hero p{color:#d8d0c4;font-size:1.08rem;line-height:1.6;max-width:56ch;margin:0 0 26px}
.chips{display:flex;flex-wrap:wrap;gap:10px}.chip{padding:7px 14px;border:1px solid var(--line);border-radius:999px;background:rgba(23,21,19,.8);font-size:.86rem}
.st-key-controls{background:var(--surface);border:1px solid var(--line);border-radius:20px;padding:22px 24px 8px;margin-bottom:.6rem}
[data-baseweb="select"]>div,[data-baseweb="input"]>div{background:var(--surface-2)!important;border-color:var(--line)!important;border-radius:12px!important}
.section-title{font-family:var(--display);font-size:1.7rem;font-weight:700;margin:2rem 0 .2rem}.kicker{color:var(--muted);font-size:.92rem;margin:0 0 .9rem}
.mc-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(176px,1fr));gap:24px 18px;margin:.4rem 0 1rem}.mc{position:relative;min-width:0}
.mc-poster{position:relative;aspect-ratio:2/3;border-radius:14px;overflow:hidden;border:1px solid var(--line);background:var(--surface);transition:transform .22s,box-shadow .22s,border-color .22s}
.mc:hover .mc-poster{transform:translateY(-4px) scale(1.015);border-color:var(--accent);box-shadow:0 14px 34px rgba(0,0,0,.55)}
.mc-poster img{position:absolute;inset:0;width:100%;height:100%;object-fit:cover}
.mc-ph{position:absolute;inset:0;display:flex;flex-direction:column;align-items:center;justify-content:center;padding:16px;text-align:center;gap:10px}
.mc-ph .t{font-family:var(--display);font-weight:700;font-size:1.05rem;line-height:1.2;color:#f4e9d4}.mc-ph .n{font-size:.7rem;color:rgba(244,233,212,.55)}
.mc-ph .reel{width:38px;height:38px;border-radius:50%;border:3px solid rgba(233,180,76,.7);position:relative}
.mc-ph .reel::after{content:"";position:absolute;inset:9px;border-radius:50%;background:rgba(233,180,76,.7)}
.mc-badge{position:absolute;top:8px;left:8px;background:rgba(13,12,11,.82);color:var(--accent);font-weight:700;font-size:.78rem;padding:3px 8px;border-radius:999px;border:1px solid rgba(233,180,76,.35)}
.mc-rank{position:absolute;top:8px;right:8px;background:var(--accent);color:var(--ink);font-weight:700;font-size:.78rem;width:26px;height:26px;border-radius:50%;display:flex;align-items:center;justify-content:center}
.mc-over{position:absolute;inset:0;padding:14px;display:flex;align-items:flex-end;opacity:0;transition:opacity .22s;background:linear-gradient(0deg,rgba(13,12,11,.97) 15%,rgba(13,12,11,.55) 70%,rgba(13,12,11,0) 100%);font-size:.78rem;line-height:1.45;color:#e6dfd3}
.mc:hover .mc-over{opacity:1}.mc-over span{display:-webkit-box;-webkit-line-clamp:7;-webkit-box-orient:vertical;overflow:hidden}
.mc-title{margin-top:10px;font-weight:700;font-size:.95rem;line-height:1.25;display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden}
.mc-meta{color:var(--muted);font-size:.8rem;margin-top:3px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.mc-sim{margin-top:8px;height:5px;border-radius:4px;background:var(--surface-2);overflow:hidden}.mc-sim>i{display:block;height:100%;background:var(--accent);border-radius:4px}
.mc-simlabel{font-size:.72rem;color:var(--muted);margin-top:4px}
.panel{display:grid;grid-template-columns:170px 1fr;gap:26px;padding:22px;border-radius:20px;background:var(--surface);border:1px solid var(--line);margin:.5rem 0 1rem;align-items:start}
.panel h3{margin:0 0 6px!important;padding:0!important;font-size:1.7rem}.panel .sub{color:var(--muted);margin-bottom:12px;font-size:.95rem}.panel .ov{color:#d8d0c4;line-height:1.65;max-width:80ch;margin:10px 0 0}
.pill{display:inline-block;padding:4px 12px;margin:0 6px 6px 0;border-radius:999px;background:var(--surface-2);border:1px solid var(--line);font-size:.82rem}.pill b{color:var(--accent);margin-left:6px}
.steps{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:16px;margin:.6rem 0 1rem}
.step{background:var(--surface);border:1px solid var(--line);border-radius:18px;padding:20px 22px}
.step .num{width:30px;height:30px;border-radius:50%;background:var(--accent);color:var(--ink);font-weight:700;display:flex;align-items:center;justify-content:center;margin-bottom:12px}
.step h4{margin:0 0 6px;font-size:1.15rem}.step p{margin:0;color:#cfc7bb;font-size:.92rem;line-height:1.55}
.callout{border-left:3px solid var(--accent);background:var(--surface);padding:12px 16px;border-radius:0 12px 12px 0;color:#d8d0c4;font-size:.92rem}
.footer{margin-top:2.6rem;padding-top:1.1rem;border-top:1px solid var(--line);color:var(--muted);font-size:.82rem}
/* widgets must look right without a .streamlit/config.toml dark theme (any OS light/dark mode); selectors cover old (baseweb) and new (react-aria) Streamlit markup */
.stApp{color-scheme:dark}
[data-testid="stWidgetLabel"] *{color:var(--text)!important}[data-testid="stCaptionContainer"] *{color:var(--muted)!important}
[data-testid="stSelectbox"] [role="group"],[data-testid="stMultiSelect"] [role="group"],[data-baseweb="select"]>div{background:var(--surface-2)!important;border:1px solid var(--line)!important;border-radius:12px!important}
[data-testid="stSelectbox"] [data-testid="stWidgetLabel"],[data-testid="stMultiSelect"] [data-testid="stWidgetLabel"]{background:transparent!important}
[data-testid="stSelectbox"] :is(input,span,p,div),[data-testid="stMultiSelect"] :is(input,span,p,div){color:var(--text)!important}
[data-testid="stSelectbox"] svg,[data-testid="stMultiSelect"] svg{fill:var(--muted)!important;color:var(--muted)!important}
[data-testid="stSelectbox"] input::placeholder,[data-testid="stMultiSelect"] input::placeholder{color:var(--muted)!important;opacity:1}
[data-testid$="Dropdown"],[data-baseweb="popover"],[data-baseweb="popover"] ul{background:var(--surface-2)!important;border:1px solid var(--line);border-radius:12px}
[data-testid$="Dropdown"] *,[data-baseweb="popover"] *{color:var(--text)!important}
[data-testid$="Dropdown"] [role="option"],[data-baseweb="popover"] li{background:transparent!important}
[data-testid$="Dropdown"] [role="option"]:hover,[data-testid$="Dropdown"] [role="option"][data-focused="true"],[data-baseweb="popover"] li:hover{background:var(--line)!important}
[data-testid="stMultiSelect"],[data-testid="stSlider"]{filter:hue-rotate(55deg) saturate(1.1) brightness(1.25)}
[data-testid="stAlert"]{background:var(--surface)!important;border:1px solid var(--line);border-radius:14px}[data-testid="stAlert"] *{color:var(--text)!important}
[data-testid="stFileUploaderDropzone"]{background:var(--surface-2)!important;border:1px dashed var(--line)}[data-testid="stFileUploaderDropzone"] *{color:var(--text)!important}
[data-testid="stFileUploader"] button{background:var(--surface)!important;border:1px solid var(--line)!important}
@media(max-width:760px){.hero-inner{padding:34px 22px}.hero.no-bd::after{display:none}.panel{grid-template-columns:1fr}.panel .mc{max-width:170px}.mc-grid{grid-template-columns:repeat(2,1fr);gap:20px 14px}}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# =========================================================================== #
# 1. Data preparation  (your notebook's preprocessing, unchanged)
# =========================================================================== #
# _stem = functools.lru_cache(maxsize=None)(PorterStemmer().stem)  # same stemmer, memoised for speed
stp_words = set(stopwords.words('english'))

ps = PorterStemmer()

def stopwrds_stem(tag):
    wrd_lst = []
    tokens = word_tokenize(tag)
    for t in tokens:
        if t.isalpha() and t not in stp_words:
            wrd_lst.append(ps.stem(t))
    
    return ' '.join(wrd_lst)

def names(json_string):
    return [d["name"] for d in json.loads(json_string)]


def no_spaces(words):
    return [w.replace(" ", "") for w in words]


def build_table(movies: pd.DataFrame, credits: pd.DataFrame) -> pd.DataFrame:
    """Merge the two CSVs and build the stemmed `tags` text exactly like the notebook."""
    merged = pd.merge(movies, credits, left_on="id", right_on="movie_id")
    cols = ["movie_id", "title_x", "overview", "genres", "keywords", "cast", "crew"]
    extra = ["release_date", "vote_average", "vote_count", "runtime"]
    df = merged[cols + extra].dropna(subset=cols).reset_index(drop=True)

    genres = df["genres"].apply(names)
    cast = df["cast"].apply(names).apply(lambda n: n[:3])
    director = df["crew"].apply(lambda s: [d["name"] for d in json.loads(s) if d["job"] == "Director"])
    tags = (df["overview"].str.split().apply(no_spaces) + genres.apply(no_spaces) + df["keywords"].apply(names).apply(no_spaces)
            + cast.apply(no_spaces) + director.apply(no_spaces))
    tags = tags.apply(lambda w: " ".join(w).lower()).apply(stopwrds_stem)

    year = pd.to_datetime(df["release_date"], errors="coerce").dt.year.astype("Float64")
    return pd.DataFrame({
        "movie_id": df["movie_id"].astype(int), "title": df["title_x"], "tags": tags, "year": year,
        "genres": genres.apply("|".join), "cast_top3": cast.apply("|".join), "director": director.apply(", ".join),
        "overview": df["overview"], "vote_average": df["vote_average"], "vote_count": df["vote_count"], "runtime": df["runtime"],
    })


# =========================================================================== #
# 2. Recommender  (CountVectorizer + cosine similarity, ranking unchanged)
# =========================================================================== #
class Recommender:
    def __init__(self, table: pd.DataFrame):
        self.table = table
        # self.vectorizer = CountVectorizer(max_features=5000, stop_words="english")
        self.vectorizer = CountVectorizer(max_features=5000)
        self.matrix = self.vectorizer.fit_transform(table["tags"])

    def ranked(self, index: int) -> pd.DataFrame:
        """All other movies sorted by cosine similarity (the notebook's `recommend_movies` ranking)."""
        scores = cosine_similarity(self.matrix[index], self.matrix).ravel()
        order = sorted(enumerate(scores), reverse=True, key=lambda p: p[1])[1:]  # position 0 is the movie itself
        rows = self.table.iloc[[i for i, _ in order]].copy()
        rows["similarity"] = [float(s) for _, s in order]
        return rows

    def recommend(self, index: int, top_n=TOP_N, genres=(), years=None, keep_unknown_year=False) -> pd.DataFrame:
        """Top-N of the ranking, after optional genre (any-of) and release-year filters."""
        rows = self.ranked(index)
        if genres:
            wanted = set(genres)
            rows = rows[rows["genres"].apply(lambda s: bool(wanted & set(s.split("|"))))]
        if years:
            y = rows["year"].astype("float")
            rows = rows[y.between(*years) | (y.isna() & keep_unknown_year)]
        return rows.head(top_n)


@st.cache_resource(show_spinner="Preparing the recommendation engine (first run only)...")
def load_engine(_movies, _credits, data_key) -> Recommender:
    return Recommender(build_table(_movies, _credits))


# =========================================================================== #
# 3. Optional TMDB posters  (disabled unless an API key is configured)
# =========================================================================== #
def tmdb_credentials():
    key, token = os.getenv("TMDB_API_KEY"), os.getenv("TMDB_READ_ACCESS_TOKEN")
    try:
        key, token = key or st.secrets.get("TMDB_API_KEY"), token or st.secrets.get("TMDB_READ_ACCESS_TOKEN")
    except Exception:  # no secrets file
        pass
    return key, token


@st.cache_resource
def art_store() -> dict:
    return {"art": {}, "down_until": 0.0}


def fetch_art(rows: pd.DataFrame):
    """Fetch poster/backdrop paths for movies not yet seen. Never raises; skips quietly on any failure."""
    key, token = tmdb_credentials()
    store = art_store()
    if not (key or token) or time.time() < store["down_until"]:
        return
    for r in rows.itertuples():
        if r.movie_id in store["art"]:
            continue
        try:
            resp = requests.get(f"https://api.themoviedb.org/3/movie/{r.movie_id}", timeout=4,
                                params={} if token else {"api_key": key},
                                headers={"Authorization": f"Bearer {token}"} if token else {})
            if resp.status_code == 404:
                store["art"][r.movie_id] = None
                continue
            resp.raise_for_status()
            d = resp.json()
        except requests.RequestException:  # network / auth / rate limit: stop for 5 minutes (error text may contain the key, so it is never shown)
            store["down_until"] = time.time() + 300
            return
        # Validate: a poster is used only if title AND release year agree with the dataset.
        similar = difflib.SequenceMatcher(None, str(d.get("title", "")).lower(), r.title.lower()).ratio() >= 0.85
        y = str(d.get("release_date") or "")[:4]
        year_ok = pd.isna(r.year) or not y.isdigit() or abs(int(y) - int(r.year)) <= 1
        store["art"][r.movie_id] = d if (similar and year_ok) else None


def image(movie_id, kind="poster_path", size="w342"):
    d = art_store()["art"].get(int(movie_id))
    return f"https://image.tmdb.org/t/p/{size}{d[kind]}" if d and d.get(kind) else None


# =========================================================================== #
# 4. HTML pieces
# =========================================================================== #
esc = html.escape


def placeholder(title):
    hue = sum(map(ord, title)) * 7 % 360
    return (f'<div class="mc-ph" style="background:linear-gradient(160deg,hsl({hue} 32% 24%),hsl({hue} 38% 9%))">'
            f'<div class="reel"></div><div class="t">{esc(title)}</div><div class="n">Poster unavailable</div></div>')


def poster(title, url, badge="", overview="", rank=None):
    return (f'<div class="mc-poster">{placeholder(title)}' + (f'<img src="{esc(url)}" alt="" loading="lazy">' if url else "")
            + (f'<span class="mc-badge">{badge}</span>' if badge else "") + (f'<span class="mc-rank">{rank}</span>' if rank else "")
            + (f'<div class="mc-over"><span>{esc(overview)}</span></div>' if overview else "") + "</div>")


def rating(r):
    return f"&#9733; {r['vote_average']:.1f}" if pd.notna(r["vote_average"]) and r["vote_count"] > 0 else ""


def card(r, rank):
    pct = max(0.0, min(r["similarity"], 1.0)) * 100
    meta = ([str(int(r["year"]))] if pd.notna(r["year"]) else []) + [g for g in r["genres"].split("|") if g][:3]
    return ('<div class="mc">' + poster(r["title"], image(r["movie_id"]), rating(r), r["overview"], rank)
            + f'<div class="mc-title">{esc(r["title"])}</div><div class="mc-meta">{" &middot; ".join(map(esc, meta))}</div>'
            + f'<div class="mc-sim"><i style="width:{pct:.0f}%"></i></div><div class="mc-simlabel">Similarity {pct:.0f}%</div></div>')


def panel(r):
    bits = ([str(int(r["year"]))] if pd.notna(r["year"]) else []) + ([f"{int(r['runtime'])} min"] if pd.notna(r["runtime"]) and r["runtime"] > 0 else [])
    if r["director"]:
        bits.append("Directed by " + esc(r["director"]))
    if r["cast_top3"]:
        bits.append("Starring " + esc(", ".join(r["cast_top3"].split("|"))))
    pills = "".join(f'<span class="pill">{esc(g)}</span>' for g in r["genres"].split("|") if g)
    rate = f'<span class="pill">{rating(r)}<b>{int(r["vote_count"]):,} votes</b></span>' if rating(r) else ""
    return ('<div class="panel"><div class="mc">' + poster(r["title"], image(r["movie_id"])) + "</div>"
            f'<div><h3>{esc(r["title"])}</h3><div class="sub">{" &middot; ".join(bits)}</div><div>{rate}{pills}</div><p class="ov">{esc(r["overview"])}</p></div></div>')


def hero(n_movies, backdrop=None):
    style = f" style=\"background-image:url('{esc(backdrop)}')\"" if backdrop else ""
    return (f'<div class="hero{"" if backdrop else " no-bd"}"{style}><div class="hero-inner"><div class="brand">CINEMATCH</div>'
            f"<h1>Find the film you'll love next.</h1><p>Pick a movie you enjoyed and Cinematch surfaces the {TOP_N} most similar films from "
            f"{n_movies:,} titles, using a content-based machine-learning model on plot, genres, keywords, cast and director.</p>"
            f'<div class="chips"><span class="chip">{n_movies:,} films</span><span class="chip">Cosine similarity</span><span class="chip">No account needed</span></div></div></div>')


STEPS = ('<div class="steps">'
         '<div class="step"><div class="num">1</div><h4>Describe</h4><p>Each film becomes one text profile: plot overview, genres, keywords, top-3 cast and the director.</p></div>'
         '<div class="step"><div class="num">2</div><h4>Vectorise</h4><p>Words are stemmed and counted over a 5,000-term vocabulary (bag of words).</p></div>'
         '<div class="step"><div class="num">3</div><h4>Compare</h4><p>Cosine similarity ranks every other film by how much its profile overlaps. The closest matches that fit your filters are shown.</p></div></div>')
FOOTER = ('<div class="footer">Movie data: TMDB 5000 Movie Dataset. This product uses the TMDB API but is not endorsed or certified by '
          '<a href="https://www.themoviedb.org/" target="_blank">TMDB</a>.</div>')


# =========================================================================== #
# 5. Page
# =========================================================================== #
def find_csvs():
    for folder in (HERE, HERE / "data" / "original", Path.cwd()):
        if (folder / "movies.csv").exists() and (folder / "credits.csv").exists():
            return pd.read_csv(folder / "movies.csv"), pd.read_csv(folder / "credits.csv"), str(folder)
    return None


found = find_csvs()
if found is None:  # no data next to app.py: let the user upload it
    st.markdown(hero(4800), unsafe_allow_html=True)
    st.info("Put `movies.csv` and `credits.csv` (TMDB 5000 Movie Dataset) next to `app.py`, or upload them here.")
    up_movies = st.file_uploader("movies.csv", type="csv")
    up_credits = st.file_uploader("credits.csv", type="csv")
    if not (up_movies and up_credits):
        st.stop()
    found = (pd.read_csv(up_movies), pd.read_csv(up_credits), f"upload-{up_movies.size}-{up_credits.size}")

engine = load_engine(found[0], found[1], found[2])
movies = engine.table

labels = {(f"{t} ({int(y)})" if pd.notna(y) else t): i for i, (t, y) in enumerate(zip(movies["title"], movies["year"]))}
sorted_labels = sorted(labels, key=str.lower)
default_label = next((l for l in sorted_labels if l.startswith(DEFAULT_TITLE)), sorted_labels[0])
genre_options = sorted({g for s in movies["genres"] for g in s.split("|") if g})
year_min, year_max = int(movies["year"].min()), int(movies["year"].max())

ss = st.session_state
choice, genres, years = ss.get("movie", default_label), ss.get("genres", []), ss.get("years", (year_min, year_max))
selected_index = labels.get(choice)
selected = recs = None
if selected_index is not None:
    selected = movies.iloc[selected_index]
    recs = engine.recommend(selected_index, TOP_N, genres, years, keep_unknown_year=(tuple(years) == (year_min, year_max)))
    with st.spinner("Fetching posters from TMDB..."):
        fetch_art(pd.concat([selected.to_frame().T.astype({"movie_id": int}), recs]))

st.markdown(hero(len(movies), image(selected["movie_id"], "backdrop_path", "w1280") if selected is not None else None), unsafe_allow_html=True)

with st.container(key="controls"):
    st.selectbox("Choose a movie you like", sorted_labels, index=sorted_labels.index(default_label), key="movie",
                 placeholder="Type to search movies...")
    c1, c2 = st.columns(2)
    c1.multiselect("Genres (any of)", genre_options, key="genres", placeholder="Any genre")
    c2.slider("Release year", year_min, year_max, (year_min, year_max), key="years")

if selected is None:
    st.markdown('<div class="callout">Choose a movie above to see similar films.</div>', unsafe_allow_html=True)
else:
    st.markdown('<div class="section-title">Because you picked</div>', unsafe_allow_html=True)
    st.markdown(panel(selected), unsafe_allow_html=True)
    st.markdown(f'<div class="section-title">Top {TOP_N} similar movies</div>', unsafe_allow_html=True)
    if recs.empty:
        st.info("None of the closest matches fit these filters. Try more genres or a wider year range.")
    else:
        note = "Ranked by similarity." + (f" Only {len(recs)} films fit your filters." if len(recs) < TOP_N else "")
        st.markdown(f'<div class="kicker">{note} Hover a poster for the plot.</div>', unsafe_allow_html=True)
        st.markdown('<div class="mc-grid">' + "".join(card(r, n) for n, (_, r) in enumerate(recs.iterrows(), 1)) + "</div>", unsafe_allow_html=True)

st.markdown('<div class="section-title">How the recommendations work</div>' + STEPS, unsafe_allow_html=True)
st.caption("Content-based filtering: it compares what films are about, not what people rated, so it needs no user history and can "
           "occasionally match on incidental word overlap.")
st.markdown(FOOTER, unsafe_allow_html=True)