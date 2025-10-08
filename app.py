import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
import requests
import streamlit as st

RAPIDAPI_KEY  = st.secrets["key"]
# This is located at https://rapidapi.com/alexanderxbx/api/maps-data/

feature_labels = {
    "review_id": "Review ID",
    "review_rate": "Star Rating (1–5)",
    "token_count": "Word Count",
    "diverse_word_ratio": "Vocabulary Diversity",
    "superlative_ratio": "Superlative Density",
    "exclamation_ratio": "Exclamation Density",
    "caps_ratio": "ALL-CAPS Density",
    "positive_sentiment_count": "Positive Word Count",
    "negative_sentiment_count": "Negative Word Count",
    "sentiment_polarity": "Text Polarity (−1..1)",
    "review_polarity": "Rating Polarity (−1..1)",
    "mismatch_sent_star": "Text Sentiment ↔ Rating Mismatch",
    "total_matching_text": "# Phrases Found In Other Reviews",
    "duplicate_text_score": "Duplicate Text Score",
    "user_activity_measure": "Reviewer Activity Score",
    "fake_prob_heuristic": "Heuristic Fake Probability",
    "inverse_diverse_word_ratio": "Inverse Diversity",
    "len_measure": "Short-Text Score",
    "fake_prob_unsup": "IForest Raw Percentile",
    "fake_prob_calibrated": "IForest Calibrated Probability",
    "is_outlier_iforest": "IForest Outlier?",
    "translation_en": "Review Text",
    "review_link": "Review Link",
    "tokenized_text": "Tokens",
    "formatted_text": "Normalized Text",
    "pos_phrase_count": "Positive Phrase Count",
    "neg_phrase_count": "Negative Phrase Count",
    "pos_total":"Positive Word Count",
    "neg_total":"Negative Word Count"
}

weight_labels = {
    "len_measure": "Short-Text Score Weight",
    "inverse_diverse_word_ratio": "Inverse Diversity Weight",
    "superlative_ratio": "Superlative Density Weight",
    "exclamation_ratio": "Exclamation Density Weight",
    "caps_ratio": "ALL-CAPS Density Weight",
    "mismatch_sent_star": "Text Sentiment ↔ Rating Mismatch Weight",
    "duplicate_text_score": "Duplicate Text Score Weight",
    "user_activity_measure": "Reviewer Activity Weight",
}

def build_column_config(present_cols):
    cfg = {}
    progress_cols = {
        "diverse_word_ratio","superlative_ratio","exclamation_ratio","caps_ratio",
        "sentiment_polarity","review_polarity","mismatch_sent_star",
        "duplicate_text_score","user_activity_measure","fake_prob_heuristic",
        "inverse_diverse_word_ratio","len_measure","fake_prob_unsup","fake_prob_calibrated"
    }
    for c in present_cols:
        label = feature_labels.get(c, c)
        if c == "review_link":
            cfg[c] = st.column_config.LinkColumn(label, display_text="Open")
        elif c in progress_cols:
            cfg[c] = st.column_config.ProgressColumn(
                label, min_value=0.0, max_value=1.0, format="%.3f"
            )
        elif c in {"token_count","dup_group_size","pos_total","neg_total"}:
            cfg[c] = st.column_config.NumberColumn(label=label, format="%d")
        elif c == "is_outlier_iforest":
            cfg[c] = st.column_config.CheckboxColumn(label=label)
        else:
            cfg[c] = st.column_config.TextColumn(label=label)
    return cfg

st.set_page_config(page_title="Google Business Review Analyzer", layout="wide")


@st.cache_data(ttl=6000)
def search_businesses(query, limit, country, lang, offset):
    if not query or len(query.strip()) < 3:
        return []
    url = f"https://maps-data.p.rapidapi.com/searchmaps.php"
    headers = {"x-rapidapi-key": RAPIDAPI_KEY, "x-rapidapi-host": "maps-data.p.rapidapi.com"}
    params  = {"query": query.strip(), "limit": str(limit), "country": country, "lang": lang, "offset": str(offset)}
    r = requests.get(url, headers=headers, params=params, timeout=20)
    r.raise_for_status()
    data = (r.json() or {}).get("data", []) or []

    def _extract_photo_src(photos):
        if not photos:
            return None
        first = photos[0]
        url = None
        if isinstance(first, str):
            url = first
        elif isinstance(first, dict):
            url = first.get("src") or first.get("url") or first.get("photo_url") or first.get("image") or first.get("link")
        if isinstance(url, str) and url.startswith("//"):
            url = "https:" + url
        return url if isinstance(url, str) and url.startswith(("http://", "https://")) else None

    out = []
    for item in data:
        name = item.get("name") or "(No Name)"
        address = item.get("full_address")
        photo_url = _extract_photo_src(item.get("photos") or [])
        out.append({
            "label": address if address else name,
            "business_id": item.get("business_id"),
            "photo": photo_url,
            "raw": item
        })

    return out

@st.cache_data(ttl=6000)
def fetch_reviews_newest_paginated(business_id, pages, per_page, country, lang):

    base_url = f"https://maps-data.p.rapidapi.com/reviews.php"
    headers = {"x-rapidapi-key": RAPIDAPI_KEY, "x-rapidapi-host":"maps-data.p.rapidapi.com"}

    all_frames = []
    cursor = None

    for _ in range(pages):
        params = {
            "business_id": business_id,
            "country": country,
            "lang": lang,
            "limit": str(per_page),
            "sort": "Newest"
        }
        if cursor:
            params["cursor"] = cursor

        resp = requests.get(base_url, headers=headers, params=params, timeout=30)
        resp.raise_for_status()
        js = resp.json() or {}
        data = (js.get("data") or {})
        reviews = data.get("reviews", []) or []
        if not reviews:
            break

        df = pd.DataFrame(reviews)
        all_frames.append(df)

        next_cursor = data.get("next_cursor") or data.get("cursor")
        if not next_cursor and "review_cursor" in df.columns and not df["review_cursor"].isna().all():
            next_cursor = df["review_cursor"].iloc[-1]
        cursor = next_cursor
        if not cursor:
            break

    if not all_frames:
        return pd.DataFrame()

    stacked = pd.concat(all_frames, ignore_index=True)
    stacked["_richness"] = stacked.notna().sum(axis=1)
    stacked = stacked.sort_values(["review_link", "_richness"], ascending=[True, False])
    reviews_df = stacked.drop_duplicates(subset=["review_link"], keep="first").drop(columns=["_richness"])
    reviews_df["review_key"] = reviews_df["review_link"]
    reviews_df["translation_en"] = reviews_df["review_text"]

    return reviews_df

default_superlatives = {
    "amazing","incredible","excellent","outstanding","fantastic","awesome","perfect",
    "phenomenal","exceptional","superb","stellar","marvelous","fabulous","terrific",
    "breathtaking","mindblowing","mind-blowing","unbelievable","flawless","immaculate",
    "sublime","spectacular","extraordinary","remarkable","unmatched","unparalleled",
    "ultimate","legendary","iconic","worldclass","world-class","topnotch","top-notch",
    "five-star","5-star","best","musttry","must-try","goated","epic","nextlevel","next-level",
    "worst","horrible","terrible","awful","atrocious","abysmal","pathetic","appalling",
    "disgusting","inedible","scam","fraud","fake","authentic","genuine","real-deal","realdeal",
    "premium","elite"
}

default_pos_words = {
    "delicious","tasty","flavorful","savory","umami","aromatic","fragrant","fresh","warm","hot",
    "crispy","crunchy","tender","juicy","succulent","moist","buttery","creamy","silky","smooth",
    "rich","balanced","wellseasoned","well-seasoned","spiced","perfectlycooked","perfectly-cooked",
    "allday","all-day","hearty","comforting","satisfying","addictive","yummy",
    "homemade","housemade","house-made","handmade","hand-crafted","artisan","authentic",
    "friendly","attentive","courteous","polite","professional","welcoming","helpful","prompt",
    "efficient","accommodating","knowledgeable","clean","spotless","cozy","comfortable","charming",
    "pleasant","relaxing","vibrant","lively","affordable","reasonable","fair","worthwhile","generous",
    "big","hefty","greatvalue","value","refreshing","strong","wellmade","well-made","balancedcocktail",
    "balanced-drink","recommend","highlyrecommend","willreturn","definitelyreturn","go-to","favorite","favorites",
    "great","good","nice","love","loved","like","liked","amazing",
    "incredible","excellent","outstanding","fantastic","awesome","perfect","phenomenal","exceptional",
    "superb","stellar","marvelous","fabulous","terrific","breathtaking","mindblowing","mind-blowing",
    "unbelievable","flawless","immaculate","sublime","spectacular","extraordinary","remarkable",
    "unmatched","unparalleled","ultimate","legendary","iconic","worldclass","world-class",
    "topnotch","top-notch","five-star","5-star","best","musttry","must-try","goated","epic",
    "nextlevel","next-level","genuine","real-deal","realdeal","premium","elite"
}

default_neg_words = {
    "bland","tasteless","flavorless","underseasoned","oversalted","overseasoned",
    "overcooked","burnt","charred","dry","rubbery","tough","chewy","stringy",
    "undercooked","raw","cold","lukewarm","soggy","stale","sour","watery","greasy","oily",
    "gritty","grainy","mushy","slimy","inedible","gross","nasty","rude","unfriendly",
    "unprofessional","dismissive","condescending","hostile","inattentive","slow","ignored",
    "neglectful","unavailable","pushy","argumentative","dirty","filthy","unsanitary","sticky",
    "smelly","noisy","loud","crowded","cramped","chaotic","overpriced","expensive","ripoff",
    "rip-off","scammy","stingy","tiny","smallportions","wrongorder","missing","late","coldfood",
    "cold-dish","hair","bug","roach","mold","foodpoisoning","refund","neveragain","avoid",
    "dorecommendnot","donotrecommend","waste","wasteofmoney","regret","terrible","horrible","worst",
    "awful","atrocious","abysmal","pathetic","appalling","disgusting","inedible","scam","fraud","fake"
}

default_superlative_phrases = {
    "best ever","best in town","out of this world","to die for","next level",
    "top notch","world class","five star","highly recommend","must try","hidden gem"
}
default_pos_phrases = {
    "would recommend","will be back","go to spot","great value","on point","spot on",
    "perfectly cooked","made from scratch","made in house","cooked to perfection"
}
default_neg_phrases = {
    "do not recommend","never again","waste of money","not worth it","avoid at all costs",
    "cold when it arrived","hair in my food","made me sick","food poisoning","over an hour wait",
    "server was rude","manager was rude"
}

superlatives        = set(st.session_state.get("superlatives",        default_superlatives))
pos_words           = set(st.session_state.get("pos_words",           default_pos_words))
neg_words           = set(st.session_state.get("neg_words",           default_neg_words))
superlative_phrases = set(st.session_state.get("superlative_phrases", default_superlative_phrases))
pos_phrases         = set(st.session_state.get("pos_phrases",         default_pos_phrases))
neg_phrases         = set(st.session_state.get("neg_phrases",         default_neg_phrases))


def word_count(df):
    input_df = df.copy()
    input_df['formatted_text'] = input_df['translation_en'].astype(str).str.lower().str.replace(r"[\u2010\u2011\u2012\u2013\u2014\u2015\u2212]", "-", regex=True).str.replace(r"[^a-z0-9\s\-]", " ", regex=True).str.replace(r"\s+", " ", regex=True).str.strip()
    input_df['tokenized_text'] = input_df['formatted_text'].apply(lambda text: [t for t in text.split() if t])
    input_df['token_count'] = input_df['tokenized_text'].apply(len)
    return input_df[['review_id', 'tokenized_text','token_count', 'formatted_text']]

def diverse_measure(df):
    input_df = df.copy()
    input_df['diverse_word_ratio'] = input_df['tokenized_text'].apply(lambda text: len(set(text)) / max(len(text), 1))
    return input_df[['review_id', 'diverse_word_ratio' ]]

def superlative_measure(df, superlative_list, superlative_phrase_list):
    input_df = df.copy()
    input_df['superlative_word_count'] = input_df['tokenized_text'].apply(lambda text: sum(1 for w in text if w in superlative_list))
    input_df['superlative_phrase_count'] = input_df['formatted_text'].apply(lambda text: sum(1 for p in superlative_phrase_list if p in text))
    input_df['superlative_ratio'] = ( input_df['superlative_phrase_count'] + input_df['superlative_word_count'] ) / input_df['token_count'].clip(lower=1)
    return input_df[['review_id', 'superlative_ratio' ]]

def exclamation_measure(df):
    input_df = df.copy()
    input_df['exclamation_point_count'] = input_df['translation_en'].astype(str).apply(lambda text: text.count('!'))
    input_df['exclamation_ratio'] = input_df['exclamation_point_count'] / input_df['token_count'].clip(lower=1)
    return input_df[['review_id', 'exclamation_ratio' ]]

def capital_letters_measure(df):
    input_df = df.copy()
    input_df['capital_letter_count'] = input_df['translation_en'].astype(str).apply(lambda text: sum(1 for ch in str(text) if ch.isupper()))
    input_df['caps_ratio'] = input_df['capital_letter_count'] / input_df['token_count'].clip(lower=1)
    return input_df[['review_id', 'caps_ratio' ]]

def mismatch_sentiment_star_rating(df, positive_list, negative_list, pos_phrases_set, neg_phrases_set):
    inp = df.copy()
    inp['positive_sentiment_count'] = inp['tokenized_text'].apply(lambda toks: sum(1 for w in toks if (w in positive_list)))
    inp['negative_sentiment_count'] = inp['tokenized_text'].apply(lambda toks: sum(1 for w in toks if (w in negative_list)))
    inp['pos_phrase_count'] = inp['formatted_text'].apply(lambda s: sum(1 for p in pos_phrases_set if s in p))
    inp['neg_phrase_count'] = inp['formatted_text'].apply(lambda s: sum(1 for p in neg_phrases_set if s in p))
    inp['pos_total'] = inp['positive_sentiment_count'] + inp['pos_phrase_count']
    inp['neg_total'] = inp['negative_sentiment_count'] + inp['neg_phrase_count']
    denom = (inp['pos_total'] + inp['neg_total']).replace(0, 1)
    inp['sentiment_polarity'] = (inp['pos_total'] - inp['neg_total']) / denom
    inp['review_polarity'] = pd.to_numeric(inp['review_rate'], errors="coerce").apply(lambda x: (x - 3) / 2.0 if pd.notna(x) else 0.0)
    inp['mismatch_sent_star'] = (inp['sentiment_polarity'] - inp['review_polarity']).abs().clip(0, 1)
    return inp[['review_id', 'pos_total', 'neg_total', 'pos_phrase_count', 'neg_phrase_count', 'sentiment_polarity', 'review_polarity', 'mismatch_sent_star']]

def duplicate_text(df, superlatives_set, pos_phrases_set, neg_phrases_set):
    input_df = df.copy()
    all_phrases = superlatives_set | pos_phrases_set | neg_phrases_set
    input_df['total_matching_text'] = 0
    for i in all_phrases:
        input_df['phrase_in_text'] = input_df['formatted_text'].apply(lambda x: 1 if i in x else 0)
        if input_df['phrase_in_text'].sum() > 1:
            input_df['total_matching_text'] += input_df['phrase_in_text']
        input_df['phrase_in_text'] = 0
    input_df['duplicate_text_score'] = input_df['total_matching_text'].clip(0, 1)
    return input_df[['review_id', 'total_matching_text', 'duplicate_text_score']]

def user_measures(df):
    p_low=5
    p_high=95
    small_count_overrides=((1, 1.0), (3, 0.9))
    input_df = df.copy()
    input_df['user_total_reviews'] = pd.to_numeric(input_df.get('user_total_reviews', 1), errors="coerce").fillna(1)
    input_df['user_total_reviews_log'] = np.log1p(input_df['user_total_reviews'].astype(float))
    x = input_df['user_total_reviews_log'].values
    lo = np.percentile(x, p_low); hi = np.percentile(x, p_high)
    input_df['user_activity_scaled'] = (input_df['user_total_reviews_log'] - lo) / max(hi - lo, 1e-9)
    input_df['user_activity_scaled'] = input_df['user_activity_scaled'].clip(0, 1)
    input_df['user_activity_measure'] = 1.0 - input_df['user_activity_scaled']
    for thr, score in sorted(small_count_overrides, key=lambda t: t[0]):
        idx = input_df['user_total_reviews'].astype(float) <= thr
        input_df.loc[idx, 'user_activity_measure'] = np.maximum(input_df.loc[idx, 'user_activity_measure'], score)
    return input_df[['review_id', 'user_activity_measure']]

def calculate_fake_prob_heuristic(df, weights):
    input_df = df.copy()
    input_df['len_measure'] = 1 - np.clip(input_df['token_count'] / 80, 0, 1)
    input_df['inverse_diverse_word_ratio'] = 1 - input_df['diverse_word_ratio']
    w = sum(weights.values()) if sum(weights.values()) != 0 else 1.0
    input_df['fake_prob_heuristic'] = sum(input_df[k] * w for k, w in weights.items()) / w
    return input_df[['review_id', 'fake_prob_heuristic', 'inverse_diverse_word_ratio', 'len_measure']]

def add_isoforest_fake_prob(df, contamination):
    feats = ['len_measure','diverse_word_ratio','superlative_ratio','exclamation_ratio','caps_ratio','mismatch_sent_star','duplicate_text_score','user_activity_measure']
    X = df[feats].to_numpy(dtype=float)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    iso = IsolationForest(n_estimators=150, contamination=contamination, random_state=42, n_jobs=-1)
    iso.fit(X)
    raw_anom = -iso.score_samples(X)
    out = df.copy()
    out['fake_prob_unsup'] = pd.Series(raw_anom, index=df.index).rank(pct=True)
    t   = np.quantile(raw_anom, 1.0 - contamination)
    cap = np.quantile(raw_anom, 0.995)
    denom = max(cap - t, 1e-9)
    out['fake_prob_calibrated'] = np.clip((raw_anom - t) / denom, 0.0, 1.0)
    yhat = iso.predict(X)
    out['is_outlier_iforest'] = (yhat == -1).astype(int)
    return out[['review_id', 'fake_prob_unsup', 'fake_prob_calibrated', 'is_outlier_iforest']]

st.sidebar.header("Controls")
contamination = st.sidebar.slider("Isolation Forest Contamination (Assumed Anomaly Rate)", 0.01, 0.50, 0.25, 0.01)
heur_thresh = st.sidebar.slider("Heuristic 'high' threshold (flag if ≥ this value)", 0.20, 0.99, 0.50, 0.01)
st.sidebar.subheader("Heuristic Weights")
default_weights = {
    "len_measure": 0.12, "inverse_diverse_word_ratio": 0.10, "superlative_ratio": 0.12,
    "exclamation_ratio": 0.07, "caps_ratio": 0.07, "mismatch_sent_star": 0.23,
    "duplicate_text_score": 0.16, "user_activity_measure": 0.13,
}
weights = {
    k: st.sidebar.slider(weight_labels.get(k, k), 0.0, 0.5, float(v), 0.01)
    for k, v in default_weights.items()
}

st.title("Google Business Review Analyzer")

defaults = {
    "search_clicks": 0, "last_search_click": -1, "search_results": [],
    "pending_business_id": None, "selected_business_id": None,
    "reviews_clicks": 0, "last_reviews_clicks": -1,
    "last_loaded_business_id": None, "reviews_raw": pd.DataFrame(),
}

for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

st.markdown("**Search a Business (Name + City)**")
col_q, col_btn = st.columns([4, 1])

def do_search():
    st.session_state.search_clicks += 1
    st.session_state.reviews_raw = pd.DataFrame()
    st.session_state.selected_business_id = None
    st.session_state.last_loaded_business_id = None
    st.session_state.last_reviews_clicks = -1
    st.session_state.reviews_clicks = 0
    st.session_state.show_photo = True

with col_q:
    query = st.text_input(
        "Search a Business (Name + City)",
        placeholder="e.g., Casa Garcias Kyle",
        label_visibility="collapsed",
        key="query_text",
        on_change=do_search, 
    )

with col_btn:
    st.button("Search", use_container_width=True, on_click=do_search)

if st.session_state.search_clicks != st.session_state.last_search_click:
    if query and len(query.strip()) >= 3:
        try:
            st.session_state.search_results = search_businesses(query, 20, "us", "en", 0)
            if not st.session_state.search_results:
                st.info("No results found. Try a different query.")
        except requests.HTTPError as e:
            st.warning(f"Search error: {e}")
            st.session_state.search_results = []
    else:
        st.info("Enter at least 3 characters, then click Search.")
        st.session_state.search_results = []
    st.session_state.last_search_click = st.session_state.search_clicks
    st.session_state.pending_business_id = None


results = [r for r in st.session_state.search_results if r.get("business_id")]
ids = [r["business_id"] for r in results]
label_map = {r["business_id"]: r["label"] for r in results}

col_pick, col_preview = st.columns([2, 1])
with col_pick:
    if ids:
        selected_id = st.selectbox(
            "Pick a place (from last search)",
            options=ids,
            index=0,
            key="place_business_id",
            format_func=lambda bid: label_map.get(bid, bid),
        )
    else:
        st.selectbox(
            "Pick a place (from last search)",
            options=["— no results —"],
            index=0,
            key="place_business_id_disabled",
            disabled=True,
        )
        selected_id = None

st.session_state.pending_business_id = selected_id if ids else None

with col_preview:
    photo_slot = st.empty()
    photo = None
    if st.session_state.search_results:
        first_item = st.session_state.search_results[0]
        photo = first_item.get("photo")
        if isinstance(photo, str) and photo.startswith("//"):
            photo = "https:" + photo
    if photo:
        photo_slot.image(photo, use_container_width=True)
    else:
        st.caption("No photo available for the first result")

col_load = st.columns([1])
with col_load[0]:
    if st.button("Load newest 100 reviews", type="primary", use_container_width=True):
        if st.session_state.pending_business_id:
            if st.session_state.pending_business_id != st.session_state.selected_business_id:
                st.session_state.reviews_raw = pd.DataFrame()
            st.session_state.selected_business_id = st.session_state.pending_business_id
            st.session_state.reviews_clicks += 1
        else:
            st.warning("Pick a place or paste a business_id first.")


business_id = st.session_state.selected_business_id

if business_id and (
    st.session_state.reviews_clicks != st.session_state.last_reviews_clicks
    or st.session_state.last_loaded_business_id != business_id
):
    with st.spinner("Fetching newest reviews (up to 100)..."):
        try:
            st.session_state.reviews_raw = fetch_reviews_newest_paginated(business_id, 5, 20, "us", "en")
            st.session_state.last_reviews_clicks = st.session_state.reviews_clicks
            st.session_state.last_loaded_business_id = business_id
        except requests.RequestException as e:
            st.error(f"Reviews fetch failed: {e}")
            st.stop()

if isinstance(st.session_state.reviews_raw, pd.DataFrame) and not st.session_state.reviews_raw.empty:
    base_df = st.session_state.reviews_raw.copy()

    valid_mask = base_df["review_text"].notna() & (base_df["review_text"].astype(str).str.strip().str.replace(r"[^A-Za-z0-9]", "", regex=True) != "")
    df_valid = base_df.loc[valid_mask].copy()

    if not df_valid.empty:
        base = word_count(df_valid)
        dfv = df_valid.merge(base, on='review_id', how='left')
        dfv = (dfv
            .merge(diverse_measure(dfv), on='review_id', how='left')
            .merge(superlative_measure(dfv, superlatives, superlative_phrases), on='review_id', how='left')
            .merge(exclamation_measure(dfv), on='review_id', how='left')
            .merge(capital_letters_measure(dfv), on='review_id', how='left')
            .merge(mismatch_sentiment_star_rating(dfv, pos_words, neg_words, pos_phrases, neg_phrases), on='review_id', how='left')
            .merge(duplicate_text(dfv, superlative_phrases, pos_phrases, neg_phrases), on='review_id', how='left')
            .merge(user_measures(dfv), on='review_id', how='left')
        )
        dfv = dfv.merge(calculate_fake_prob_heuristic(dfv, weights), on='review_id', how='left')
        iso_feats = add_isoforest_fake_prob(dfv, contamination)
        dfv = dfv.merge(iso_feats, on='review_id', how='left')

        feature_cols = [
            'review_id','tokenized_text','token_count','formatted_text','diverse_word_ratio',
            'superlative_ratio','exclamation_ratio','caps_ratio','pos_total',
            'neg_total','sentiment_polarity','review_polarity','mismatch_sent_star',
            'total_matching_text','duplicate_text_score','user_activity_measure',
            'fake_prob_heuristic','inverse_diverse_word_ratio','len_measure',
            'fake_prob_unsup','fake_prob_calibrated','is_outlier_iforest'
        ]
        merge_cols = [c for c in feature_cols if c in dfv.columns]
        test_reviews_df = base_df.merge(dfv[merge_cols], on='review_id', how='left')
    else:
        test_reviews_df = base_df.copy()

    n = len(test_reviews_df)
    avg_heur = float(test_reviews_df['fake_prob_heuristic'].mean(skipna=True)) if 'fake_prob_heuristic' in test_reviews_df else float('nan')
    high_mask = (test_reviews_df.get('fake_prob_heuristic', pd.Series(index=test_reviews_df.index)) >= heur_thresh)
    both_mask = high_mask & (test_reviews_df.get('is_outlier_iforest', pd.Series(index=test_reviews_df.index)) == 1)

    m1, m2, m3 = st.columns(3)
    m1.metric("Reviews Analyzed", n)
    m2.metric("Avg Heuristic Fake Probability", f"{avg_heur:.3f}" if pd.notna(avg_heur) else "—")
    m3.metric("Flagged by Both (IF Outlier ∧ Heuristic High)", int(both_mask.fillna(False).sum()))

    st.markdown("---")
    st.subheader("Doubly-flagged reviews")
    show_cols = [
        "review_id","review_rate","fake_prob_heuristic","fake_prob_calibrated",
        "is_outlier_iforest","total_matching_text","len_measure","diverse_word_ratio",
        "superlative_ratio","exclamation_ratio","caps_ratio", "pos_total", "neg_total",
        "mismatch_sent_star","translation_en", "review_link"
    ]
    present = [c for c in show_cols if c in test_reviews_df.columns]
    cfg = build_column_config(present)
    st.dataframe(
        test_reviews_df.loc[both_mask.fillna(False), present].sort_values(
            ["fake_prob_heuristic","fake_prob_calibrated"], ascending=False
        ),
        use_container_width=True,
        column_config=cfg
    )

    with st.expander("All reviews & features"):
        cfg2 = build_column_config(present)
        st.dataframe(
            test_reviews_df[present],
            use_container_width=True,
            column_config=cfg2
        )
    
    st.markdown("---")
    st.subheader("Analyze by Custom Keywords & Phrases")

    def _ensure_list_state(key, values):
        if key not in st.session_state:
            st.session_state[key] = sorted(list(values))
        st.session_state[key] = sorted(list(dict.fromkeys(st.session_state[key])))

    _ensure_list_state("superlatives", superlatives)
    _ensure_list_state("pos_words", pos_words)
    _ensure_list_state("neg_words", neg_words)
    _ensure_list_state("superlative_phrases", superlative_phrases)
    _ensure_list_state("pos_phrases", pos_phrases)
    _ensure_list_state("neg_phrases", neg_phrases)

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**Superlative Words**")
        df_sup = st.data_editor(
            pd.DataFrame({"word": st.session_state.superlatives}),
            num_rows="dynamic",
            use_container_width=True,
            hide_index=True,
            key="ed_superlatives"
        )
    with c2:
        st.markdown("**Positive Words**")
        df_pos = st.data_editor(
            pd.DataFrame({"word": st.session_state.pos_words}),
            num_rows="dynamic",
            use_container_width=True,
            hide_index=True,
            key="ed_pos_words"
        )
    with c3:
        st.markdown("**Negative Words**")
        df_neg = st.data_editor(
            pd.DataFrame({"word": st.session_state.neg_words}),
            num_rows="dynamic",
            use_container_width=True,
            hide_index=True,
            key="ed_neg_words"
        )

    c4, c5, c6 = st.columns(3)
    with c4:
        st.markdown("**Superlative Phrases**")
        df_sphr = st.data_editor(
            pd.DataFrame({"phrase": st.session_state.superlative_phrases}),
            num_rows="dynamic",
            use_container_width=True,
            hide_index=True,
            key="ed_superlative_phrases"
        )
    with c5:
        st.markdown("**Positive Phrases**")
        df_pphr = st.data_editor(
            pd.DataFrame({"phrase": st.session_state.pos_phrases}),
            num_rows="dynamic",
            use_container_width=True,
            hide_index=True,
            key="ed_pos_phrases"
        )
    with c6:
        st.markdown("**Negative Phrases**")
        df_nphr = st.data_editor(
            pd.DataFrame({"phrase": st.session_state.neg_phrases}),
            num_rows="dynamic",
            use_container_width=True,
            hide_index=True,
            key="ed_neg_phrases"
        )

    cc1, cc2 = st.columns([1,1])
    with cc1:
        if st.button("Apply custom dictionaries", type="primary", use_container_width=True):
            st.session_state["superlatives"]        = sorted(set(df_sup["word"].dropna().astype(str).str.strip()))
            st.session_state["pos_words"]           = sorted(set(df_pos["word"].dropna().astype(str).str.strip()))
            st.session_state["neg_words"]           = sorted(set(df_neg["word"].dropna().astype(str).str.strip()))
            st.session_state["superlative_phrases"] = sorted(set(df_sphr["phrase"].dropna().astype(str).str.strip()))
            st.session_state["pos_phrases"]         = sorted(set(df_pphr["phrase"].dropna().astype(str).str.strip()))
            st.session_state["neg_phrases"]         = sorted(set(df_nphr["phrase"].dropna().astype(str).str.strip()))
            st.rerun()

    with cc2:
        if st.button("Reset to defaults", use_container_width=True):
            st.session_state["superlatives"]        = sorted(default_superlatives)
            st.session_state["pos_words"]           = sorted(default_pos_words)
            st.session_state["neg_words"]           = sorted(default_neg_words)
            st.session_state["superlative_phrases"] = sorted(default_superlative_phrases)
            st.session_state["pos_phrases"]         = sorted(default_pos_phrases)
            st.session_state["neg_phrases"]         = sorted(default_neg_phrases)
            st.rerun()

else:
    st.info("Type a query, pick a place, then click **Load newest 100 reviews**.")
