
# flask_feedback_app_full.py
# Single-file Flask app: Upload CSVs, preprocess, sentiment, visualize, chatbot, forecasting.
# Dependencies: flask, pandas, scikit-learn, matplotlib, nltk, vaderSentiment (optional), prophet or statsmodels/sklearn for forecasting
# Run: pip install flask pandas scikit-learn matplotlib nltk vaderSentiment prophet statsmodels
# Then: python /mnt/data/flask_feedback_app_full.py
from flask import Flask, request, redirect, url_for, send_file, render_template_string, flash, jsonify
import pandas as pd, os, re, math, traceback
from pathlib import Path
from io import BytesIO
import matplotlib.pyplot as plt
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.linear_model import LinearRegression
import base64
import numpy as np

# Try optional imports
VADER_AVAILABLE = False
PROPHET_AVAILABLE = False
try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    VADER_AVAILABLE = True
    VADER = SentimentIntensityAnalyzer()
except Exception:
    VADER_AVAILABLE = False

try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except Exception:
    try:
        # older package name
        from fbprophet import Prophet
        PROPHET_AVAILABLE = True
    except Exception:
        PROPHET_AVAILABLE = False

# Config
DATA_DIR = "/mnt/data"
STATIC_DIR = os.path.join(DATA_DIR, "flask_full_static")
os.makedirs(STATIC_DIR, exist_ok=True)
app = Flask(__name__)
app.secret_key = "replace-with-secure-key"

# Small sentiment lexicons
POSITIVE_WORDS = {"good","great","excellent","awesome","fantastic","love","nice","happy","satisfied","positive","best","amazing","recommend"}
NEGATIVE_WORDS = {"bad","terrible","poor","awful","hate","disappointed","negative","worst","sad","angry","problem","issue","delay","late"}

# Utilities
def safe_read_csv(path):
    try:
        return pd.read_csv(path)
    except Exception as e:
        return None

def clean_text(s):
    if pd.isna(s):
        return ""
    s = str(s).lower()
    s = re.sub(r"http\S+","",s)
    s = re.sub(r"[^a-z0-9\s]"," ",s)
    s = re.sub(r"\s+"," ",s).strip()
    return s

def rule_sentiment(text):
    text = clean_text(text)
    tokens = text.split()
    pos = sum(1 for t in tokens if t in POSITIVE_WORDS)
    neg = sum(1 for t in tokens if t in NEGATIVE_WORDS)
    score = pos - neg
    if score > 0: label = "positive"
    elif score < 0: label = "negative"
    else: label = "neutral"
    return {"label": label, "score": score, "pos": pos, "neg": neg}

def vader_sentiment(text):
    if not VADER_AVAILABLE:
        return None
    s = VADER.polarity_scores(text)
    comp = s.get("compound", 0.0)
    if comp >= 0.05: label = "positive"
    elif comp <= -0.05: label = "negative"
    else: label = "neutral"
    return {"label": label, "score": comp, "detail": s}

def plot_to_base64(fig):
    buf = BytesIO()
    fig.savefig(buf, format="png", bbox_inches='tight')
    buf.seek(0)
    img_b64 = base64.b64encode(buf.read()).decode('ascii')
    plt.close(fig)
    return img_b64

def plot_bar(counter, title="Plot", xlabel="", ylabel="", top_n=20):
    items = counter.most_common(top_n)
    if not items:
        return None
    labels, values = zip(*items)
    fig, ax = plt.subplots(figsize=(8,4))
    ax.bar(range(len(values)), values)
    ax.set_xticks(range(len(values)))
    ax.set_xticklabels(labels, rotation=45, ha='right')
    ax.set_title(title)
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    plt.tight_layout()
    return plot_to_base64(fig)

# Preload uploaded files from /mnt/data if present
PRELOADED = {}
candidate_names = ["raw_feedback_dataset", "cleaned_feedback_dataset", "feedback_summaries", "sentiment_model", "data_preprocessing"]
for fname in os.listdir(DATA_DIR):
    fpath = os.path.join(DATA_DIR, fname)
    if os.path.isfile(fpath) and fname.lower().endswith(".csv"):
        # add relevant CSVs
        PRELOADED[fname] = safe_read_csv(fpath)
# A working dictionary to hold in-memory datasets
DATA = {**PRELOADED}  # name -> DataFrame

# Template strings (kept concise)
INDEX_HTML = """
<!doctype html><title>Feedback Full App</title>
<h1>Feedback Analysis — Full Flask App</h1>
<p>Preloaded datasets: {{ files|length }}</p>
<ul>
{% for name in files %}
  <li>{{name}} — {{ files[name].shape[0] }} rows</li>
{% endfor %}
</ul>
<hr>
<form action="{{url_for('upload')}}" method=post enctype=multipart/form-data>
  <input type=file name=file> <input type=submit value="Upload CSV">
</form>
<hr>
<ul>
  <li><a href="{{ url_for('preview') }}">Preview datasets</a></li>
  <li><a href="{{ url_for('preprocess') }}">Quick Preprocess</a></li>
  <li><a href="{{ url_for('run_sentiment') }}">Run Sentiment</a></li>
  <li><a href="{{ url_for('visualize') }}">Visualize</a></li>
  <li><a href="{{ url_for('search_ui') }}">Search & Chatbot</a></li>
  <li><a href="{{ url_for('forecast_ui') }}">Forecast / Predict</a></li>
</ul>
<p>Optional tools available: VADER={{vader}}, Prophet={{prophet}}</p>
"""

PREVIEW_HTML = """
<!doctype html><title>Preview</title>
<h1>Dataset Preview</h1>
{% for name, df in files.items() %}
  <h2>{{name}} ({{ df.shape[0] }} rows)</h2>
  {{ df.head(10).to_html(index=False) | safe }}
  <form action="{{ url_for('download') }}" method="get">
    <input type="hidden" name="name" value="{{name}}">
    <button type="submit">Download</button>
  </form>
  <hr>
{% endfor %}
<a href="{{ url_for('index') }}">Back</a>
"""

SENTIMENT_HTML = """
<!doctype html><title>Sentiment</title>
<h1>Sentiment Results</h1>
<p>Dataset: {{name}}</p>
<p>VADER available: {{vader}}</p>
<p>Counts: Positive={{counts.get('positive',0)}}, Neutral={{counts.get('neutral',0)}}, Negative={{counts.get('negative',0)}}</p>
{{ table | safe }}
<a href="{{ url_for('index') }}">Back</a>
"""

VIS_HTML = """
<!doctype html><title>Visualizations</title>
<h1>Visualizations</h1>
{% for img in images %}
  <div style="margin-bottom:25px;"><img src="data:image/png;base64,{{img}}" style="max-width:100%;height:auto;"></div>
{% endfor %}
<a href="{{ url_for('index') }}">Back</a>
"""

SEARCH_HTML = """
<!doctype html><title>Search & Chatbot</title>
<h1>Search & Chatbot</h1>
<form action="{{ url_for('search') }}" method="post">
  <input name="q" size=80 placeholder="Search or ask a question about feedback...">
  <button>Search</button>
</form>
{% if results is defined %}
  <h3>Top matches</h3>
  <ol>
  {% for idx,score,excerpt in results %}
    <li><strong>{{ '{:.3f}'.format(score) }}</strong> — {{ excerpt }}</li>
  {% endfor %}
  </ol>
{% endif %}
<hr>
<h2>Chat with feedback data (retrieval-based)</h2>
<form id="chat" action="{{ url_for('chat') }}" method="post">
  <input name="q" size=80 placeholder="Ask: 'What are common complaints about delivery?'">
  <button>Ask</button>
</form>
{% if chat_resp is defined %}
  <h3>Answer</h3><div style="white-space:pre-wrap;background:#f6f6f6;padding:10px;border-radius:6px;">{{ chat_resp }}</div>
{% endif %}
<a href="{{ url_for('index') }}">Back</a>
"""

FORECAST_HTML = """
<!doctype html><title>Forecast</title>
<h1>Forecast / Predict</h1>
<p>This tool aggregates feedback counts over time (date column required) and attempts to forecast future counts.</p>
<form action="{{ url_for('forecast') }}" method="post">
  <label>Choose dataset:</label>
  <select name="dataset">
    {% for name in files %}
      <option value="{{name}}">{{name}}</option>
    {% endfor %}
  </select>
  <br><label>Date column name (e.g., created_at, date):</label>
  <input name="date_col" placeholder="date">
  <br><label>Text column name (optional, for filtering):</label>
  <input name="text_col" placeholder="feedback_text">
  <br><label>Frequency (D/W/M):</label>
  <input name="freq" value="M">
  <br><button>Run Forecast</button>
</form>
{% if forecast_plot is defined %}
  <h3>Forecast Plot</h3>
  <img src="data:image/png;base64,{{ forecast_plot }}" style="max-width:100%;height:auto;">
  <h4>Forecast Data (next periods)</h4>
  {{ forecast_df | safe }}
{% endif %}
<a href="{{ url_for('index') }}">Back</a>
"""

# Routes
@app.route('/')
def index():
    return render_template_string(INDEX_HTML, files=DATA, vader=VADER_AVAILABLE, prophet=PROPHET_AVAILABLE)

@app.route('/upload', methods=['POST'])
def upload():
    f = request.files.get('file')
    if not f:
        flash("No file uploaded")
        return redirect(url_for('index'))
    fname = f.filename
    path = os.path.join(DATA_DIR, fname)
    f.save(path)
    df = safe_read_csv(path)
    if isinstance(df, pd.DataFrame):
        DATA[fname] = df
        flash(f"Uploaded {fname} ({df.shape[0]} rows)")
    else:
        flash("Uploaded file could not be read as CSV")
    return redirect(url_for('index'))

@app.route('/preview')
def preview():
    return render_template_string(PREVIEW_HTML, files=DATA)

@app.route('/download')
def download():
    name = request.args.get('name')
    if name not in DATA:
        flash("Not found")
        return redirect(url_for('preview'))
    # save to static and serve
    out = os.path.join(STATIC_DIR, name)
    DATA[name].to_csv(out, index=False)
    return send_file(out, as_attachment=True)

@app.route('/preprocess')
def preprocess():
    # find a likely feedback dataset
    key = None
    for k in DATA:
        if "raw_feedback" in k.lower() or "feedback" in k.lower():
            key = k; break
    if not key:
        flash("No feedback-like dataset found. Please upload one.")
        return redirect(url_for('index'))
    df = DATA[key].copy()
    # find text column
    text_cols = [c for c in df.columns if "feedback" in c.lower() or "text" in c.lower() or "comment" in c.lower()]
    if not text_cols:
        text_cols = [df.columns[0]]
    text_col = text_cols[0]
    df["_clean_text"] = df[text_col].apply(clean_text)
    DATA["processed_"+key] = df
    flash(f"Processed {key} — created processed_{key} with _clean_text column (from {text_col})")
    return redirect(url_for('preview'))

@app.route('/run_sentiment')
def run_sentiment():
    # pick processed or raw
    key = None
    for k in DATA:
        if k.startswith("processed_"):
            key = k; break
    if key is None:
        for k in DATA:
            if "raw_feedback" in k.lower() or "feedback" in k.lower():
                key = k; break
    if key is None:
        flash("No dataset found for sentiment.")
        return redirect(url_for('index'))
    df = DATA[key].copy()
    # determine text column
    if "_clean_text" in df.columns:
        text_col = "_clean_text"
    else:
        text_cols = [c for c in df.columns if "feedback" in c.lower() or "text" in c.lower() or "comment" in c.lower()]
        text_col = text_cols[0] if text_cols else df.columns[0]
        df["_clean_text"] = df[text_col].apply(clean_text)
    # Apply rule-based and optional VADER
    df["sentiment_rule_label"] = df["_clean_text"].apply(lambda t: rule_sentiment(t)["label"])
    df["sentiment_rule_score"] = df["_clean_text"].apply(lambda t: rule_sentiment(t)["score"])
    if VADER_AVAILABLE:
        df["vader_compound"] = df["_clean_text"].apply(lambda t: vader_sentiment(t)["score"] if t else 0.0)
        df["sentiment_vader_label"] = df["vader_compound"].apply(lambda c: "positive" if c>=0.05 else ("negative" if c<=-0.05 else "neutral"))
    DATA["sentiment_"+key] = df
    counts = Counter(df["sentiment_rule_label"].fillna("neutral"))
    table_html = df[["_clean_text","sentiment_rule_label","sentiment_rule_score"]].head(200).to_html(index=False)
    return render_template_string(SENTIMENT_HTML, name="sentiment_"+key, counts=counts, table=table_html, vader=VADER_AVAILABLE)

@app.route('/visualize')
def visualize():
    # need sentiment dataset
    s_key = None
    for k in DATA:
        if k.startswith("sentiment_"):
            s_key = k; break
    if s_key is None:
        flash("Run sentiment analysis first")
        return redirect(url_for('index'))
    df = DATA[s_key]
    images = []
    # sentiment counts
    cnt = Counter(df["sentiment_rule_label"].fillna("neutral"))
    img1 = plot_bar(cnt, title="Sentiment counts", xlabel="sentiment", ylabel="count", top_n=10)
    if img1: images.append(img1)
    # top words
    all_text = " ".join(df["_clean_text"].fillna("").tolist()).split()
    wc = Counter(all_text)
    img2 = plot_bar(wc, title="Top words", xlabel="word", ylabel="freq", top_n=30)
    if img2: images.append(img2)
    # frequent complaints: extract bigrams that contain negative words
    bigrams = Counter()
    toks = [t.split() for t in df["_clean_text"].fillna("")]
    for toklist in toks:
        for i in range(len(toklist)-1):
            big = toklist[i]+" "+toklist[i+1]
            if any(w in NEGATIVE_WORDS for w in big.split()):
                bigrams[big] += 1
    if bigrams:
        img3 = plot_bar(bigrams, title="Frequent negative bigrams", top_n=20)
        if img3: images.append(img3)
    return render_template_string(VIS_HTML, images=images)

# TF-IDF search & Chatbot
VECT = None; DOCS = None; DOC_INDEX = None; CORPUS_NAME = None
def ensure_tfidf():
    global VECT, DOCS, DOC_INDEX, CORPUS_NAME
    if VECT is not None: return True
    # choose processed if present else best guess
    df = None
    for k in DATA:
        if k.startswith("processed_"):
            df = DATA[k]; CORPUS_NAME = k; break
    if df is None:
        for k in DATA:
            if "feedback" in k.lower():
                df = DATA[k]; CORPUS_NAME = k; break
    if df is None: return False
    if "_clean_text" not in df.columns:
        # try to create
        text_cols = [c for c in df.columns if "feedback" in c.lower() or "text" in c.lower() or "comment" in c.lower()]
        col = text_cols[0] if text_cols else df.columns[0]
        df["_clean_text"] = df[col].apply(clean_text)
    DOCS = df["_clean_text"].tolist()
    DOC_INDEX = df.index.tolist()
    VECT = TfidfVectorizer(max_features=8000).fit(DOCS)
    return True

@app.route('/search_ui')
def search_ui():
    return render_template_string(SEARCH_HTML)

@app.route('/search', methods=['POST'])
def search():
    q = request.form.get('q','').strip()
    if not ensure_tfidf():
        flash("No corpus available. Preprocess or upload feedback data.")
        return redirect(url_for('index'))
    qv = VECT.transform([clean_text(q)])
    dv = VECT.transform(DOCS)
    sims = cosine_similarity(qv, dv)[0]
    top_idx = sims.argsort()[::-1][:10]
    results = []
    for i in top_idx:
        score = float(sims[i])
        excerpt = (DOCS[i][:300] + '...') if len(DOCS[i])>300 else DOCS[i]
        results.append((DOC_INDEX[i], score, excerpt))
    return render_template_string(SEARCH_HTML, results=results)

@app.route('/chat', methods=['POST'])
def chat():
    q = request.form.get('q','').strip()
    if not q:
        flash("Empty question")
        return redirect(url_for('search_ui'))
    # simple pipeline: search top docs, extract sentences that seem relevant, and synthesise answer
    if not ensure_tfidf():
        flash("No corpus found")
        return redirect(url_for('index'))
    q_clean = clean_text(q)
    qv = VECT.transform([q_clean])
    dv = VECT.transform(DOCS)
    sims = cosine_similarity(qv, dv)[0]
    best_i = sims.argmax()
    best_score = sims[best_i]
    candidate = DOCS[best_i]
    # attempt to extract sentences that mention key terms
    sents = re.split(r'(?<=[.!?])\s+', candidate)
    matches = [s for s in sents if any(w in s for w in q_clean.split())]
    excerpt = matches[0] if matches else candidate[:400]
    # basic canned intents
    if any(x in q_clean for x in ["refund","money back","return"]):
        prefix = "Common refund-related feedback:\n"
    elif any(x in q_clean for x in ["delivery","delay","late","shipping"]):
        prefix = "Delivery-related issues commonly mentioned:\n"
    else:
        prefix = "Top related feedback snippet:\n"
    answer = prefix + excerpt + f"\n\n(retrieval score={best_score:.3f})"
    return render_template_string(SEARCH_HTML, chat_resp=answer)

# Forecasting
@app.route('/forecast_ui')
def forecast_ui():
    return render_template_string(FORECAST_HTML, files=list(DATA.keys()))

@app.route('/forecast', methods=['POST'])
def forecast():
    ds_name = request.form.get('dataset')
    date_col = request.form.get('date_col','').strip()
    text_col = request.form.get('text_col','').strip()
    freq = request.form.get('freq','M').upper().strip()
    if ds_name not in DATA:
        flash("Dataset not found")
        return redirect(url_for('forecast_ui'))
    df = DATA[ds_name].copy()
    if date_col not in df.columns:
        flash("Date column not found in dataset")
        return redirect(url_for('forecast_ui'))
    # parse dates
    try:
        df['__dt'] = pd.to_datetime(df[date_col], errors='coerce')
    except Exception as e:
        flash("Could not parse dates: "+str(e))
        return redirect(url_for('forecast_ui'))
    df = df.dropna(subset=['__dt'])
    if text_col and text_col in df.columns:
        df = df[~df[text_col].isna()]
    # aggregate counts per period
    if freq == 'D': res = df.set_index('__dt').resample('D').size().rename('count').to_frame()
    elif freq == 'W': res = df.set_index('__dt').resample('W').size().rename('count').to_frame()
    else: res = df.set_index('__dt').resample('M').size().rename('count').to_frame()
    res = res.reset_index().rename(columns={'__dt':'ds','count':'y'})
    if res.shape[0] < 5:
        flash("Not enough data points to forecast")
        return redirect(url_for('forecast_ui'))
    # Forecast
    periods = 6  # predict next 6 periods
    forecast_df = None
    try:
        if PROPHET_AVAILABLE:
            m = Prophet(yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False)
            m.fit(res)
            future = m.make_future_dataframe(periods=periods, freq='M' if freq=='M' else ('W' if freq=='W' else 'D'))
            fc = m.predict(future)[['ds','yhat','yhat_lower','yhat_upper']]
            forecast_df = fc.tail(periods)
            # plot original + forecast
            fig, ax = plt.subplots(figsize=(10,4))
            ax.plot(res['ds'], res['y'], label='history')
            ax.plot(fc['ds'], fc['yhat'], label='forecast')
            ax.fill_between(fc['ds'], fc['yhat_lower'], fc['yhat_upper'], alpha=0.2)
            ax.legend()
            plot_b64 = plot_to_base64(fig)
        else:
            # fallback: fit a linear regression on time index
            res2 = res.copy()
            res2['t'] = np.arange(len(res2))
            X = res2[['t']].values
            y = res2['y'].values
            lr = LinearRegression().fit(X, y)
            future_t = np.arange(len(res2), len(res2)+periods)
            preds = lr.predict(future_t.reshape(-1,1))
            # build forecast_df
            last = res2['ds'].max()
            freq_map = {'M':'M','W':'W','D':'D'}
            dates = pd.date_range(start=last, periods=periods+1, freq=freq_map.get(freq,'M'))[1:]
            forecast_df = pd.DataFrame({'ds':dates, 'yhat':preds})
            # plot
            fig, ax = plt.subplots(figsize=(10,4))
            ax.plot(res['ds'], res['y'], label='history')
            ax.plot(forecast_df['ds'], forecast_df['yhat'], label='forecast')
            ax.legend()
            plot_b64 = plot_to_base64(fig)
    except Exception as e:
        traceback.print_exc()
        flash("Forecasting error: " + str(e))
        return redirect(url_for('forecast_ui'))
    # render forecast table
    f_html = forecast_df.head(50).to_html(index=False)
    return render_template_string(FORECAST_HTML, files=list(DATA.keys()), forecast_plot=plot_b64, forecast_df=f_html)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8502, debug=True)
