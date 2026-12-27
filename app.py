"""
INSURAVISTA - healthcare insurance cost analytics (educational project).

Flask + XGBoost + SQLite. Everything (backend, templates, CSS, JavaScript and
illustrations) lives in this file. The trained model is read from model.pickle,
which must sit next to this file. The model is never modified or retrained.
"""

import csv
import io
import json
import os
import pickle
import re
import secrets
import sqlite3
import threading
import urllib.request
import uuid
from datetime import datetime, timedelta, timezone

import pandas as pd
from flask import (Flask, Response, abort, g, jsonify, redirect,
                   render_template, request, send_file, session, url_for)
from jinja2 import DictLoader
from markupsafe import Markup
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfgen import canvas as pdfcanvas

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
APP_NAME = "INSURAVISTA"
APP_VERSION = "2.1.0"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.environ.get("MODEL_PATH", os.path.join(BASE_DIR, "model.pickle"))
DB_PATH = os.environ.get("DATABASE_PATH", os.path.join(BASE_DIR, "insuravista.db"))

# Exact training order and LabelEncoder codes from Machine_Learning.ipynb
FEATURES = ["age", "sex", "bmi", "children", "smoker", "region"]
SEX = {"female": 0, "male": 1}
SMOKER = {"no": 0, "yes": 1}
REGION = {"northeast": 0, "northwest": 1, "southeast": 2, "southwest": 3}
LABELS = {"age": "Age", "sex": "Gender", "bmi": "BMI", "children": "Children",
          "smoker": "Smoking status", "region": "Residential region"}

# Hard input limits, and the range of the 1,338-record training dataset
LIMITS = {"age": (1, 120), "bmi": (10.0, 70.0), "children": (0, 20)}
TYPICAL = {"age": (18, 64), "bmi": (15.96, 53.13), "children": (0, 5)}
REPORTED_R2 = "85.6414%"
DATASET_ROWS = 1338

DEFAULT_SETTINGS = {
    "theme": "light", "accent": "mauve", "number_format": "standard",
    "remember_inputs": "off", "default_region": "", "notify_enabled": "on",
    "notify_success": "on", "notify_warning": "on", "font_size": "medium",
    "reduced_motion": "off", "high_contrast": "off", "sidebar": "open",
    "currency": "inr",
}
SETTING_CHOICES = {
    "theme": ["light", "dark", "system"],
    "accent": ["mauve", "rosewood", "plum", "terracotta"],
    "number_format": ["standard", "whole", "code"],
    "remember_inputs": ["on", "off"],
    "default_region": [""] + list(REGION),
    "notify_enabled": ["on", "off"], "notify_success": ["on", "off"],
    "notify_warning": ["on", "off"],
    "font_size": ["small", "medium", "large", "xlarge"],
    "reduced_motion": ["on", "off"], "high_contrast": ["on", "off"],
    "sidebar": ["open", "collapsed"],
    "currency": ["inr", "usd"],
}

app = Flask(__name__)

# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------
_model = None
_model_error = None
_model_lock = threading.Lock()


def get_model():
    """Load the original serialized model once. Errors are reported, never faked."""
    global _model, _model_error
    if _model is None:
        with _model_lock:
            if _model is None:
                try:
                    with open(MODEL_PATH, "rb") as fh:
                        _model = pickle.load(fh)  # trusted project asset
                    _model_error = None
                except Exception as exc:  # surfaced to the UI and logs
                    _model_error = f"{type(exc).__name__}: {exc}"
                    app.logger.error("Model load failed: %s", _model_error)
    return _model


def run_model(inputs):
    """One prediction from the real model: same columns, order and encoding as training."""
    model = get_model()
    if model is None:
        raise RuntimeError("The prediction model could not be loaded. Check that "
                           "model.pickle is beside app.py and the dependency versions match.")
    frame = pd.DataFrame([[
        inputs["age"], SEX[inputs["sex"]], inputs["bmi"], inputs["children"],
        SMOKER[inputs["smoker"]], REGION[inputs["region"]],
    ]], columns=FEATURES)
    return float(model.predict(frame)[0])


def feature_importance():
    """Importance reported by the trained model itself, or None if unavailable."""
    model = get_model()
    try:
        values = [float(v) for v in model.feature_importances_]
        if len(values) != len(FEATURES) or sum(values) <= 0:
            return None
        return sorted(zip([LABELS[f] for f in FEATURES], values), key=lambda p: -p[1])
    except Exception:
        return None


def validate_inputs(data):
    """Return (clean_inputs, errors_by_field)."""
    clean, errors = {}, {}
    for key in ("age", "children", "bmi"):
        raw = str(data.get(key, "")).strip()
        low, high = LIMITS[key]
        if raw == "":
            errors[key] = f"{LABELS[key]} is required."
            continue
        try:
            number = float(raw)
            if number != number or number in (float("inf"), float("-inf")):
                raise ValueError
        except ValueError:
            errors[key] = f"{LABELS[key]} must be a number."
            continue
        if key != "bmi" and not number.is_integer():
            errors[key] = f"{LABELS[key]} must be a whole number."
        elif not low <= number <= high:
            errors[key] = f"{LABELS[key]} must be between {low:g} and {high:g}."
        else:
            clean[key] = round(number, 2) if key == "bmi" else int(number)
    for key, mapping in (("sex", SEX), ("smoker", SMOKER), ("region", REGION)):
        value = str(data.get(key, "")).strip().lower()
        if value in mapping:
            clean[key] = value
        else:
            errors[key] = f"Choose a {LABELS[key].lower()}."
    return clean, errors


def range_warnings(inputs):
    out = []
    for key, (low, high) in TYPICAL.items():
        if not low <= inputs[key] <= high:
            out.append(f"{LABELS[key]} {inputs[key]:g} is outside the training data range "
                       f"({low:g} to {high:g}), so this estimate is less reliable.")
    return out


def bmi_band(bmi):
    if bmi < 18.5:
        return "Underweight"
    if bmi < 25:
        return "Healthy weight"
    if bmi < 30:
        return "Overweight"
    return "Obesity"


# --------------------------------------------------------------------------
# Database
# --------------------------------------------------------------------------
SCHEMA = """
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS predictions(
    id TEXT PRIMARY KEY, owner TEXT NOT NULL, created_at TEXT NOT NULL,
    age INTEGER NOT NULL, sex TEXT NOT NULL, bmi REAL NOT NULL,
    children INTEGER NOT NULL, smoker TEXT NOT NULL, region TEXT NOT NULL,
    charges REAL NOT NULL, request_key TEXT,
    fx_rate REAL, fx_date TEXT, fx_source TEXT, fx_live INTEGER,
    UNIQUE(owner, request_key));
CREATE INDEX IF NOT EXISTS ix_pred_owner ON predictions(owner, created_at);
CREATE TABLE IF NOT EXISTS profiles(
    id INTEGER PRIMARY KEY AUTOINCREMENT, owner TEXT NOT NULL, name TEXT NOT NULL,
    age INTEGER NOT NULL, sex TEXT NOT NULL, bmi REAL NOT NULL,
    children INTEGER NOT NULL, smoker TEXT NOT NULL, region TEXT NOT NULL,
    updated_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS settings(
    owner TEXT NOT NULL, key TEXT NOT NULL, value TEXT NOT NULL,
    PRIMARY KEY(owner, key));
CREATE TABLE IF NOT EXISTS notifications(
    id INTEGER PRIMARY KEY AUTOINCREMENT, owner TEXT NOT NULL, kind TEXT NOT NULL,
    message TEXT NOT NULL, created_at TEXT NOT NULL, is_read INTEGER DEFAULT 0);
"""


def connect():
    conn = sqlite3.connect(DB_PATH, timeout=15)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    folder = os.path.dirname(DB_PATH)
    if folder:
        os.makedirs(folder, exist_ok=True)
    conn = connect()
    try:
        conn.executescript(SCHEMA)
        have = {row[1] for row in conn.execute("PRAGMA table_info(predictions)")}
        for column, kind in (("fx_rate", "REAL"), ("fx_date", "TEXT"),
                             ("fx_source", "TEXT"), ("fx_live", "INTEGER")):
            if column not in have:  # upgrade a database made by an earlier version
                try:
                    conn.execute(f"ALTER TABLE predictions ADD COLUMN {column} {kind}")
                except sqlite3.OperationalError:
                    pass  # another worker added it first
        conn.execute("INSERT OR IGNORE INTO meta VALUES('secret_key', ?)",
                     (secrets.token_hex(32),))
        conn.commit()
        return conn.execute("SELECT value FROM meta WHERE key='secret_key'").fetchone()[0]
    finally:
        conn.close()


app.secret_key = os.environ.get("SECRET_KEY") or init_db()
if os.environ.get("SECRET_KEY"):
    init_db()
app.config.update(
    SESSION_COOKIE_HTTPONLY=True, SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=bool(os.environ.get("RENDER")),
    PERMANENT_SESSION_LIFETIME=timedelta(days=365), MAX_CONTENT_LENGTH=64 * 1024,
)


def db():
    if "db" not in g:
        g.db = connect()
    return g.db


@app.teardown_appcontext
def close_db(_exc):
    conn = g.pop("db", None)
    if conn is not None:
        conn.close()


@app.before_request
def identify_visitor():
    """Each browser gets a private anonymous id, so visitors never see each other's data."""
    if request.endpoint in ("healthz", "plotly_js"):
        return
    if "uid" not in session:
        session["uid"] = uuid.uuid4().hex
        session["csrf"] = secrets.token_urlsafe(24)
        session.permanent = True
    if request.method == "POST":
        sent = request.headers.get("X-CSRF-Token", "")
        if not secrets.compare_digest(sent.encode(), session.get("csrf", "").encode()):
            return jsonify(ok=False, error="Your session expired. Reload the page and try again."), 403


def owner():
    return session["uid"]


def settings():
    if "settings" not in g:
        values = dict(DEFAULT_SETTINGS)
        for row in db().execute("SELECT key, value FROM settings WHERE owner=?", (owner(),)):
            values[row["key"]] = row["value"]
        g.settings = values
    return g.settings


def save_setting(key, value):
    db().execute("INSERT INTO settings VALUES(?,?,?) ON CONFLICT(owner,key) "
                 "DO UPDATE SET value=excluded.value", (owner(), key, value))


def now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def notify(kind, message):
    prefs = settings()
    if prefs["notify_enabled"] != "on" or prefs.get(f"notify_{kind}", "on") != "on":
        return
    db().execute("INSERT INTO notifications(owner,kind,message,created_at) VALUES(?,?,?,?)",
                 (owner(), kind, message, now_iso()))
    db().execute("DELETE FROM notifications WHERE owner=? AND id NOT IN (SELECT id FROM "
                 "notifications WHERE owner=? ORDER BY id DESC LIMIT 20)", (owner(), owner()))


def fetch_predictions(where="", args=(), order="created_at DESC, rowid DESC", limit=None):
    sql = f"SELECT * FROM predictions WHERE owner=? {where} ORDER BY {order}"
    if limit:
        sql += f" LIMIT {int(limit)}"
    return [dict(r) for r in db().execute(sql, (owner(), *args))]


def get_prediction(pid):
    row = db().execute("SELECT * FROM predictions WHERE id=? AND owner=?",
                       (pid, owner())).fetchone()
    return dict(row) if row else None


def get_profile(profile_id):
    row = db().execute("SELECT * FROM profiles WHERE id=? AND owner=?",
                       (profile_id, owner())).fetchone()
    return dict(row) if row else None


# --------------------------------------------------------------------------
# Formatting and time
# --------------------------------------------------------------------------
def fetch_frankfurter(data):
    return float(data["rates"]["INR"]), data["date"]


def fetch_er_api(data):
    if data.get("result") != "success":
        raise ValueError("rate service returned an error")
    day = datetime.fromtimestamp(data["time_last_update_unix"], timezone.utc).date()
    return float(data["rates"]["INR"]), day.isoformat()


RATE_SOURCES = [
    ("Frankfurter", "https://api.frankfurter.dev/v1/latest?base=USD&symbols=INR",
     fetch_frankfurter),
    ("ExchangeRate-API", "https://open.er-api.com/v6/latest/USD", fetch_er_api),
]
SOURCE_LINKS = {"Frankfurter": "https://frankfurter.dev",
                "ExchangeRate-API": "https://www.exchangerate-api.com"}
RATE_REFRESH = timedelta(hours=6)   # how often to ask for a newer rate
RATE_RETRY = timedelta(minutes=10)  # pause after a failed attempt
RATE_MAX_AGE = 7                    # days; older rates are never used


def http_json(url):
    req = urllib.request.Request(url, headers={"User-Agent": f"{APP_NAME}/{APP_VERSION}"})
    with urllib.request.urlopen(req, timeout=4) as response:
        return json.loads(response.read(200_000))


def meta_get(key):
    row = db().execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
    return json.loads(row[0]) if row else None


def meta_set(key, value):
    db().execute("INSERT INTO meta VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                 (key, json.dumps(value)))
    db().commit()


def recent_enough(day):
    age = (datetime.now(timezone.utc).date() - datetime.strptime(day, "%Y-%m-%d").date()).days
    return -1 <= age <= RATE_MAX_AGE


def exchange_rate():
    """Latest published USD to INR rate.

    Returns {rate, date, source, live}. live=False means the rate service could
    not be reached and this is the last saved rate (always labelled as such).
    Returns None when there is no usable rate; amounts then stay in USD.
    """
    if "fx" in g:
        return g.fx
    now = datetime.now(timezone.utc)
    saved, failed = meta_get("fx"), meta_get("fx_failed")

    def result(entry, live):
        return {k: entry[k] for k in ("rate", "date", "source")} | {"live": live}

    since = lambda stamp: now - datetime.fromisoformat(stamp)
    if saved and since(saved["checked"]) < RATE_REFRESH and recent_enough(saved["date"]):
        g.fx = result(saved, True)
        return g.fx
    if not failed or since(failed) >= RATE_RETRY:
        for source, url, parse in RATE_SOURCES:
            try:
                rate, day = parse(http_json(url))
                if not (1 < rate < 1000 and recent_enough(day)):
                    raise ValueError(f"implausible rate {rate} dated {day}")
                entry = {"rate": rate, "date": day, "source": source,
                         "checked": now.isoformat()}
                meta_set("fx", entry)
                db().execute("DELETE FROM meta WHERE key='fx_failed'")
                db().commit()
                g.fx = result(entry, True)
                return g.fx
            except Exception as exc:
                app.logger.warning("Exchange rate from %s failed: %s", source, exc)
        meta_set("fx_failed", now.isoformat())
    g.fx = result(saved, False) if saved and recent_enough(saved["date"]) else None
    return g.fx


def record_fx(record):
    """The rate stored with a prediction, never today's rate."""
    if not record.get("fx_rate"):
        return None
    return {"rate": record["fx_rate"], "date": record["fx_date"],
            "source": record["fx_source"], "live": bool(record["fx_live"])}


def indian_grouping(value, decimals):
    """1234567.5 -> 12,34,567.50"""
    whole, _, fraction = f"{value:.{decimals}f}".partition(".")
    head, tail = whole[:-3], whole[-3:]
    if head:
        head = re.sub(r"(?<=\d)(?=(\d\d)+$)", ",", head)
        tail = f"{head},{tail}"
    return f"{tail}.{fraction}" if fraction else tail


def money(value, style=None, currency="usd"):
    """Format an amount that is already in the given currency."""
    style = style or settings()["number_format"]
    decimals = 0 if style == "whole" else 2
    sign = "-" if round(value, decimals) < 0 else ""
    value = abs(value)
    number = indian_grouping(value, decimals) if currency == "inr" else f"{value:,.{decimals}f}"
    if style == "code":
        return f"{sign}{currency.upper()} {number}"
    return f"{sign}{'₹' if currency == 'inr' else '$'}{number}"


def currency_for(fx):
    return "inr" if fx and settings()["currency"] == "inr" else "usd"


def amount(usd, fx):
    """A model output (USD) in the display currency."""
    return usd * fx["rate"] if currency_for(fx) == "inr" else usd


def show(usd, fx, style=None):
    return money(amount(usd, fx), style, currency_for(fx))


def other(usd, fx, style=None):
    """The reference amount in the second currency, or None without a rate."""
    if not fx:
        return None
    if currency_for(fx) == "inr":
        return money(usd, style)
    return money(usd * fx["rate"], style, "inr")


def rate_text(fx):
    if not fx:
        return "No exchange rate was available, so this amount is in US dollars only."
    text = f"1 USD = ₹{fx['rate']:.4f}, rate dated {fx['date']} ({fx['source']})"
    if not fx["live"]:
        text += ". Last saved rate, not live"
    return text


def chart_rows(rows):
    """(currency, rows) for charts; INR uses each record's own stored rate."""
    priced = [r for r in rows if r.get("fx_rate")]
    if settings()["currency"] == "inr" and priced:
        return "inr", priced
    return "usd", rows


def value_in(record, currency):
    return record["charges"] * (record["fx_rate"] if currency == "inr" else 1)


def local_offset():
    """Viewer's UTC offset in minutes, sent by the browser in a cookie."""
    try:
        return max(-840, min(840, int(request.cookies.get("tz", "0"))))
    except ValueError:
        return 0


def to_local(iso):
    return datetime.fromisoformat(iso) + timedelta(minutes=local_offset())


def when(iso):
    return to_local(iso).strftime("%d %b %Y, %H:%M")


def date_filter(args):
    """SQL fragment for ?range=7|30|90 or ?start=YYYY-MM-DD&end=YYYY-MM-DD."""
    clauses, params = [], []
    offset = timedelta(minutes=local_offset())
    span = args.get("range", "all")
    if span in ("1", "7", "30", "90"):
        local_now = datetime.now(timezone.utc) + offset
        first = local_now.replace(hour=0, minute=0, second=0, microsecond=0) - timedelta(days=int(span) - 1)
        clauses.append("created_at >= ?")
        params.append((first - offset).isoformat(timespec="seconds"))
    for key, op, extra in (("start", ">=", 0), ("end", "<", 1)):
        raw = args.get(key, "")
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", raw):
            try:
                day = datetime.strptime(raw, "%Y-%m-%d").replace(tzinfo=timezone.utc)
                bound = (day + timedelta(days=extra) - offset).isoformat(timespec="seconds")
                clauses.append(f"created_at {op} ?")
                params.append(bound)
            except (ValueError, OverflowError):
                pass
    return "".join(f" AND {c}" for c in clauses), tuple(params)


def average(rows, currency="usd"):
    valid = [value_in(r, currency) for r in rows if r["charges"] >= 0]
    return sum(valid) / len(valid) if valid else None


def group_average(rows, key_fn, order, currency):
    buckets = {k: [] for k in order}
    for row in rows:
        if row["charges"] >= 0:
            buckets.setdefault(key_fn(row), []).append(value_in(row, currency))
    keys = [k for k in order if buckets.get(k)]
    return ([f"{k} (n={len(buckets[k])})" for k in keys],
            [round(sum(buckets[k]) / len(buckets[k]), 2) for k in keys])


def histogram(rows, currency, bins=8):
    values = [value_in(r, currency) for r in rows if r["charges"] >= 0]
    if not values:
        return [], []
    low, high = min(values), max(values)
    width = (high - low) / bins or 1
    counts = [0] * (bins if high > low else 1)
    for v in values:
        counts[min(int((v - low) / width), len(counts) - 1)] += 1
    label = lambda v: money(v, "whole", currency)
    if high == low:
        return [label(low)], counts
    return [f"{label(low + i * width)} to {label(low + (i + 1) * width)}" for i in range(bins)], counts


def daily_activity(rows):
    days = {}
    for row in rows:
        key = to_local(row["created_at"]).strftime("%Y-%m-%d")
        days[key] = days.get(key, 0) + 1
    keys = sorted(days)[-30:]
    return keys, [days[k] for k in keys]


# --------------------------------------------------------------------------
# PDF report
# --------------------------------------------------------------------------
def wrap(text, font, size, width):
    lines, line = [], ""
    for word in text.split():
        trial = f"{line} {word}".strip()
        if stringWidth(trial, font, size) <= width:
            line = trial
        else:
            lines.append(line)
            line = word
    return lines + [line]


# Outline of the rupee sign (from DejaVu Sans Bold, free licence): the standard
# PDF fonts have no rupee character, so it is drawn as a shape.
RUPEE_UNITS, RUPEE_WIDTH = 2048, 1425
RUPEE_PATH = [('M', 103, 1298), ('L', 191, 1493), ('L', 1325, 1493), ('L', 1239, 1298), ('L', 923, 1298), ('C', 944, 1261, 959, 1217, 967, 1168), ('L', 1325, 1168), ('L', 1239, 973), ('L', 962, 973), ('C', 951, 922, 931, 877, 902, 838), ('C', 854, 775, 782, 728, 686, 698), ('C', 739, 686, 786, 659, 828, 616), ('C', 870, 573, 912, 509, 954, 424), ('L', 1163, 0), ('L', 753, 0), ('L', 571, 371), ('C', 534, 446, 497, 497, 460, 524), ('C', 422, 551, 372, 565, 309, 565), ('L', 159, 565), ('L', 159, 831), ('L', 362, 831), ('C', 443, 831, 501, 853, 536, 898), ('C', 553, 920, 566, 945, 575, 973), ('L', 103, 973), ('L', 191, 1168), ('L', 572, 1168), ('C', 563, 1193, 551, 1215, 536, 1234), ('C', 501, 1277, 443, 1298, 362, 1298), ('Z',)]


def pdf_text(pdf, x, y, text, font, size, right=False):
    """drawString that can also draw the rupee sign."""
    scale = size / RUPEE_UNITS
    parts = text.split("₹")
    if right:
        x -= sum(stringWidth(p, font, size) for p in parts) + RUPEE_WIDTH * scale * (len(parts) - 1)
    pdf.setFont(font, size)
    for index, part in enumerate(parts):
        if index:
            path = pdf.beginPath()
            for op, *n in RUPEE_PATH:
                pts = [(x if i % 2 == 0 else y) + v * scale for i, v in enumerate(n)]
                {"M": path.moveTo, "L": path.lineTo, "C": path.curveTo,
                 "Z": path.close}[op](*pts)
            pdf.drawPath(path, stroke=0, fill=1)
            x += RUPEE_WIDTH * scale
        pdf.drawString(x, y, part)
        x += stringWidth(part, font, size)


def build_pdf(record):
    buf = io.BytesIO()
    pdf = pdfcanvas.Canvas(buf, pagesize=A4)
    width, height = A4
    mauve, plum, grey = colors.HexColor("#7A4B5A"), colors.HexColor("#3B2A31"), colors.HexColor("#78666C")
    cream, border = colors.HexColor("#FFF0E6"), colors.HexColor("#E8D6D4")
    pdf.setTitle(f"{APP_NAME} report {record['id']}")
    pdf.setFillColor(mauve)
    pdf.rect(0, height - 112, width, 112, fill=1, stroke=0)
    pdf.setFillColor(colors.white)
    pdf.setFont("Helvetica-Bold", 24)
    pdf.drawString(48, height - 56, APP_NAME)
    pdf.setFont("Helvetica", 10)
    pdf.drawString(48, height - 76, "Medical insurance cost estimate report")
    pdf.drawRightString(width - 48, height - 52, record["id"])
    offset = local_offset()
    sign = "+" if offset >= 0 else "-"
    zone = f"UTC{sign}{abs(offset) // 60:02d}:{abs(offset) % 60:02d}"
    pdf.drawRightString(width - 48, height - 68, f"{when(record['created_at'])} ({zone})")

    negative = record["charges"] < 0
    fx = record_fx(record)
    unit = currency_for(fx)
    pdf.setFillColor(cream)
    pdf.roundRect(48, height - 252, width - 96, 122, 14, fill=1, stroke=0)
    pdf.setFillColor(grey)
    pdf.setFont("Helvetica", 11)
    pdf.drawString(70, height - 154, "Model output (not a valid cost)" if negative
                   else f"Estimated insurance charges ({unit.upper()})")
    pdf.setFillColor(plum)
    pdf_text(pdf, 70, height - 194, show(record["charges"], fx, "standard"), "Helvetica-Bold", 32)
    pdf.setFillColor(grey)
    if fx:
        label = "Original model prediction: " if unit == "inr" else "Converted amount: "
        pdf_text(pdf, 70, height - 218, label + other(record["charges"], fx, "standard"),
                 "Helvetica", 11)
    pdf_text(pdf, 70, height - 237, rate_text(fx), "Helvetica", 9)

    y = height - 286
    pdf.setFont("Helvetica-Bold", 13)
    pdf.drawString(48, y, "Profile entered")
    y -= 16
    rows = [("Age", f"{record['age']} years"), ("Gender", record["sex"].title()),
            ("BMI", f"{record['bmi']:g}  ({bmi_band(record['bmi'])}, adult bands)"),
            ("Number of children", str(record["children"])),
            ("Smoking status", record["smoker"].title()),
            ("Residential region", record["region"].title())]
    for label, value in rows:
        y -= 24
        pdf.setStrokeColor(border)
        pdf.line(48, y - 8, width - 48, y - 8)
        pdf.setFillColor(grey)
        pdf.setFont("Helvetica", 11)
        pdf.drawString(48, y, label)
        pdf.setFillColor(plum)
        pdf.setFont("Helvetica-Bold", 11)
        pdf.drawRightString(width - 48, y, value)

    def paragraph(title, text, y):
        pdf.setFillColor(plum)
        pdf.setFont("Helvetica-Bold", 12)
        pdf.drawString(48, y, title)
        pdf.setFillColor(grey)
        pdf.setFont("Helvetica", 10)
        for line in wrap(text, "Helvetica", 10, width - 96):
            y -= 15
            pdf.drawString(48, y, line)
        return y - 30

    y -= 45
    y = paragraph("Currency", "The model predicts in US dollars. Converting to rupees is a simple "
                  "multiplication by the exchange rate shown above, saved when the prediction was made. "
                  "It does not change the model's prediction, and it does not turn a US-data estimate "
                  "into an Indian market premium.", y)
    y = paragraph("Model", "XGBoost Regressor trained to predict the 'charges' column from the six "
                  f"inputs above. Test-set R2 reported in the original notebook: {REPORTED_R2}. "
                  "This is an evaluation metric, not the confidence of this estimate.", y)
    explanation = ("The model returned a negative value. Insurance charges cannot be negative, so this "
                   "output must not be used as a cost. It is shown unchanged for transparency."
                   if negative else
                   "This figure is the model's estimate for the profile above, based on patterns in its "
                   "training dataset. It does not show how any single input causes cost.")
    y = paragraph("Reading this result", explanation, y)
    for warning in range_warnings(record):
        y = paragraph("Range warning", warning, y)
    paragraph("Educational use only", "This report is from a Machine Learning education project. It is "
              "not an insurance quotation, offer, or medical or financial advice. Real premiums depend "
              "on the insurer, plan, location and many factors this model does not see.", y)
    pdf.showPage()
    pdf.save()
    buf.seek(0)
    return buf

# --------------------------------------------------------------------------
# Icons and illustrations (original inline SVG: no downloads, never broken)
# --------------------------------------------------------------------------
ICON_PATHS = {
    "dashboard": '<rect x="3" y="3" width="8" height="10" rx="2"/><rect x="13" y="3" width="8" height="6" rx="2"/><rect x="13" y="11" width="8" height="10" rx="2"/><rect x="3" y="15" width="8" height="6" rx="2"/>',
    "home": '<path d="M3 11l9-8 9 8"/><path d="M5 10v10h5v-6h4v6h5V10"/>',
    "predict": '<path d="M12 21C7 17.5 3 14 3 9a5 5 0 019-3 5 5 0 019 3c0 5-4 8.500-9 12z"/><path d="M7 12h3l1.500-3 2 5 1-2h3"/>',
    "history": '<path d="M3 12a9 9 0 109-9 9 9 0 00-7 3.500L3 9"/><path d="M3 4v5h5"/><path d="M12 8v4l3 2"/>',
    "analytics": '<path d="M4 20V10M10 20V4M16 20v-7M22 20H2"/>',
    "model": '<circle cx="6" cy="6" r="2.500"/><circle cx="6" cy="18" r="2.500"/><circle cx="18" cy="12" r="2.500"/><path d="M8.500 7l7 4M8.500 17l7-4"/>',
    "workflow": '<rect x="3" y="3" width="6" height="6" rx="1.500"/><rect x="15" y="15" width="6" height="6" rx="1.500"/><path d="M9 6h6a3 3 0 013 3v6"/>',
    "settings": '<circle cx="12" cy="12" r="3"/><path d="M12 2v3M12 19v3M2 12h3M19 12h3M4.900 4.900L7 7M17 17l2.100 2.100M19.100 4.900L17 7M7 17l-2.100 2.100"/>',
    "help": '<circle cx="12" cy="12" r="9"/><path d="M9.500 9a2.500 2.500 0 114 2c-1 .8-1.500 1.200-1.500 2.500M12 17h.01"/>',
    "bell": '<path d="M6 16V10a6 6 0 0112 0v6l2 2H4z"/><path d="M10 21h4"/>',
    "user": '<circle cx="12" cy="8" r="4"/><path d="M4 21c1-5 4-7 8-7s7 2 8 7"/>',
    "menu": '<path d="M4 6h16M4 12h16M4 18h16"/>',
    "shield": '<path d="M12 3l8 3v5c0 5-3.500 8.500-8 10-4.500-1.500-8-5-8-10V6z"/><path d="M8.500 12l2.500 2.500 4.500-5"/>',
    "calendar": '<rect x="3" y="5" width="18" height="16" rx="2"/><path d="M3 10h18M8 3v4M16 3v4"/>',
    "scale": '<rect x="3" y="3" width="18" height="18" rx="4"/><path d="M8 9a6 6 0 018 0l-3 2.500"/>',
    "child": '<circle cx="12" cy="6" r="3"/><path d="M7 21l2-7-3-3M17 21l-2-7 3-3M9 11h6v4H9z"/>',
    "smoke": '<rect x="2" y="15" width="15" height="4" rx="1"/><path d="M20 15v4M22 15v4M18 12c0-3-4-2-4-5"/>',
    "pin": '<path d="M12 21s-7-6-7-12a7 7 0 0114 0c0 6-7 12-7 12z"/><circle cx="12" cy="9" r="2.500"/>',
    "compare": '<path d="M7 4L3 8l4 4M3 8h13M17 12l4 4-4 4M21 16H8"/>',
    "bookmark": '<path d="M6 3h12v18l-6-4-6 4z"/>',
    "coins": '<ellipse cx="12" cy="6" rx="8" ry="3"/><path d="M4 6v6c0 1.700 3.600 3 8 3s8-1.300 8-3V6M4 12v6c0 1.700 3.600 3 8 3s8-1.300 8-3v-6"/>',
    "layers": '<path d="M12 3l9 5-9 5-9-5z"/><path d="M3 13l9 5 9-5"/>',
    "pulse": '<path d="M2 12h5l2.500-7 4 14 2.500-7h6"/>',
}


def icon(name, cls=""):
    return Markup(f'<svg class="ic {cls}" viewBox="0 0 24 24" aria-hidden="true">{ICON_PATHS[name]}</svg>')


def _person(x, y, s, shirt, hair, skin="#F2C6B4"):
    return (f'<g transform="translate({x} {y}) scale({s})">'
            f'<path d="M-30 92c0-34 12-52 30-52s30 18 30 52z" fill="{shirt}"/>'
            f'<circle cx="0" cy="18" r="22" fill="{skin}"/>'
            f'<path d="M-23 18c-2-32 48-34 46 0-8-2-16-8-20-14-5 8-16 13-26 14z" fill="{hair}"/>'
            f'<path d="M-7 26q7 6 14 0" stroke="#7A4B5A" stroke-width="2.500" fill="none" stroke-linecap="round"/></g>')


def _cross(x, y, r, fill="#fff", ink="#7A4B5A"):
    return (f'<g transform="translate({x} {y})"><circle r="{r}" fill="{fill}" filter="url(#soft)"/>'
            f'<path d="M{-r*.18} {-r*.55}h{r*.36}v{r*.37}h{r*.37}v{r*.36}h{-r*.37}v{r*.37}h{-r*.36}v{-r*.37}h{-r*.37}v{-r*.36}h{r*.37}z" fill="{ink}"/></g>')


def art(name, cls=""):
    """Page illustrations. Each svg has its own gradient ids."""
    u = f"{name}{uuid.uuid4().hex[:5]}"
    defs = (f'<defs><linearGradient id="{u}a" x1="0" y1="0" x2="1" y2="1"><stop stop-color="#DDB6C1"/><stop offset="1" stop-color="#7A4B5A"/></linearGradient>'
            f'<linearGradient id="{u}b" x1="0" y1="0" x2="0" y2="1"><stop stop-color="#FFFFFF"/><stop offset="1" stop-color="#F6DDD6"/></linearGradient>'
            f'<filter id="soft" x="-40%" y="-40%" width="180%" height="190%"><feDropShadow dx="0" dy="8" stdDeviation="7" flood-color="#3B2A31" flood-opacity=".18"/></filter></defs>')
    A, B = f"url(#{u}a)", f"url(#{u}b)"
    vb = "0 0 240 180"
    if name == "family":
        vb = "0 0 440 380"
        body = (f'<ellipse cx="220" cy="345" rx="175" ry="18" fill="#B78FA1" opacity=".22"/>'
                f'<circle cx="220" cy="190" r="160" fill="#DDB6C1" opacity=".28"/>'
                f'<path d="M220 30l140 48v92c0 88-60 148-140 178-80-30-140-90-140-178V78z" fill="{B}" filter="url(#soft)"/>'
                f'<path d="M220 52l118 40v78c0 74-50 125-118 153-68-28-118-79-118-153V92z" fill="none" stroke="{A}" stroke-width="3" stroke-dasharray="4 8"/>'
                + _person(163, 150, 1.35, A, "#3B2A31") + _person(278, 162, 1.25, "#B78FA1", "#7A4B5A")
                + _person(222, 214, .95, "#E9A99A", "#5A3A44") +
                f'<g class="float">{_cross(72, 110, 30)}</g>'
                f'<g class="float d2" transform="translate(370 245)"><circle r="34" fill="#7A4B5A" filter="url(#soft)"/><path d="M0 16C-30-4-16-24 0-10c16-14 30 6 0 26z" fill="#FFF0E6"/></g>'
                f'<g class="float d3" transform="translate(330 40)"><rect x="0" width="86" height="50" rx="14" fill="#fff" filter="url(#soft)"/><path d="M10 28h18l7-14 11 24 8-10h22" fill="none" stroke="#7A4B5A" stroke-width="3.500" stroke-linecap="round" stroke-linejoin="round"/></g>')
    elif name == "analytics":
        body = (f'<rect x="20" y="22" width="180" height="132" rx="18" fill="{B}" filter="url(#soft)"/>'
                f'<rect x="42" y="100" width="20" height="34" rx="6" fill="#DDB6C1"/><rect x="72" y="78" width="20" height="56" rx="6" fill="#B78FA1"/>'
                f'<rect x="102" y="90" width="20" height="44" rx="6" fill="#DDB6C1"/><rect x="132" y="55" width="20" height="79" rx="6" fill="{A}"/>'
                f'<path d="M44 72l36-22 32 12 42-28" fill="none" stroke="#3B2A31" stroke-width="3" stroke-linecap="round"/>'
                f'<g class="float">{_cross(202, 44, 24)}</g>'
                f'<g class="float d2"><circle cx="190" cy="132" r="26" fill="#fff" stroke="{A}" stroke-width="9"/><path d="M208 150l18 18" stroke="#7A4B5A" stroke-width="10" stroke-linecap="round"/></g>')
    elif name == "profile":
        body = (f'<rect x="34" y="20" width="130" height="150" rx="18" fill="{B}" filter="url(#soft)"/>'
                f'<rect x="72" y="11" width="54" height="20" rx="9" fill="{A}"/>' + _person(99, 42, .62, "#B78FA1", "#3B2A31") +
                '<path d="M54 120h90M54 136h70M54 152h82" stroke="#DDB6C1" stroke-width="7" stroke-linecap="round"/>'
                f'<g class="float" transform="translate(188 62)"><circle r="30" fill="#fff" filter="url(#soft)"/><path d="M0 15C-27-3-14-21 0-9c14-12 27 6 0 24z" fill="{A}"/></g>'
                f'<g class="float d2">{_cross(196, 140, 22, "#7A4B5A", "#fff")}</g>')
    elif name == "brain":
        nodes = [(70, 55), (112, 38), (156, 50), (178, 90), (150, 128), (104, 138), (66, 112), (52, 82), (112, 88)]
        links = "".join(f'<path d="M112 88L{x} {y}" stroke="#B78FA1" stroke-width="2"/>' for x, y in nodes[:-1])
        body = (f'<path d="M70 40c18-24 54-22 66-8 30-12 58 10 56 36 22 16 18 50-6 62 0 30-36 42-58 28-18 18-56 10-58-12-30 2-46-30-30-52-16-22-2-52 30-54z" fill="{B}" filter="url(#soft)"/>'
                + links + "".join(f'<circle class="node" style="animation-delay:{i*.22}s" cx="{x}" cy="{y}" r="{11 if i == 8 else 7}" fill="{A}"/>' for i, (x, y) in enumerate(nodes))
                + '<g class="float" transform="translate(196 134)"><rect x="-22" y="-20" width="44" height="40" rx="10" fill="#3B2A31"/><path d="M-9-8L11 10M11-8L-9 10" stroke="#FFF0E6" stroke-width="4" stroke-linecap="round"/></g>')
    elif name == "step1":
        body = (f'<circle cx="120" cy="90" r="74" fill="#DDB6C1" opacity=".35"/><rect x="58" y="38" width="124" height="104" rx="16" fill="{B}" filter="url(#soft)"/>'
                + _person(96, 58, .58, A, "#3B2A31") + '<path d="M132 70h34M132 88h26M132 106h34" stroke="#B78FA1" stroke-width="7" stroke-linecap="round"/>')
    elif name == "step2":
        body = (f'<circle cx="120" cy="90" r="74" fill="#DDB6C1" opacity=".35"/><g filter="url(#soft)"><path d="M118 62c-30-20-62 2-52 42 8 34 30 50 52 38 22 12 44-4 52-38 10-40-22-62-52-42z" fill="{A}"/></g>'
                '<path d="M118 62c0-18 8-28 22-32" stroke="#3B2A31" stroke-width="5" fill="none" stroke-linecap="round"/><path d="M122 46c6-20 30-20 36-12-8 16-24 20-36 12z" fill="#B78FA1"/>'
                '<path d="M72 106h24l9-18 14 34 10-20h34" fill="none" stroke="#fff" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"/>')
    elif name == "step3":
        body = (f'<circle cx="120" cy="90" r="74" fill="#DDB6C1" opacity=".35"/><g filter="url(#soft)"><circle cx="120" cy="90" r="42" fill="{B}"/></g>'
                f'<g class="spin" style="transform-origin:120px 90px"><circle cx="120" cy="90" r="56" fill="none" stroke="{A}" stroke-width="6" stroke-dasharray="14 10"/></g>'
                '<g font-family="monospace" font-size="17" font-weight="700" fill="#7A4B5A" text-anchor="middle"><text x="120" y="84">0 1 0</text><text x="120" y="106">1 0 1</text></g>')
    elif name == "step4":
        body = (f'<circle cx="120" cy="90" r="74" fill="#DDB6C1" opacity=".35"/>'
                '<path d="M120 40L76 82M120 40l44 42M76 82l-22 46M76 82l24 46M164 82l-24 46M164 82l22 46" stroke="#B78FA1" stroke-width="5"/>'
                f'<g filter="url(#soft)"><circle cx="120" cy="40" r="17" fill="{A}"/><circle cx="76" cy="82" r="14" fill="#B78FA1"/><circle cx="164" cy="82" r="14" fill="#B78FA1"/></g>'
                + "".join(f'<rect x="{x-12}" y="120" width="24" height="24" rx="7" fill="{B}" stroke="#7A4B5A" stroke-width="3"/>' for x in (54, 100, 140, 186)))
    elif name == "step5":
        body = (f'<circle cx="120" cy="90" r="74" fill="#DDB6C1" opacity=".35"/><rect x="72" y="28" width="96" height="124" rx="14" fill="{B}" filter="url(#soft)"/>'
                f'<circle cx="120" cy="70" r="24" fill="{A}"/><text x="120" y="79" font-size="27" font-weight="700" fill="#fff" text-anchor="middle">$</text>'
                '<path d="M90 112h60M90 128h42" stroke="#B78FA1" stroke-width="7" stroke-linecap="round"/>'
                '<g class="float" transform="translate(170 135)"><circle r="21" fill="#3B2A31"/><path d="M-9 0l6 7 12-14" stroke="#FFF0E6" stroke-width="5" fill="none" stroke-linecap="round"/></g>')
    elif name == "empty":
        body = (f'<ellipse cx="120" cy="160" rx="80" ry="10" fill="#B78FA1" opacity=".25"/><rect x="62" y="30" width="116" height="122" rx="16" fill="{B}" filter="url(#soft)"/>'
                '<path d="M82 66h76M82 86h54" stroke="#DDB6C1" stroke-width="8" stroke-linecap="round"/>'
                '<path d="M76 120h24l8-16 14 30 9-14h33" fill="none" stroke="#7A4B5A" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>'
                f'<g class="float">{_cross(176, 38, 22)}</g>')
    else:  # support
        body = (f'<circle cx="120" cy="92" r="72" fill="#DDB6C1" opacity=".35"/>' + _person(108, 46, 1.15, A, "#3B2A31") +
                '<path d="M80 68c0-42 56-42 56 0" fill="none" stroke="#7A4B5A" stroke-width="7"/><rect x="72" y="60" width="14" height="28" rx="7" fill="#7A4B5A"/><rect x="130" y="60" width="14" height="28" rx="7" fill="#7A4B5A"/>'
                f'<g class="float" transform="translate(188 52)"><path d="M-30-24h60v40h-32l-16 14V16h-12z" fill="{B}" filter="url(#soft)"/><circle cx="-12" cy="-4" r="4" fill="#7A4B5A"/><circle cx="2" cy="-4" r="4" fill="#7A4B5A"/><circle cx="16" cy="-4" r="4" fill="#7A4B5A"/></g>')
    return Markup(f'<svg class="art {cls}" viewBox="{vb}" aria-hidden="true" focusable="false">{defs}{body}</svg>')


# --------------------------------------------------------------------------
# Styles
# --------------------------------------------------------------------------
CSS = r"""
:root{--brand:#7A4B5A;--brand2:#B78FA1;--blush:#DDB6C1;--bg:#FFF0E6;--card:#FFFFFF;--glass:rgba(255,255,255,.74);
--input:#FFF8F4;--line:#E8D6D4;--head:#3B2A31;--text:#78666C;--side:#7A4B5A;--shadow:0 14px 38px rgba(59,42,49,.09);--warn:#8A5A12;--warnbg:#FFF4DC;--bad:#9B2C3A}
[data-accent=rosewood]{--brand:#8A4650;--side:#8A4650}[data-accent=plum]{--brand:#65445F;--side:#65445F}[data-accent=terracotta]{--brand:#8C5147;--side:#8C5147}
[data-theme=dark]{--bg:#211A1E;--card:#32262C;--glass:rgba(58,44,51,.78);--input:#2A2025;--line:#514048;--head:#FBEDE8;--text:#D3BFC5;--side:#2D2026;--shadow:0 16px 40px rgba(0,0,0,.34);--warn:#FFD99A;--warnbg:#48371D;--bad:#FFA7B0}
[data-contrast=on]{--text:#33252B;--line:#765762;--card:#fff;--glass:#fff}
[data-contrast=on][data-theme=dark]{--text:#FFFFFF;--line:#C9AEB7;--card:#1D1519;--glass:#1D1519;--bg:#0F0A0C}
html{font-size:100%;scroll-behavior:smooth}html[data-font=small]{font-size:90%}html[data-font=large]{font-size:112%}html[data-font=xlarge]{font-size:125%}
*{box-sizing:border-box}[hidden]{display:none!important}body{margin:0;background:var(--bg);color:var(--text);font:400 .95rem/1.65 "Plus Jakarta Sans",system-ui,-apple-system,"Segoe UI",sans-serif;min-height:100vh}
body:before{content:"";position:fixed;inset:0;z-index:-1;background:radial-gradient(600px 420px at 92% -5%,rgba(221,182,193,.42),transparent 70%),radial-gradient(520px 420px at 18% 108%,rgba(183,143,161,.20),transparent 70%)}
h1,h2,h3,h4{font-family:"Fraunces",Georgia,"Times New Roman",serif;color:var(--head);line-height:1.2;margin:0 0 .5em;font-weight:600}
h1{font-size:clamp(1.8rem,3.4vw,2.7rem)}h2{font-size:1.4rem}h3{font-size:1.08rem}p{margin:0 0 1em}a{color:var(--brand)}[data-theme=dark] a{color:var(--blush)}
.ic{width:1.25em;height:1.25em;fill:none;stroke:currentColor;stroke-width:1.8;stroke-linecap:round;stroke-linejoin:round;flex:none;vertical-align:-.22em}
.art{width:100%;height:auto;display:block;overflow:visible}
.skip{position:absolute;left:-999px}.skip:focus{left:12px;top:12px;z-index:99;background:var(--card);padding:10px 16px;border-radius:10px}
:focus-visible{outline:3px solid var(--brand2);outline-offset:3px}
/* sidebar */
.side{position:fixed;inset:0 auto 0 0;width:264px;background:linear-gradient(185deg,var(--side),color-mix(in srgb,var(--side) 72%,#1d1216));color:#FFF0E6;display:flex;flex-direction:column;overflow-y:auto;z-index:40;transition:width .25s,transform .25s}
.brand{display:flex;gap:12px;align-items:center;padding:22px 20px 14px;color:#FFF0E6!important;text-decoration:none}
.mark{width:42px;height:42px;border-radius:14px;background:linear-gradient(140deg,#FFF0E6,#DDB6C1);color:#7A4B5A;display:grid;place-items:center;font-size:1.3rem;box-shadow:0 0 22px rgba(221,182,193,.55);flex:none}
.brand b{font:700 1.08rem "Fraunces",Georgia,serif;letter-spacing:.09em;display:block}.brand small{font-size:.68rem;opacity:.8;display:block}
.navh{font-size:.64rem;letter-spacing:.18em;opacity:.66;padding:14px 24px 5px;white-space:nowrap}
.side a.nav{display:flex;align-items:center;gap:12px;margin:2px 12px;padding:9px 13px;border-radius:13px;color:#FFF0E6;text-decoration:none;white-space:nowrap;transition:background .2s,transform .2s,box-shadow .2s;position:relative;font-size:.9rem}
.side a.nav:hover{background:rgba(255,240,230,.13);transform:translateX(3px)}
.side a.nav.on{background:#DDB6C1;color:#3B2A31;font-weight:700;box-shadow:0 0 20px rgba(221,182,193,.5)}
.side a.nav.on:after{content:"";position:absolute;right:10px;width:7px;height:7px;border-radius:50%;background:#7A4B5A;box-shadow:0 0 0 4px rgba(122,75,90,.22)}
.side a.sub{margin-left:36px;font-size:.8rem;padding:5px 12px;opacity:.93}.side a.sub .ic{width:1em;height:1em}
.sidefoot{margin:auto 14px 14px;padding:12px;border:1px solid rgba(255,240,230,.2);border-radius:14px;font-size:.72rem;opacity:.85}
.main{margin-left:264px;transition:margin .25s;min-width:0}
[data-sidebar=collapsed] .side{width:78px}[data-sidebar=collapsed] .main{margin-left:78px}
[data-sidebar=collapsed] .side :is(.navh,.label,.brand span.name,.sidefoot,a.sub){display:none}[data-sidebar=collapsed] .side a.nav{justify-content:center}[data-sidebar=collapsed] a.nav.on:after{display:none}[data-sidebar=collapsed] .brand{justify-content:center;padding-inline:0}
.top{position:sticky;top:0;z-index:30;display:flex;align-items:center;gap:14px;padding:12px 28px;background:var(--glass);backdrop-filter:blur(16px);border-bottom:1px solid var(--line)}
.crumb{font-size:.73rem}.title{font:600 1.12rem "Fraunces",Georgia,serif;color:var(--head)}.grow{flex:1}
.iconbtn{width:40px;height:40px;border-radius:13px;border:1px solid var(--line);background:var(--card);color:var(--head);display:grid;place-items:center;cursor:pointer;position:relative;text-decoration:none;padding:0;font-size:1rem}
.iconbtn:hover{box-shadow:0 0 0 4px rgba(183,143,161,.22)}.badge{position:absolute;top:-5px;right:-5px;background:var(--brand);color:#fff;border-radius:20px;font-size:.62rem;min-width:18px;line-height:18px}
.drop{position:relative}.panel{position:absolute;right:0;top:50px;width:min(320px,86vw);max-height:360px;overflow:auto;background:var(--card);border:1px solid var(--line);border-radius:18px;box-shadow:var(--shadow);padding:14px;font-size:.82rem}
.panel[hidden]{display:none}.note{padding:8px 0;border-bottom:1px solid var(--line)}
.content{padding:28px;max-width:1240px;margin:0 auto;animation:rise .45s ease both}
/* cards and controls */
.card{background:var(--glass);border:1px solid var(--line);border-radius:22px;padding:22px;box-shadow:var(--shadow);backdrop-filter:blur(12px);min-width:0}
.lift{transition:transform .25s,box-shadow .25s}.lift:hover{transform:translateY(-4px);box-shadow:0 20px 44px rgba(122,75,90,.2)}
.grid{display:grid;gap:18px}.g2{grid-template-columns:repeat(2,minmax(0,1fr))}.g3{grid-template-columns:repeat(3,minmax(0,1fr))}.g4{grid-template-columns:repeat(4,minmax(0,1fr))}.g21{grid-template-columns:minmax(0,2fr) minmax(0,1fr)}
.mt{margin-top:20px}.row{display:flex;gap:10px;flex-wrap:wrap;align-items:center}.between{justify-content:space-between}.small{font-size:.8rem}.center{text-align:center}
.btn{display:inline-flex;align-items:center;justify-content:center;gap:8px;border:1px solid transparent;border-radius:14px;padding:11px 20px;font:700 .87rem inherit;font-family:inherit;cursor:pointer;text-decoration:none;position:relative;overflow:hidden;transition:transform .2s,box-shadow .2s;background:var(--brand2);color:#2C1D23!important}
.btn:hover{transform:translateY(-2px);box-shadow:0 10px 24px rgba(122,75,90,.26)}
.btn.primary{background:linear-gradient(120deg,var(--brand),color-mix(in srgb,var(--brand) 76%,#B78FA1));color:#fff!important;box-shadow:0 6px 20px rgba(122,75,90,.34)}
.btn.primary:after{content:"";position:absolute;top:0;bottom:0;width:40%;left:-60%;background:linear-gradient(100deg,transparent,rgba(255,255,255,.34),transparent);animation:shine 4.5s infinite}
.btn.ghost{background:var(--card);border-color:var(--line);color:var(--head)!important}.btn.danger{background:var(--card);border-color:var(--bad);color:var(--bad)!important}
.btn.sm{padding:6px 12px;font-size:.77rem;border-radius:10px}.btn[disabled]{opacity:.6;cursor:wait}
.spinner{width:16px;height:16px;border:2.5px solid currentColor;border-right-color:transparent;border-radius:50%;animation:spin .7s linear infinite}
label{font-weight:700;color:var(--head);font-size:.82rem;display:block;margin-bottom:5px}
input,select{width:100%;padding:11px 13px;border-radius:13px;border:1.5px solid var(--line);background:var(--input);color:var(--head);font:inherit;transition:border .2s,box-shadow .2s;min-width:0}
input:focus,select:focus{border-color:var(--brand);box-shadow:0 0 0 4px rgba(183,143,161,.25);outline:none}
input[type=checkbox],input[type=radio]{width:auto;accent-color:var(--brand)}
.field label .ic{margin-right:6px;color:var(--brand2)}.field:focus-within label .ic{animation:pop .5s}
.err{color:var(--bad);font-size:.76rem;min-height:1.2em;display:block}[aria-invalid=true]{border-color:var(--bad)}
.alert{border-radius:14px;padding:12px 16px;margin:10px 0;background:var(--warnbg);color:var(--warn);font-size:.85rem;border:1px solid currentColor}
.pill{display:inline-block;border-radius:30px;padding:3px 11px;background:color-mix(in srgb,var(--blush) 45%,transparent);color:var(--head);font-size:.73rem;font-weight:700}
.tip{display:inline-grid;place-items:center;width:18px;height:18px;border-radius:50%;border:1px solid var(--brand2);background:transparent;color:var(--head);font:700 .68rem inherit;cursor:pointer;margin-left:6px;padding:0}
.pop{background:var(--input);border:1px solid var(--line);border-radius:13px;padding:12px;font-size:.78rem;margin-bottom:8px}.pop[hidden]{display:none}
/* hero */
.hero{display:grid;grid-template-columns:1.1fr .9fr;gap:30px;align-items:center;padding:38px 42px;border-radius:32px;border:1px solid var(--line);background:linear-gradient(135deg,var(--card),color-mix(in srgb,var(--blush) 38%,var(--card)));box-shadow:var(--shadow);position:relative;overflow:hidden}
.hero .art{max-width:430px;margin:auto}.eyebrow{font-size:.7rem;font-weight:800;letter-spacing:.18em;text-transform:uppercase;color:var(--brand)}[data-theme=dark] .eyebrow{color:var(--blush)}
.ecg{width:100%;height:34px;display:block}.ecg path{fill:none;stroke:var(--brand2);stroke-width:2;stroke-dasharray:900;animation:draw 5s linear infinite}
.featureic{width:46px;height:46px;border-radius:16px;display:grid;place-items:center;background:linear-gradient(140deg,var(--blush),var(--brand2));color:#3B2A31;font-size:1.3rem;margin-bottom:12px}
.num{width:34px;height:34px;border-radius:50%;background:var(--brand);color:#fff;display:grid;place-items:center;font-weight:800;flex:none}
/* metrics */
.metric{position:relative;overflow:hidden}.metric:after{content:"";position:absolute;width:120px;height:120px;border-radius:50%;right:-40px;top:-50px;background:radial-gradient(circle,rgba(221,182,193,.75),transparent 70%)}
.metric .v{font:600 clamp(1.3rem,2.2vw,1.85rem) "Fraunces",Georgia,serif;color:var(--head);word-break:break-word}.metric .k{font-size:.74rem;font-weight:700;display:flex;gap:8px;align-items:center}
.chart{height:290px;width:100%;overflow:hidden}.fallback{height:100%;display:flex;flex-direction:column;justify-content:center;gap:7px;overflow:auto;font-size:.74rem}
.fb{display:grid;grid-template-columns:minmax(80px,38%) 1fr auto;gap:8px;align-items:center}.fb i{display:block;height:13px;border-radius:8px;background:linear-gradient(90deg,var(--brand2),var(--brand));min-width:2px}
.empty{text-align:center;padding:30px}.empty .art{max-width:230px;margin:0 auto 8px}
/* guided form */
.wizard{display:grid;grid-template-columns:250px minmax(0,1fr);gap:20px;align-items:start}
.steps{list-style:none;margin:0;padding:0}.steps li{display:flex;gap:11px;align-items:center;padding:9px 0;font-weight:700;font-size:.83rem}
.steps li span{width:32px;height:32px;border-radius:11px;border:1.5px solid var(--line);display:grid;place-items:center;background:var(--input);flex:none}
.steps li.on span{background:var(--brand);color:#fff;border-color:var(--brand);box-shadow:0 0 16px rgba(183,143,161,.8)}.steps li.done span{background:var(--blush);color:#3B2A31}
.bar{height:8px;border-radius:9px;background:var(--line);overflow:hidden;margin-bottom:18px}.bar i{display:block;height:100%;width:33%;background:linear-gradient(90deg,var(--brand2),var(--brand));transition:width .4s}
fieldset{border:0;padding:0;margin:0;min-width:0}fieldset.hide{display:none}fieldset:not(.hide){animation:slide .35s ease both}legend{font:600 1.3rem "Fraunces",Georgia,serif;color:var(--head);margin-bottom:14px}
.seg{display:flex;gap:10px}.seg label{flex:1;margin:0;cursor:pointer}.seg input{position:absolute;opacity:0}.seg span{display:block;text-align:center;padding:11px;border-radius:13px;border:1.5px solid var(--line);background:var(--input);transition:.2s}
.seg input:checked+span{background:var(--blush);color:#3B2A31;border-color:var(--brand);box-shadow:0 0 14px rgba(183,143,161,.55)}.seg input:focus-visible+span{outline:3px solid var(--brand2)}
/* result: member-card style */
.policy{margin-top:22px;border-radius:28px;overflow:hidden;border:1px solid var(--line);background:var(--card);box-shadow:0 0 0 4px rgba(221,182,193,.28),0 26px 60px rgba(122,75,90,.24);animation:reveal .7s cubic-bezier(.2,.8,.2,1) both}
.policy .head{background:linear-gradient(125deg,#3B2A31,var(--brand));color:#FFF0E6;padding:26px 30px;position:relative;overflow:hidden}
.policy .head:after{content:"";position:absolute;top:-60%;bottom:-60%;width:90px;transform:rotate(18deg);left:-20%;background:linear-gradient(90deg,transparent,rgba(255,240,230,.2),transparent);animation:shine 5s infinite}
.policy .amount{font:600 clamp(2.1rem,6vw,3.6rem) "Fraunces",Georgia,serif;text-shadow:0 0 26px rgba(221,182,193,.65);word-break:break-word}
.policy .tear{height:0;border-top:2px dashed var(--line)}.policy .body{padding:22px 30px}
.facts{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px}.facts div{background:var(--input);border:1px solid var(--line);border-radius:14px;padding:10px 13px}.facts small{display:block;font-size:.69rem}.facts b{color:var(--head)}
.skel{height:190px;border-radius:24px;margin-top:22px;background:linear-gradient(100deg,var(--line) 30%,var(--card) 50%,var(--line) 70%);background-size:300% 100%;animation:skel 1.2s infinite linear}
table.tight th,table.tight td{padding-inline:5px}table.wrap td{white-space:normal!important}table{width:100%;border-collapse:collapse;font-size:.81rem}th,td{text-align:left;padding:10px 9px;border-bottom:1px solid var(--line);white-space:nowrap}th{color:var(--head);font-size:.72rem}tbody tr:hover{background:color-mix(in srgb,var(--blush) 18%,transparent)}.scroll{overflow-x:auto}
.diff{background:color-mix(in srgb,var(--blush) 42%,transparent);font-weight:700;color:var(--head)}
.themecard{cursor:pointer;margin:0}.themecard input{position:absolute;opacity:0}.themecard div{border:2px solid var(--line);border-radius:16px;padding:8px;text-align:center;transition:.2s}.themecard input:checked+div{border-color:var(--brand);box-shadow:0 0 18px rgba(183,143,161,.65)}.themecard input:focus-visible+div{outline:3px solid var(--brand2)}
.mini{height:62px;border-radius:10px;display:flex;overflow:hidden;margin-bottom:6px}.mini i{width:24%;background:#7A4B5A}.mini b{flex:1;margin:10px;border-radius:7px;background:#fff}
.swatch{width:38px;height:38px;border-radius:50%;display:block;margin:0 auto 4px}
.switch{display:flex;justify-content:space-between;align-items:center;gap:12px;padding:10px 0;border-bottom:1px solid var(--line)}.switch label{margin:0}
.switch input{appearance:none;width:46px;height:26px;border-radius:20px;background:var(--line);position:relative;cursor:pointer;padding:0;flex:none}.switch input:after{content:"";position:absolute;width:20px;height:20px;border-radius:50%;background:#fff;top:1.5px;left:2px;transition:.2s;box-shadow:0 1px 4px #0004}.switch input:checked{background:var(--brand)}.switch input:checked:after{left:21px}
details{border-bottom:1px solid var(--line);padding:12px 0}summary{cursor:pointer;font-weight:700;color:var(--head)}details p{margin:9px 0 0}
.flow{display:flex;gap:8px;flex-wrap:wrap;align-items:center}.flow span{padding:10px 14px;border-radius:13px;background:var(--input);border:1px solid var(--line);font-weight:700;color:var(--head);font-size:.8rem}
.stepcard{display:grid;grid-template-columns:70px minmax(0,1fr) 240px;gap:20px;align-items:center}
.toasts{position:fixed;right:18px;bottom:18px;z-index:90;display:flex;flex-direction:column;gap:10px;max-width:min(360px,92vw)}
.toast{background:var(--card);color:var(--head);border:1px solid var(--line);border-left:5px solid var(--brand);border-radius:14px;padding:12px 16px;box-shadow:var(--shadow);animation:rise .3s both;font-size:.85rem}.toast.error{border-left-color:var(--bad)}.toast.warning{border-left-color:#C68A2B}
dialog{border:1px solid var(--line);border-radius:22px;background:var(--card);color:var(--text);padding:24px;width:min(440px,92vw);box-shadow:var(--shadow)}dialog::backdrop{background:rgba(34,20,26,.55);backdrop-filter:blur(3px)}
.float{animation:float 5s ease-in-out infinite}.float.d2{animation-delay:-1.7s}.float.d3{animation-delay:-3.2s}.node{animation:blink 2.4s infinite}.spin{animation:spin 16s linear infinite}
.hover-zoom .art{transition:transform .35s}.hover-zoom:hover .art{transform:scale(1.06)}
.reveal{opacity:0;transform:translateY(18px);transition:opacity .55s,transform .55s}.reveal.in{opacity:1;transform:none}
.scrim{display:none}.burger{display:none}
@keyframes float{50%{translate:0 -9px}}@keyframes rise{from{opacity:0;translate:0 12px}}@keyframes slide{from{opacity:0;transform:translateX(18px)}}
@keyframes reveal{from{opacity:0;transform:translateY(28px) scale(.97)}}@keyframes shine{0%,60%{left:-60%}100%{left:130%}}@keyframes spin{to{rotate:360deg}}
@keyframes draw{from{stroke-dashoffset:900}to{stroke-dashoffset:-900}}@keyframes blink{50%{opacity:.45}}@keyframes pop{50%{transform:scale(1.35)}}@keyframes skel{to{background-position:-300% 0}}
@media(max-width:1080px){.g4{grid-template-columns:repeat(2,minmax(0,1fr))}.g21,.g3{grid-template-columns:minmax(0,1fr)}.wizard{grid-template-columns:minmax(0,1fr)}.wizard aside .art{display:none}.stepcard{grid-template-columns:50px minmax(0,1fr)}.stepcard .art{grid-column:1/-1;max-width:240px;margin:auto}}
@media(max-width:820px){.side{transform:translateX(-102%);width:264px!important}.side.open{transform:none}.main{margin-left:0!important}.burger{display:grid}.collapse{display:none}
.side.open~.scrim{display:block;position:fixed;inset:0;background:rgba(30,18,23,.5);z-index:35}
[data-sidebar=collapsed] .side :is(.navh,.label,.brand span.name,.sidefoot){display:revert}[data-sidebar=collapsed] .side a.nav{justify-content:flex-start}[data-sidebar=collapsed] .side a.sub{display:flex}
.content{padding:16px}.top{padding:10px 14px;gap:9px}.date,.crumb,.avatar{display:none}.g2,.hero{grid-template-columns:minmax(0,1fr)}.hero{padding:24px 20px}.facts{grid-template-columns:repeat(2,minmax(0,1fr))}.policy .head,.policy .body{padding:20px}}
@media(max-width:500px){.g4,.facts{grid-template-columns:minmax(0,1fr)}.seg{flex-direction:column}}
[data-motion=on] *,[data-motion=on] *:before,[data-motion=on] *:after{animation:none!important;transition:none!important;scroll-behavior:auto!important}
[data-motion=on] .reveal{opacity:1;transform:none}
@media(prefers-reduced-motion:reduce){*,*:before,*:after{animation:none!important;transition:none!important;scroll-behavior:auto!important}.reveal{opacity:1;transform:none}}
@media print{.side,.top,.toasts{display:none}.main{margin:0}}
"""

# --------------------------------------------------------------------------
# Browser script
# --------------------------------------------------------------------------
JS = r"""
(function(){
'use strict';
const root=document.documentElement, $=(s,c)=>(c||document).querySelector(s), $$=(s,c)=>Array.from((c||document).querySelectorAll(s));
const csrf=$('meta[name=csrf]').content;
const reduced=()=>root.dataset.motion==='on'||matchMedia('(prefers-reduced-motion: reduce)').matches;
const esc=v=>String(v).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const cap=v=>v.charAt(0).toUpperCase()+v.slice(1);
const store={get(k){try{return sessionStorage.getItem(k)}catch(e){return null}},set(k,v){try{sessionStorage.setItem(k,v)}catch(e){}},del(k){try{sessionStorage.removeItem(k)}catch(e){}}};

/* time zone for server-side dates */
const tz=String(-new Date().getTimezoneOffset());
if(!document.cookie.split('; ').includes('tz='+tz)){
  document.cookie='tz='+tz+';path=/;max-age=31536000;SameSite=Lax';
  if(document.body.dataset.dated==='1' && !store.get('tzr') && document.cookie.includes('tz='+tz)){store.set('tzr','1');location.reload();}
}

function toast(msg,kind){
  if(document.body.dataset.notify==='off' && kind!=='error')return;
  if(kind==='success'&&document.body.dataset.notifySuccess==='off')return;
  if(kind==='warning'&&document.body.dataset.notifyWarning==='off')return;
  const t=document.createElement('div');t.className='toast '+(kind||'success');t.textContent=msg;
  $('.toasts').appendChild(t);setTimeout(()=>t.remove(),5500);
}
function later(msg,kind){store.set('toast',JSON.stringify([msg,kind||'success']));}
const pending=store.get('toast');if(pending){store.del('toast');const p=JSON.parse(pending);toast(p[0],p[1]);}

async function api(url,body){
  let res,data;
  try{res=await fetch(url,{method:'POST',headers:{'Content-Type':'application/json','X-CSRF-Token':csrf},body:JSON.stringify(body||{})});
      data=await res.json();}
  catch(e){throw {error:'Could not reach the server. Check your connection and try again.'};}
  if(!res.ok||!data.ok)throw data;
  return data;
}
function ask(title,message,yes){
  return new Promise(done=>{
    const d=$('#confirm');$('#ctitle').textContent=title;$('#cmsg').textContent=message;$('#cyes').textContent=yes||'Delete';
    d.returnValue='';d.showModal();d.addEventListener('close',()=>done(d.returnValue==='yes'),{once:true});
  });
}
function busy(btn,on){
  if(on){btn.dataset.html=btn.innerHTML;btn.disabled=true;btn.innerHTML='<span class="spinner"></span> Working';}
  else{btn.disabled=false;btn.innerHTML=btn.dataset.html;}
}

/* theme */
function applyTheme(choice){
  root.dataset.themeChoice=choice;
  root.dataset.theme=choice==='system'?(matchMedia('(prefers-color-scheme: dark)').matches?'dark':'light'):choice;
  drawCharts();
}
matchMedia('(prefers-color-scheme: dark)').addEventListener('change',()=>{if(root.dataset.themeChoice==='system')applyTheme('system');});

/* shell */
const side=$('.side');
$('.burger').addEventListener('click',()=>side.classList.add('open'));
$('.scrim').addEventListener('click',()=>side.classList.remove('open'));
document.addEventListener('keydown',e=>{if(e.key==='Escape'){side.classList.remove('open');$$('.panel').forEach(p=>p.hidden=true);}});
$('.collapse').addEventListener('click',async()=>{
  const v=root.dataset.sidebar==='collapsed'?'open':'collapsed';root.dataset.sidebar=v;
  setTimeout(drawCharts,300);
  try{await api('/api/settings',{sidebar:v});}catch(e){toast(e.error,'error');}
});
$('#curtoggle').addEventListener('click',async e=>{
  try{await api('/api/settings',{currency:e.currentTarget.dataset.next});location.reload();}catch(x){toast(x.error,'error');}
});
const bell=$('#bell'),panel=$('#notes');
bell.addEventListener('click',async e=>{
  e.stopPropagation();panel.hidden=!panel.hidden;bell.setAttribute('aria-expanded',String(!panel.hidden));
  const b=$('.badge',bell);if(!panel.hidden&&b){try{await api('/api/notifications/read');b.remove();}catch(x){toast(x.error,'error');}}
});
document.addEventListener('click',e=>{if(!panel.contains(e.target))panel.hidden=true;});
const today=$('.date');if(today)today.textContent=new Date().toLocaleDateString(undefined,{weekday:'short',day:'numeric',month:'short',year:'numeric'});

/* reveal and counters */
const seen=new IntersectionObserver(es=>es.forEach(e=>{if(e.isIntersecting){e.target.classList.add('in');seen.unobserve(e.target);}}),{threshold:.08});
$$('.reveal').forEach(el=>seen.observe(el));
$$('[data-count]').forEach(el=>{
  const end=Number(el.dataset.count),final=el.textContent;const inr=el.dataset.cur==='inr';if(reduced()||!end)return;
  const style=el.dataset.style||'int';let start=null;
  const fmt=v=>{if(style==='int')return Math.round(v).toLocaleString('en-US');
    const d=style==='whole'?0:2,n=Math.abs(v).toLocaleString(inr?'en-IN':'en-US',{minimumFractionDigits:d,maximumFractionDigits:d});
    return (v<0?'-':'')+(style==='code'?(inr?'INR ':'USD '):(inr?'₹':'$'))+n;};
  requestAnimationFrame(function step(t){start=start||t;const p=Math.min((t-start)/900,1);
    el.textContent=p<1?fmt(end*(1-Math.pow(1-p,3))):final;if(p<1)requestAnimationFrame(step);});
});

/* charts: Plotly when available, plain bars otherwise */
const specs=$('#charts')?JSON.parse($('#charts').textContent):[];
function drawCharts(){
  const css=getComputedStyle(root),ink=css.getPropertyValue('--text').trim(),line=css.getPropertyValue('--line').trim(),brand=css.getPropertyValue('--brand').trim();
  specs.forEach(s=>{
    const el=document.getElementById(s.id);if(!el)return;
    const money=s.unit==='usd'||s.unit==='inr',sym=s.unit==='inr'?'₹':'$',loc=s.unit==='inr'?'en-IN':'en-US';
    if(window.Plotly){try{
      const trace={x:s.x,y:s.y,customdata:s.y.map(v=>Number(v).toLocaleString(loc,{maximumFractionDigits:2})),hovertemplate:'%{x}<br>'+(money?sym+'%{customdata}':'%{y}')+'<extra></extra>'};
      if(s.type==='line'){Object.assign(trace,{type:'scatter',mode:'lines+markers',line:{color:brand,width:3,shape:'spline',smoothing:.6},marker:{size:8,color:'#B78FA1'},fill:'tozeroy',fillcolor:'rgba(183,143,161,.16)'});}
      else if(s.type==='donut'){Object.assign(trace,{type:'pie',labels:s.x,values:s.y,hole:.62,marker:{colors:[brand,'#B78FA1','#DDB6C1','#3B2A31']},hovertemplate:'%{label}: %{value}<extra></extra>'});delete trace.x;delete trace.y;}
      else{Object.assign(trace,{type:'bar',marker:{color:s.y.map((_,i)=>[brand,'#B78FA1','#DDB6C1','#9A6A7A'][i%4])}});}
      Plotly.react(el,[trace],{paper_bgcolor:'rgba(0,0,0,0)',plot_bgcolor:'rgba(0,0,0,0)',font:{color:ink,size:11},margin:{l:58,r:12,t:10,b:54},
        xaxis:{type:s.type==='line'?'date':'category',automargin:true,gridcolor:line},yaxis:{title:{text:s.ytitle||''},gridcolor:line,rangemode:'tozero',automargin:true,tickprefix:money?sym:''},
        showlegend:s.type==='donut',legend:{orientation:'h'},transition:{duration:reduced()?0:500}},{responsive:true,displaylogo:false,displayModeBar:false});
      return;}catch(e){console.warn('Plotly failed, using simple bars',e);}
    }
    {
      const max=Math.max.apply(null,s.y.map(Math.abs))||1;
      el.innerHTML='<div class="fallback" role="img" aria-label="Bar chart">'+s.x.map((x,i)=>{
        const label=s.type==='line'?new Date(x).toLocaleString():x, val=money?sym+Number(s.y[i]).toLocaleString(loc,{maximumFractionDigits:0}):s.y[i];
        return '<div class="fb" title="'+esc(label)+': '+esc(val)+'"><span>'+esc(label)+'</span><span><i style="width:'+(Math.abs(s.y[i])/max*100)+'%"></i></span><b>'+esc(val)+'</b></div>';}).join('')+'</div>';
    }
  });
}
drawCharts();

/* profile form helpers */
const FIELDS=['age','sex','bmi','children','smoker','region'];
function readForm(f){const d={},fd=new FormData(f);FIELDS.forEach(k=>d[k]=(fd.get(k)||'').toString().trim());return d;}
function checkField(f,k){
  const v=readForm(f)[k],el=f.elements[k];let msg='';
  const node=el.length&&!el.tagName?el[0]:el;
  if(v===''){msg='This field is required.';}
  else if(node.type==='number'){const n=Number(v),lo=Number(node.min),hi=Number(node.max);
    if(!isFinite(n))msg='Enter a number.';else if(n<lo||n>hi)msg='Use a value from '+lo+' to '+hi+'.';else if(k!=='bmi'&&!Number.isInteger(n))msg='Use a whole number.';}
  setError(f,k,msg);return !msg;
}
function setError(f,k,msg){
  const box=$('[data-err="'+k+'"]',f);if(box)box.textContent=msg||'';
  $$('[name="'+k+'"]',f).forEach(n=>n.setAttribute('aria-invalid',msg?'true':'false'));
}
function showErrors(f,errors){Object.keys(errors||{}).forEach(k=>setError(f,k,errors[k]));}
$$('.tip').forEach(b=>b.addEventListener('click',()=>{const p=document.getElementById(b.getAttribute('aria-controls'));p.hidden=!p.hidden;b.setAttribute('aria-expanded',String(!p.hidden));}));
function bmiLive(){const i=$('#bmi'),o=$('#bmiband');if(!i||!o)return;const n=Number(i.value);
  o.textContent=!i.value||!(n>0)?'':n<18.5?'Underweight band':n<25?'Healthy weight band':n<30?'Overweight band':'Obesity band';}
if($('#bmi')){$('#bmi').addEventListener('input',bmiLive);bmiLive();}

/* guided prediction */
const wiz=$('#wizard');
if(wiz){
  const sets=$$('fieldset',wiz),lis=$$('.steps li'),back=$('#back'),next=$('#next'),go=$('#go'),out=$('#result');
  const groups=[['age','sex'],['bmi','children','smoker'],['region']];let step=0,key=null,sending=false;
  const newKey=()=>Date.now().toString(36)+'-'+Math.random().toString(36).slice(2,10);
  function show(n,focus){
    step=n;sets.forEach((s,i)=>s.classList.toggle('hide',i!==n));
    lis.forEach((l,i)=>{l.className=i===n?'on':i<n?'done':'';if(i===n)l.setAttribute('aria-current','step');else l.removeAttribute('aria-current');});
    $('.bar i').style.width=((n+1)/3*100)+'%';$('#stepno').textContent='Step '+(n+1)+' of 3';
    back.hidden=n===0;next.hidden=n===2;go.hidden=n!==2;
    if(focus){const x=$('input,select',sets[n]);if(x)x.focus();}
  }
  const valid=n=>groups[n].map(k=>checkField(wiz,k)).every(Boolean);
  next.addEventListener('click',()=>{if(valid(step))show(step+1,true);else toast('Please correct the highlighted fields.','error');});
  back.addEventListener('click',()=>show(step-1,true));
  wiz.addEventListener('input',e=>{key=null;if(e.target.name)setError(wiz,e.target.name,'');});
  $('#reset').addEventListener('click',()=>{wiz.reset();$$('input[type=number]',wiz).forEach(i=>i.value='');$$('input[type=radio]',wiz).forEach(i=>i.checked=false);$('select',wiz).value='';FIELDS.forEach(k=>setError(wiz,k,''));out.innerHTML='';key=null;bmiLive();show(0,true);});
  wiz.addEventListener('submit',async e=>{
    e.preventDefault();if(sending)return;
    if(step<2){next.click();return;}
    for(let i=0;i<3;i++){if(!valid(i)){show(i);toast('Please correct the highlighted fields.','error');return;}}
    sending=true;busy(go,true);out.innerHTML='<div class="skel" aria-label="Calculating"></div>';
    key=key||newKey();
    try{
      const d=await api('/api/predict',Object.assign(readForm(wiz),{request_key:key}));
      render(d);toast(d.invalid?'The model returned an invalid negative value.':'Prediction saved to your history.',d.invalid?'warning':'success');
    }catch(err){out.innerHTML='<div class="alert" role="alert">'+esc(err.error||'Prediction failed.')+'</div>';showErrors(wiz,err.errors);toast(err.error||'Prediction failed.','error');}
    sending=false;busy(go,false);
  });
  function render(d){
    const i=d.inputs, facts=[['Age',i.age],['Gender',cap(i.sex)],['BMI',i.bmi+' ('+d.bmi_band+')'],['Children',i.children],['Smoker',cap(i.smoker)],['Region',cap(i.region)]];
    out.innerHTML='<section class="policy" aria-live="polite"><div class="head"><div class="row between"><span>INSURAVISTA estimate card</span><span class="small">'+esc(d.id)+'</span></div>'+
      '<p style="margin:14px 0 0">'+(d.invalid?'Model output (not a valid cost)':'Estimated insurance charges')+'</p><div class="amount">'+esc(d.formatted)+'</div>'+(d.reference?'<div>'+(d.currency==='inr'?'Original model prediction':'Converted')+': <b>'+esc(d.reference)+'</b></div>':'')+'<div class="small">'+esc(d.when)+' &middot; XGBoost Regressor</div></div>'+
      '<div class="tear"></div><div class="body">'+(d.invalid?'<div class="alert" role="alert"><b>Invalid result.</b> The model returned a negative amount, which cannot be an insurance charge. It is shown unchanged and should not be used.</div>':'')+
      d.warnings.map(w=>'<div class="alert">'+esc(w)+'</div>').join('')+
      '<div class="facts">'+facts.map(f=>'<div><small>'+f[0]+'</small><b>'+esc(f[1])+'</b></div>').join('')+'</div>'+
      (d.stale?'<div class="alert"><b>Rate not live.</b> The rate service was unreachable, so the last saved rate was used.</div>':'')+
      '<p class="small mt">'+esc(d.rate_line)+'<br>Currency conversion does not change the model prediction. A model estimate for education, not an insurance quote.</p><div class="row">'+
      '<a class="btn primary" href="/report/'+encodeURIComponent(d.id)+'.pdf">Download PDF</a><button type="button" class="btn" id="copy">Copy result</button>'+
      '<a class="btn ghost" href="/history/'+encodeURIComponent(d.id)+'">View details</a><button type="button" class="btn ghost" id="again">New prediction</button></div></div></section>';
    $('#copy').addEventListener('click',()=>copyText('INSURAVISTA '+d.id+': '+(d.invalid?'invalid model output ':'estimated insurance charges ')+d.formatted+(d.reference?' (also '+d.reference+'). '+d.rate_line+'.':'.')+' Inputs: '+facts.map(f=>f[0]+' '+f[1]).join(', ')+'. Model estimate, not a quote.'));
    $('#again').addEventListener('click',()=>$('#reset').click());
    out.scrollIntoView({behavior:reduced()?'auto':'smooth',block:'start'});
  }
  show(0,false);
}
function copyText(text){
  const old=()=>{const a=document.createElement('textarea');a.value=text;document.body.appendChild(a);a.select();let ok=false;try{ok=document.execCommand('copy')}catch(e){}a.remove();ok?toast('Result copied.'):toast('Copy is blocked by this browser.','error');};
  if(navigator.clipboard&&window.isSecureContext)navigator.clipboard.writeText(text).then(()=>toast('Result copied.'),old);else old();
}
$$('[data-copy]').forEach(b=>b.addEventListener('click',()=>copyText(b.dataset.copy)));

/* what-if */
const wf=$('#whatif');
if(wf){
  const A=$('#formA'),B=$('#formB'),out=$('#wresult'),run=$('#run');
  $('#copyAB').addEventListener('click',()=>{const d=readForm(A);FIELDS.forEach(k=>{B.elements[k].value=d[k];setError(B,k,'');});toast('Profile A copied into Profile B.');});
  wf.addEventListener('click',e=>{
    const t=e.target.closest('[data-toggle]');if(!t)return;
    const k=t.dataset.toggle,d=readForm(A);FIELDS.forEach(x=>B.elements[x].value=d[x]);
    if(k==='smoker')B.elements.smoker.value=d.smoker==='yes'?'no':'yes';
    if(k==='bmi'&&d.bmi)B.elements.bmi.value=Math.min(70,Number(d.bmi)+5).toFixed(1);
    if(k==='age'&&d.age)B.elements.age.value=Math.min(120,Number(d.age)+10);
    compare();
  });
  $$('select[data-load]',wf).forEach(s=>s.addEventListener('change',()=>{
    if(!s.value)return;const p=JSON.parse(s.value),f=s.dataset.load==='A'?A:B;FIELDS.forEach(k=>{f.elements[k].value=p[k];setError(f,k,'');});}));
  async function compare(){
    const ok=[A,B].map(f=>FIELDS.map(k=>checkField(f,k)).every(Boolean)).every(Boolean);
    if(!ok){toast('Complete both profiles first.','error');return;}
    busy(run,true);out.innerHTML='<div class="skel"></div>';
    try{
      const d=await api('/api/whatif',{a:readForm(A),b:readForm(B)});
      const max=Math.max(Math.abs(d.a.shown),Math.abs(d.b.shown))||1;
      const card=(n,r)=>'<div class="card lift"><span class="pill">Profile '+n+'</span><h2 style="margin-top:10px">'+esc(r.formatted)+'</h2>'+(r.reference?'<p>'+esc(r.reference)+'</p>':'')+
        (r.value<0?'<div class="alert">Invalid negative model output.</div>':'')+r.warnings.map(w=>'<div class="alert">'+esc(w)+'</div>').join('')+
        '<p class="small">'+FIELDS.map(k=>d.labels[k]+': <b>'+esc(cap(String(r.inputs[k])))+'</b>'+(d.changed.includes(k)?' <span class="pill">changed</span>':'')).join('<br>')+'</p></div>';
      const bar=(n,r)=>'<div class="fb"><span>Profile '+n+'</span><span><i style="width:'+(Math.abs(r.shown)/max*100)+'%"></i></span><b>'+esc(r.formatted)+'</b></div>';
      out.innerHTML='<div class="grid g2 mt">'+card('A',d.a)+card('B',d.b)+'</div><div class="card mt"><h3>Difference (B minus A)</h3><h2>'+esc(d.difference)+'</h2>'+(d.difference_reference?'<p>'+esc(d.difference_reference)+'</p>':'')+'<p class="small">'+esc(d.rate_line)+'. Both profiles use the same rate.</p>'+
        (d.percent===null?'':'<p>'+esc(d.percent)+' relative to Profile A</p>')+'<div class="fallback" style="height:auto">'+bar('A',d.a)+bar('B',d.b)+'</div>'+
        (window.Plotly?'<div id="wchart" class="chart mt"></div>':'')+
        '<p class="small mt">Both values are outputs of the same trained model. A difference shows how the model responds to these two input sets. It does not prove that any single factor causes a real-world price change.</p></div>';
      if(window.Plotly){specs.length=0;specs.push({id:'wchart',type:'bar',unit:d.currency,x:['Profile A','Profile B'],y:[d.a.shown,d.b.shown]});drawCharts();}
      toast('Comparison ready.');
    }catch(err){out.innerHTML='<div class="alert" role="alert">'+esc(err.error||'Comparison failed.')+'</div>';if(err.errors){showErrors(A,err.errors.a);showErrors(B,err.errors.b);}toast(err.error||'Comparison failed.','error');}
    busy(run,false);
  }
  run.addEventListener('click',compare);
}

/* saved profiles */
const pf=$('#profileform');
if(pf){
  pf.addEventListener('submit',async e=>{
    e.preventDefault();const btn=$('#savep');
    if(!FIELDS.map(k=>checkField(pf,k)).every(Boolean)){toast('Please correct the highlighted fields.','error');return;}
    busy(btn,true);
    try{const id=pf.dataset.id;await api(id?'/api/profiles/'+id:'/api/profiles',Object.assign(readForm(pf),{name:pf.elements.name.value}));
      later(id?'Profile updated.':'Profile saved.');location.href='/profiles';}
    catch(err){showErrors(pf,err.errors);toast(err.error||'Could not save.','error');busy(btn,false);}
  });
}

/* delete actions */
document.addEventListener('click',async e=>{
  const b=e.target.closest('[data-delete]');if(!b)return;
  if(!await ask(b.dataset.title,b.dataset.message))return;
  busy(b,true);
  try{await api(b.dataset.delete,{confirm:true});later(b.dataset.done||'Deleted.');if(b.dataset.next)location.href=b.dataset.next;else location.reload();}
  catch(err){toast(err.error||'Delete failed.','error');busy(b,false);}
});

/* compare picker */
const cf=$('#pick');
if(cf){const boxes=$$('input[name=pick]');
  boxes.forEach(c=>c.addEventListener('change',()=>{if(boxes.filter(x=>x.checked).length>2){c.checked=false;toast('Select exactly two records.','warning');}}));
  cf.addEventListener('click',()=>{const s=boxes.filter(x=>x.checked);if(s.length!==2){toast('Select exactly two records to compare.','warning');return;}
    location.href='/compare?a='+encodeURIComponent(s[1].value)+'&b='+encodeURIComponent(s[0].value);});}
$$('form[data-auto] select').forEach(s=>s.addEventListener('change',()=>s.form.submit()));

/* settings */
const sf=$('#settingsform');
if(sf){sf.addEventListener('submit',e=>e.preventDefault());
  sf.addEventListener('change',async e=>{
    const el=e.target,k=el.name;if(!k)return;const v=el.type==='checkbox'?(el.checked?'on':'off'):el.value;
    try{await api('/api/settings',{[k]:v});
      if(k==='theme')applyTheme(v);
      else if(k==='accent'){root.dataset.accent=v;}
      else if(k==='font_size')root.dataset.font=v;
      else if(k==='reduced_motion')root.dataset.motion=v;
      else if(k==='high_contrast')root.dataset.contrast=v;
      else if(k==='notify_enabled')document.body.dataset.notify=v;
      else if(k==='notify_success')document.body.dataset.notifySuccess=v;
      else if(k==='notify_warning')document.body.dataset.notifyWarning=v;
      if(k==='currency'){later('Setting saved.');location.reload();return;}
      toast('Setting saved.');}
    catch(err){toast(err.error||'Could not save the setting.','error');}
  });
  $('#resetset').addEventListener('click',async()=>{if(!await ask('Reset settings?','All preferences return to their defaults. History and profiles are kept.','Reset'))return;
    try{await api('/api/settings/reset');later('Settings reset.');location.reload();}catch(err){toast(err.error,'error');}});
}
if(root.dataset.themeChoice==='system')applyTheme('system');
})();
"""

# --------------------------------------------------------------------------
# Templates
# --------------------------------------------------------------------------
T = {}

T["base.html"] = """<!doctype html>
<html lang="en" data-theme="{{ 'light' if prefs.theme=='system' else prefs.theme }}" data-theme-choice="{{ prefs.theme }}" data-accent="{{ prefs.accent }}" data-font="{{ prefs.font_size }}" data-motion="{{ prefs.reduced_motion }}" data-contrast="{{ prefs.high_contrast }}" data-sidebar="{{ prefs.sidebar }}">
<head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><meta name="csrf" content="{{ csrf }}">
<title>{{ title }} | INSURAVISTA</title>
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Crect width='32' height='32' rx='9' fill='%237A4B5A'/%3E%3Cpath d='M13 7h6v6h6v6h-6v6h-6v-6H7v-6h6z' fill='%23FFF0E6'/%3E%3C/svg%3E">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600;9..144,700&family=Plus+Jakarta+Sans:wght@400;600;700;800&display=swap" rel="stylesheet">
<style>{{ css }}</style></head>
<body data-dated="{{ '1' if dated else '0' }}" data-notify="{{ prefs.notify_enabled }}" data-notify-success="{{ prefs.notify_success }}" data-notify-warning="{{ prefs.notify_warning }}">
<a class="skip" href="#main">Skip to content</a>
<nav class="side" aria-label="Main navigation">
 <a class="brand" href="{{ url_for('home') }}"><span class="mark">{{ icon('shield') }}</span><span class="name"><b>INSURAVISTA</b><small>Health cost intelligence</small></span></a>
 {% macro link(ep, ic, label, sub=False) %}<a class="nav {{ 'sub' if sub }} {{ 'on' if active==ep }}" href="{{ url_for(ep) }}" title="{{ label }}" {% if active==ep %}aria-current="page"{% endif %}>{{ icon(ic) }}<span class="label">{{ label }}</span></a>{% endmacro %}
 <div class="navh">MAIN MENU</div>
 {{ link('dashboard','dashboard','Dashboard') }}{{ link('home','home','Home') }}
 {{ link('predict','predict','Cost Prediction') }}{{ link('whatif','compare','What-if Analysis',True) }}{{ link('profiles','bookmark','Saved Profiles',True) }}
 {{ link('history','history','Prediction History') }}{{ link('compare','layers','Cost Comparison',True) }}
 {{ link('analytics','analytics','Analytics') }}
 <div class="navh">INFORMATION</div>{{ link('about','model','About Model') }}{{ link('how','workflow','How It Works') }}
 <div class="navh">PREFERENCES</div>{{ link('settings_page','settings','Settings') }}{{ link('help_page','help','Help & Support') }}
 <div class="sidefoot">Educational estimates only. Not an insurance quote.</div>
</nav><div class="scrim"></div>
<div class="main">
 <header class="top">
  <button class="iconbtn burger" aria-label="Open menu">{{ icon('menu') }}</button>
  <button class="iconbtn collapse" aria-label="Collapse or expand sidebar">{{ icon('menu') }}</button>
  <div><div class="crumb"><a href="{{ url_for('home') }}">INSURAVISTA</a> / {{ title }}</div><div class="title">{{ title }}</div></div>
  <div class="grow"></div><span class="date small"></span>
  <div class="drop"><button class="iconbtn" id="bell" aria-label="Notifications" aria-expanded="false">{{ icon('bell') }}{% if unread %}<span class="badge">{{ unread }}</span>{% endif %}</button>
   <div class="panel" id="notes" hidden><b>Notifications</b>{% for n in notes %}<div class="note">{{ n.message }}<br><small>{{ when(n.created_at) }}</small></div>{% else %}<p class="small mt">No notifications yet.</p>{% endfor %}</div></div>
  <button class="iconbtn" id="curtoggle" data-next="{{ 'usd' if prefs.currency=='inr' else 'inr' }}" aria-label="Show amounts in {{ 'US dollars' if prefs.currency=='inr' else 'Indian rupees' }}" title="Showing {{ prefs.currency|upper }}. Click to switch">{{ '₹' if prefs.currency=='inr' else '$' }}</button>
  <a class="iconbtn" href="{{ url_for('settings_page') }}" aria-label="Settings">{{ icon('settings') }}</a>
  <a class="iconbtn avatar" href="{{ url_for('profiles') }}" aria-label="Your saved profiles">{{ icon('user') }}</a>
 </header>
 <main class="content" id="main">
  {% if model_error %}<div class="alert" role="alert"><b>Model unavailable.</b> Predictions are disabled until model.pickle loads. {{ model_error }}</div>{% endif %}
  {% if show_rate %}{% if not fx %}<div class="alert" role="alert"><b>Exchange rate unavailable.</b> New amounts are shown in US dollars only. Saved predictions keep their own rate.</div>
  {% else %}<div class="{{ 'pop' if fx.live else 'alert' }}">{% if not fx.live %}<b>Rate service unreachable. This is the last saved rate, not live.</b> {% endif %}Latest rate: <b>1 USD = ₹{{ '%.4f'|format(fx.rate) }}</b> · dated {{ fx.date }} · <a href="{{ source_links[fx.source] }}" rel="noopener" target="_blank">{{ fx.source }}</a>. Conversion does not change the model's USD prediction.</div>{% endif %}{% endif %}
  {% block content %}{% endblock %}
 </main>
</div>
<div class="toasts" aria-live="polite"></div>
<dialog id="confirm"><form method="dialog"><h2 id="ctitle"></h2><p id="cmsg"></p><div class="row" style="justify-content:flex-end"><button class="btn ghost" value="no">Cancel</button><button class="btn danger" value="yes" id="cyes">Delete</button></div></form></dialog>
{% if charts %}<script id="charts" type="application/json">{{ charts|tojson }}</script>{% endif %}
{% if need_plotly %}<script src="{{ url_for('plotly_js') }}"></script>{% endif %}
<script>{{ js }}</script>
</body></html>"""

T["macros.html"] = """
{% macro empty(title, text, href=None, button=None) %}
<div class="card empty">{{ art('empty') }}<h2>{{ title }}</h2><p>{{ text }}</p>{% if href %}<a class="btn primary" href="{{ href }}">{{ button }}</a>{% endif %}</div>{% endmacro %}

{% macro profile_fields(values, prefix) %}
<div class="grid g2">
 <div class="field"><label for="{{prefix}}age">{{ icon('calendar') }}Age (years)</label><input id="{{prefix}}age" name="age" type="number" min="1" max="120" step="1" inputmode="numeric" value="{{ values.get('age','') }}" required><span class="err" data-err="age"></span></div>
 <div class="field"><label for="{{prefix}}sex">{{ icon('user') }}Gender</label><select id="{{prefix}}sex" name="sex" required><option value="">Select</option>{% for k in ['female','male'] %}<option value="{{k}}" {{ 'selected' if values.get('sex')==k }}>{{ k|title }}</option>{% endfor %}</select><span class="err" data-err="sex"></span></div>
 <div class="field"><label for="{{prefix}}bmi">{{ icon('scale') }}BMI (kg/m²)</label><input id="{{prefix}}bmi" name="bmi" type="number" min="10" max="70" step="0.01" inputmode="decimal" value="{{ values.get('bmi','') }}" required><span class="err" data-err="bmi"></span></div>
 <div class="field"><label for="{{prefix}}children">{{ icon('child') }}Number of children</label><input id="{{prefix}}children" name="children" type="number" min="0" max="20" step="1" inputmode="numeric" value="{{ values.get('children','') }}" required><span class="err" data-err="children"></span></div>
 <div class="field"><label for="{{prefix}}smoker">{{ icon('smoke') }}Smoking status</label><select id="{{prefix}}smoker" name="smoker" required><option value="">Select</option>{% for k in ['no','yes'] %}<option value="{{k}}" {{ 'selected' if values.get('smoker')==k }}>{{ 'Smoker' if k=='yes' else 'Non-smoker' }}</option>{% endfor %}</select><span class="err" data-err="smoker"></span></div>
 <div class="field"><label for="{{prefix}}region">{{ icon('pin') }}Residential region</label><select id="{{prefix}}region" name="region" required><option value="">Select</option>{% for k in regions %}<option value="{{k}}" {{ 'selected' if values.get('region')==k }}>{{ k|title }}</option>{% endfor %}</select><span class="err" data-err="region"></span></div>
</div>{% endmacro %}
"""

T["home.html"] = """{% extends "base.html" %}{% import "macros.html" as m with context %}{% block content %}
<section class="hero">
 <div><span class="eyebrow">Healthcare insurance analytics</span>
  <h1>Your Health Profile. Your Estimated Insurance Cost.</h1>
  <p>INSURAVISTA turns six details about you into a model-estimated medical insurance charge, then helps you save it, compare scenarios and understand it.</p>
  <div class="row"><a class="btn primary" href="{{ url_for('predict') }}">{{ icon('predict') }} Start Prediction</a><a class="btn ghost" href="{{ url_for('how') }}">See how it works</a></div>
  <svg class="ecg" viewBox="0 0 400 34" preserveAspectRatio="none" aria-hidden="true"><path d="M0 18h90l12-10 14 22 16-28 14 24 10-8h80l12-10 14 22 16-28 14 24 10-8h98"/></svg>
  <p class="small">Shown in rupees or dollars, converted from the model's US-dollar estimate. Educational use, not a quotation.</p></div>
 <div class="hover-zoom">{{ art('family') }}</div>
</section>
<div class="grid g3 mt">{% for n,t,d in [('1','Tell us about you','Answer three short guided steps.'),('2','The model estimates','Your inputs are encoded as in training and passed to XGBoost.'),('3','Save and compare','Download a PDF, revisit history or test a what-if scenario.')] %}
 <div class="card lift reveal"><div class="row"><span class="num">{{n}}</span><h3 style="margin:0">{{t}}</h3></div><p style="margin:12px 0 0">{{d}}</p></div>{% endfor %}</div>
<h2 class="mt">Why INSURAVISTA</h2>
<div class="grid g4">{% for i,t,d in [('pulse','Real model output','Every figure comes from your trained model.'),('compare','What-if analysis','Put two profiles side by side.'),('analytics','Personal analytics','Charts built only from your saved records.'),('shield','Private by browser','Your history is separated from other visitors.')] %}
 <div class="card lift reveal"><div class="featureic">{{ icon(i) }}</div><h3>{{t}}</h3><p class="small">{{d}}</p></div>{% endfor %}</div>
<div class="grid g21 mt">
 <div class="card reveal"><h2>Six inputs, explained</h2><div class="grid g2">{% for i,t,d in [('calendar','Age','Your age in completed years.'),('user','Gender','Female or male, as recorded in the dataset.'),('scale','BMI','Weight in kg divided by height in metres squared.'),('child','Children','Number of children covered or dependent.'),('smoke','Smoking status','Whether you smoke.'),('pin','Region','One of four US regions in the dataset.')] %}
  <div class="row" style="flex-wrap:nowrap;align-items:flex-start"><div class="featureic">{{ icon(i) }}</div><div><h3>{{t}}</h3><p class="small">{{d}}</p></div></div>{% endfor %}</div></div>
 <div class="card reveal hover-zoom">{{ art('brain') }}<h2>Powered by XGBoost</h2><p>XGBoost builds many small decision trees in sequence, each one correcting errors left by those before it.</p><a class="btn" href="{{ url_for('about') }}">About the model</a></div>
</div>{% endblock %}"""

T["dashboard.html"] = """{% extends "base.html" %}{% import "macros.html" as m with context %}{% block content %}
<div class="row between"><div><h1>Your overview</h1><p>Built from the predictions saved in this browser.</p></div><a class="btn primary" href="{{ url_for('predict') }}">{{ icon('predict') }} Quick prediction</a></div>
<form class="card row" method="get" data-auto>
 <div><label for="range">Period</label><select id="range" name="range">{% for v,l in [('all','All time'),('1','Today'),('7','Last 7 days'),('30','Last 30 days'),('90','Last 90 days')] %}<option value="{{v}}" {{ 'selected' if args.get('range','all')==v }}>{{l}}</option>{% endfor %}</select></div>
 <div><label for="start">From</label><input id="start" type="date" name="start" value="{{ args.get('start','') }}"></div>
 <div><label for="end">To</label><input id="end" type="date" name="end" value="{{ args.get('end','') }}"></div>
 <button class="btn" style="align-self:flex-end">Apply dates</button><a class="btn ghost" style="align-self:flex-end" href="{{ url_for('dashboard') }}">Clear</a>
</form>
<div class="grid g4 mt">
 <div class="card metric lift"><div class="k">{{ icon('layers') }} Total predictions</div><div class="v" data-count="{{ rows|length }}">{{ rows|length }}</div><small>in this period</small></div>
 <div class="card metric lift"><div class="k">{{ icon('coins') }} Latest predicted cost</div>{% if rows %}{% set f=record_fx(rows[0]) %}<div class="v" data-count="{{ amount(rows[0].charges,f) }}" data-cur="{{ currency_for(f) }}" data-style="{{ prefs.number_format }}">{{ show(rows[0].charges,f) }}</div><small>{% if f %}{{ other(rows[0].charges,f) }} · {% endif %}{{ 'Invalid negative output' if rows[0].charges<0 else when(rows[0].created_at) }}</small>{% else %}<div class="v">None yet</div>{% endif %}</div>
 <div class="card metric lift"><div class="k">{{ icon('pulse') }} Average predicted cost</div>{% if avg is not none %}<div class="v" data-count="{{ avg }}" data-cur="{{ unit }}" data-style="{{ prefs.number_format }}">{{ money(avg,currency=unit) }}</div>{% else %}<div class="v">None yet</div>{% endif %}<small>{% if unit=='inr' and avg_usd is not none %}{{ money(avg_usd) }} · each at its saved rate{% else %}of valid estimates{% endif %}{% if invalid %} · excludes {{ invalid }} invalid{% endif %}{% if unpriced %} · excludes {{ unpriced }} without a rate{% endif %}</small></div>
 <div class="card metric lift"><div class="k">{{ icon('model') }} ML algorithm</div><div class="v">XGBoost</div><small>Regressor</small></div>
</div>
{% if not rows %}<div class="mt">{{ m.empty('No predictions in this view', 'Make a prediction, or widen the date filter, to see activity and charts here.', url_for('predict'), 'Start Prediction') }}</div>
{% else %}
<div class="grid g21 mt"><div class="card"><h3>Prediction activity</h3><p class="small">Number of predictions saved per day (latest 30 active days).</p><div class="chart" id="c_activity"></div></div>
 <div class="card hover-zoom">{{ art('analytics') }}<h3>Profile mix</h3><p class="small">Smoking status across your predictions.</p><div class="chart" id="c_mix" style="height:200px"></div></div></div>
<div class="grid g2 mt"><div class="card"><h3>Prediction distribution</h3><p class="small">How many estimates fall in each cost band.</p><div class="chart" id="c_dist"></div></div>
 <div class="card"><div class="row between"><h3>Recent predictions</h3><a href="{{ url_for('history') }}">View all</a></div><div class="scroll"><table><thead><tr><th>Date</th><th>Profile</th><th>Estimate</th><th></th></tr></thead><tbody>
 {% for r in rows[:6] %}<tr><td>{{ when(r.created_at) }}</td><td>{{ r.age }} y, {{ r.sex }}, BMI {{ r.bmi }}</td><td>{% set f=record_fx(r) %}<b>{{ show(r.charges,f) }}</b>{% if f %}<br><small>{{ other(r.charges,f) }}</small>{% endif %}{% if r.charges<0 %} <span class="pill">invalid</span>{% endif %}</td><td><a href="{{ url_for('detail', pid=r.id) }}">View</a></td></tr>{% endfor %}</tbody></table></div></div></div>
{% endif %}{% endblock %}"""

T["predict.html"] = """{% extends "base.html" %}{% import "macros.html" as m with context %}{% block content %}
<div class="row between"><div><h1>Cost Prediction</h1><p>Three short steps. All six fields are required.</p></div><a class="btn ghost" href="{{ url_for('profiles') }}">{{ icon('bookmark') }} Use a saved profile</a></div>
{% if source %}<div class="pop">Inputs filled from <b>{{ source }}</b>. Review them, then continue to step 3 and predict.</div>{% endif %}
<div class="wizard">
 <aside class="card"><ol class="steps"><li class="on"><span>1</span>Personal</li><li><span>2</span>Lifestyle</li><li><span>3</span>Residence</li></ol><div class="hover-zoom">{{ art('profile') }}</div></aside>
 <form class="card" id="wizard" novalidate>
  <div class="row between small"><span id="stepno">Step 1 of 3</span><button type="button" class="btn ghost sm" id="reset">Clear form</button></div><div class="bar mt"><i></i></div>
  <fieldset><legend>Personal information</legend>
   <div class="field"><label for="age">{{ icon('calendar') }}Age (years)<button type="button" class="tip" aria-controls="agepop" aria-expanded="false" aria-label="About age">?</button></label><div class="pop" id="agepop" hidden>Training data covers ages 18 to 64.</div><input id="age" name="age" type="number" min="1" max="120" step="1" inputmode="numeric" placeholder="e.g. 32" value="{{ values.get('age','') }}"><span class="err" data-err="age" role="alert"></span></div>
   <div class="field"><label>{{ icon('user') }}Gender</label><div class="seg" role="radiogroup" aria-label="Gender">{% for k in ['female','male'] %}<label><input type="radio" name="sex" value="{{k}}" {{ 'checked' if values.get('sex')==k }}><span>{{k|title}}</span></label>{% endfor %}</div><span class="err" data-err="sex" role="alert"></span></div>
  </fieldset>
  <fieldset class="hide"><legend>Lifestyle information</legend>
   <div class="field"><label for="bmi">{{ icon('scale') }}Body Mass Index<button type="button" class="tip" aria-controls="bmipop" aria-expanded="false" aria-label="About BMI">?</button></label>
    <div class="pop" id="bmipop" hidden><b>BMI = weight (kg) ÷ height (m)²</b><br>Adult bands: below 18.5 underweight; 18.5 to 24.9 healthy; 25 to 29.9 overweight; 30 and above obesity. BMI is a screening number, not a diagnosis.</div>
    <input id="bmi" name="bmi" type="number" min="10" max="70" step="0.01" inputmode="decimal" placeholder="e.g. 26.4" value="{{ values.get('bmi','') }}"><span class="small" id="bmiband"></span><span class="err" data-err="bmi" role="alert"></span></div>
   <div class="field"><label for="children">{{ icon('child') }}Number of children</label><input id="children" name="children" type="number" min="0" max="20" step="1" inputmode="numeric" placeholder="e.g. 1" value="{{ values.get('children','') }}"><span class="err" data-err="children" role="alert"></span></div>
   <div class="field"><label>{{ icon('smoke') }}Smoking status</label><div class="seg" role="radiogroup" aria-label="Smoking status">{% for k in ['no','yes'] %}<label><input type="radio" name="smoker" value="{{k}}" {{ 'checked' if values.get('smoker')==k }}><span>{{ 'Smoker' if k=='yes' else 'Non-smoker' }}</span></label>{% endfor %}</div><span class="err" data-err="smoker" role="alert"></span></div>
  </fieldset>
  <fieldset class="hide"><legend>Residential information</legend>
   <div class="field"><label for="region">{{ icon('pin') }}Residential region</label><select id="region" name="region"><option value="">Select a region</option>{% for k in regions %}<option value="{{k}}" {{ 'selected' if values.get('region')==k }}>{{k|title}}</option>{% endfor %}</select><span class="err" data-err="region" role="alert"></span></div>
  </fieldset>
  <div class="row between mt"><button type="button" class="btn ghost" id="back" hidden>Back</button><span class="grow"></span><button type="button" class="btn primary" id="next">Continue</button><button type="submit" class="btn primary" id="go" hidden>{{ icon('pulse') }} Predict cost</button></div>
 </form>
</div>
<div id="result"></div>{% endblock %}"""

T["detail.html"] = """{% extends "base.html" %}{% block content %}
<a href="{{ url_for('history') }}">Back to history</a>
<section class="policy"><div class="head"><div class="row between"><span>INSURAVISTA estimate card</span><span class="small">{{ r.id }}</span></div>
 <p style="margin:14px 0 0">{{ 'Model output (not a valid cost)' if r.charges<0 else 'Estimated insurance charges' }}</p>{% set f=record_fx(r) %}<div class="amount">{{ show(r.charges,f) }}</div>{% if f %}<div>{{ 'Original model prediction' if currency_for(f)=='inr' else 'Converted' }}: <b>{{ other(r.charges,f) }}</b></div>{% endif %}<div class="small">{{ when(r.created_at) }} · XGBoost Regressor</div></div>
 <div class="tear"></div><div class="body">
 {% if r.charges<0 %}<div class="alert" role="alert"><b>Invalid result.</b> The model returned a negative amount. It is shown unchanged and should not be used.</div>{% endif %}
 {% for w in warnings %}<div class="alert">{{ w }}</div>{% endfor %}
 <div class="facts">{% for k,v in [('Age',r.age),('Gender',r.sex|title),('BMI',r.bmi ~ ' (' ~ band ~ ')'),('Children',r.children),('Smoker',r.smoker|title),('Region',r.region|title)] %}<div><small>{{k}}</small><b>{{v}}</b></div>{% endfor %}</div>
 <p class="small mt">{{ rate_text(record_fx(r)) }}<br>Currency conversion does not change the model's prediction. A model estimate for education, not an insurance quote.</p>
 <div class="row"><a class="btn primary" href="{{ url_for('report', pid=r.id) }}">Download PDF</a>
  <button class="btn" data-copy="INSURAVISTA {{ r.id }}: {{ show(r.charges,record_fx(r)) }} ({{ 'invalid model output' if r.charges<0 else 'estimated insurance charges' }}){% if record_fx(r) %}, also {{ other(r.charges,record_fx(r)) }}. {{ rate_text(record_fx(r)) }}{% endif %}. Model estimate, not a quote.">Copy result</button>
  <a class="btn ghost" href="{{ url_for('predict', reuse=r.id) }}">Reuse inputs</a><a class="btn ghost" href="{{ url_for('compare', a=r.id) }}">Compare</a><a class="btn ghost" href="{{ url_for('predict') }}">New prediction</a>
  <button class="btn danger" data-delete="/api/predictions/{{ r.id }}/delete" data-title="Delete this record?" data-message="This prediction is removed permanently." data-next="{{ url_for('history') }}">Delete</button></div>
</div></section>{% endblock %}"""

T["history.html"] = """{% extends "base.html" %}{% import "macros.html" as m with context %}{% block content %}
<div class="row between"><div><h1>Prediction History</h1><p>{{ total }} saved record(s).</p></div>{% if total %}<div class="row"><a class="btn" href="{{ url_for('export_csv') }}">Export CSV</a><button class="btn danger" data-delete="/api/predictions/clear" data-title="Clear all history?" data-message="All {{ total }} prediction records will be permanently deleted." data-done="History cleared.">Clear history</button></div>{% endif %}</div>
{% if not total %}{{ m.empty('No history yet', 'Predictions you make are saved here.', url_for('predict'), 'Start Prediction') }}{% else %}
<form class="card grid g4" method="get">
 <div><label for="q">Search ID, region or age</label><input id="q" name="q" value="{{ args.get('q','') }}" maxlength="40"></div>
 <div><label for="smoker">Smoker</label><select id="smoker" name="smoker"><option value="">All</option>{% for k in ['yes','no'] %}<option value="{{k}}" {{ 'selected' if args.get('smoker')==k }}>{{k|title}}</option>{% endfor %}</select></div>
 <div><label for="region">Region</label><select id="region" name="region"><option value="">All</option>{% for k in regions %}<option value="{{k}}" {{ 'selected' if args.get('region')==k }}>{{k|title}}</option>{% endfor %}</select></div>
 <div><label for="sort">Sort by</label><select id="sort" name="sort">{% for k,l in [('new','Newest first'),('old','Oldest first'),('high','Highest cost'),('low','Lowest cost')] %}<option value="{{k}}" {{ 'selected' if args.get('sort','new')==k }}>{{l}}</option>{% endfor %}</select></div>
 <div class="row"><button class="btn primary">Apply</button><a class="btn ghost" href="{{ url_for('history') }}">Reset</a></div>
</form>
<div class="card mt">{% if rows %}<div class="row between"><span class="small">Tick two rows to compare them.</span><button class="btn sm" id="pick" type="button">Compare selected</button></div>
<div class="scroll"><table class="tight"><thead><tr><th></th><th>Prediction ID</th><th>Date and time</th><th>Age</th><th>Gender</th><th>BMI</th><th>Children</th><th>Smoker</th><th>Region</th><th>Predicted charges</th><th>Actions</th></tr></thead><tbody>
{% for r in rows %}<tr><td><input type="checkbox" name="pick" value="{{ r.id }}" aria-label="Select {{ r.id }}"></td><td>{{ r.id }}</td><td>{{ when(r.created_at) }}</td><td>{{ r.age }}</td><td>{{ r.sex|title }}</td><td>{{ r.bmi }}</td><td>{{ r.children }}</td><td>{{ r.smoker|title }}</td><td>{{ r.region|title }}</td>{% set f=record_fx(r) %}<td><b>{{ show(r.charges,f) }}</b>{% if r.charges<0 %} <span class="pill">invalid</span>{% endif %}<br><small>{% if f %}{{ other(r.charges,f) }} · rate ₹{{ '%.2f'|format(f.rate) }}, {{ f.date }}{% if not f.live %} <span class="pill">not live</span>{% endif %}{% else %}No rate saved{% endif %}</small></td>
<td><a class="btn ghost sm" href="{{ url_for('detail', pid=r.id) }}">View</a> <button class="btn danger sm" data-delete="/api/predictions/{{ r.id }}/delete" data-title="Delete this record?" data-message="{{ r.id }} will be removed permanently.">Delete</button></td></tr>{% endfor %}</tbody></table></div>
<div class="row between mt"><span class="small">{{ matched }} match(es), page {{ page }} of {{ pages }}</span><div class="row">{% if page>1 %}<a class="btn ghost sm" href="{{ page_url(page-1) }}">Previous</a>{% endif %}{% if page<pages %}<a class="btn ghost sm" href="{{ page_url(page+1) }}">Next</a>{% endif %}</div></div>
{% else %}<p class="center">No records match these filters.</p>{% endif %}</div>{% endif %}{% endblock %}"""

T["compare.html"] = """{% extends "base.html" %}{% import "macros.html" as m with context %}{% block content %}
<h1>Cost Comparison</h1><p>Compare two saved predictions side by side.</p>
{% if rows|length < 2 %}{{ m.empty('Two records needed', 'Save at least two predictions to compare them.', url_for('predict'), 'Start Prediction') }}{% else %}
<form class="card grid g3" method="get">
 {% for name,chosen,label in [('a',a,'First record'),('b',b,'Second record')] %}<div><label for="{{name}}">{{label}}</label><select id="{{name}}" name="{{name}}"><option value="">Select</option>{% for r in rows %}<option value="{{r.id}}" {{ 'selected' if chosen and chosen.id==r.id }}>{{ r.id }} · {{ show(r.charges,record_fx(r)) }}</option>{% endfor %}</select></div>{% endfor %}
 <button class="btn primary" style="align-self:end">Compare</button></form>
{% if a and b %}
<div class="grid g2 mt">{% for n,r in [('A',a),('B',b)] %}<div class="card lift"><span class="pill">Record {{n}}</span><h2 style="margin-top:10px">{{ show(r.charges,record_fx(r)) }}</h2><p>{% if record_fx(r) %}{{ other(r.charges,record_fx(r)) }}{% endif %}<br><small>{{ rate_text(record_fx(r)) }}</small></p>{% if r.charges<0 %}<div class="alert">Invalid negative model output.</div>{% endif %}<p class="small">{{ r.id }} · {{ when(r.created_at) }}</p><a class="btn ghost sm" href="{{ url_for('detail', pid=r.id) }}">View details</a></div>{% endfor %}</div>
<div class="grid g2 mt"><div class="card"><h3>Input differences</h3><div class="scroll"><table><thead><tr><th>Input</th><th>Record A</th><th>Record B</th></tr></thead><tbody>
{% for k,l in labels.items() %}<tr class="{{ 'diff' if a[k]!=b[k] }}"><td>{{l}}</td><td>{{ a[k]|string|title }}</td><td>{{ b[k]|string|title }}</td></tr>{% endfor %}
<tr><td><b>Difference (B minus A)</b></td><td colspan="2"><b>{{ diff.main }}</b>{% if diff.usd %} · {{ diff.usd }}{% endif %}{% if diff.percent %} ({{ diff.percent }} in model USD){% endif %}</td></tr></tbody></table></div>{% if diff.rates_differ %}<div class="alert">These records used different exchange rates, so part of the rupee difference comes from the rate. The USD difference shows the model's change alone.</div>{% endif %}<p class="small">Highlighted rows differ. A cost difference does not show which input caused it.</p></div>
<div class="card"><h3>Predicted cost</h3><div class="chart" id="c_cmp"></div></div></div>
{% elif args.get('a') or args.get('b') %}<div class="alert mt">Choose two records that exist in your history.</div>{% endif %}{% endif %}{% endblock %}"""

T["whatif.html"] = """{% extends "base.html" %}{% import "macros.html" as m with context %}{% block content %}
<div class="row between"><div><span class="eyebrow">Signature feature</span><h1>What-if Profile Analysis</h1><p>Change the inputs and see how the model's estimate responds. Nothing here is saved to history.</p></div></div>
<div id="whatif">
 <div class="card row"><b>Quick scenarios from Profile A:</b><button type="button" class="btn sm" data-toggle="smoker">Flip smoking status</button><button type="button" class="btn sm" data-toggle="bmi">BMI +5</button><button type="button" class="btn sm" data-toggle="age">Age +10</button><button type="button" class="btn ghost sm" id="copyAB">Copy A into B</button></div>
 <div class="grid g2 mt">{% for n,vals,fid in [('A',a,'formA'),('B',b,'formB')] %}<form class="card" id="{{fid}}" novalidate onsubmit="return false"><h2>Profile {{n}}</h2>
  {% if saved %}<label for="load{{n}}">Load a saved profile</label><select id="load{{n}}" data-load="{{n}}"><option value="">Choose</option>{% for p in saved %}<option value='{{ p.data|tojson }}'>{{ p.name }}</option>{% endfor %}</select><br><br>{% endif %}
  {{ m.profile_fields(vals, n) }}</form>{% endfor %}</div>
 <div class="center mt"><button type="button" class="btn primary" id="run">{{ icon('compare') }} Compare with XGBoost</button></div>
 <div id="wresult" aria-live="polite"></div>
</div>{% endblock %}"""

T["profiles.html"] = """{% extends "base.html" %}{% import "macros.html" as m with context %}{% block content %}
<h1>Saved Input Profiles</h1><p>Store input sets you use often and reuse them for new predictions.</p>
<div class="grid g21">
 <div>{% for p in saved %}<div class="card lift" style="margin-bottom:14px"><div class="row between"><h3 style="margin:0">{{ p.name }}</h3><span class="pill">{{ 'Smoker' if p.smoker=='yes' else 'Non-smoker' }}</span></div>
  <p class="small">Age {{ p.age }} · {{ p.sex|title }} · BMI {{ p.bmi }} · {{ p.children }} children · {{ p.region|title }}</p>
  <div class="row"><a class="btn primary sm" href="{{ url_for('predict', profile=p.id) }}">Use for prediction</a><a class="btn ghost sm" href="{{ url_for('profiles', edit=p.id) }}">Edit</a><button class="btn danger sm" data-delete="/api/profiles/{{p.id}}/delete" data-title="Delete profile?" data-message="“{{ p.name }}” will be removed." data-next="{{ url_for('profiles') }}">Delete</button></div></div>
  {% else %}{{ m.empty('No saved profiles', 'Use the form to save your first profile.') }}{% endfor %}</div>
 <form class="card" id="profileform" data-id="{{ edit.id if edit else '' }}" novalidate><h2>{{ 'Edit profile' if edit else 'New profile' }}</h2>
  <label for="name">Profile name</label><input id="name" name="name" maxlength="50" value="{{ edit.name if edit else '' }}" placeholder="e.g. My profile"><span class="err" data-err="name"></span>
  {{ m.profile_fields(edit or defaults, 'p') }}
  <div class="row mt"><button class="btn primary" id="savep">{{ 'Update profile' if edit else 'Save profile' }}</button>{% if edit %}<a class="btn ghost" href="{{ url_for('profiles') }}">Cancel</a>{% endif %}</div></form>
</div>{% endblock %}"""

T["analytics.html"] = """{% extends "base.html" %}{% import "macros.html" as m with context %}{% block content %}
<div class="row between"><div><h1>Analytics</h1><p>Summaries of your saved model predictions. These are not market prices or real claims.</p></div></div>
<form class="card grid g4" method="get" data-auto>
 <div><label for="range">Period</label><select id="range" name="range">{% for v,l in [('all','All time'),('1','Today'),('7','Last 7 days'),('30','Last 30 days'),('90','Last 90 days')] %}<option value="{{v}}" {{ 'selected' if args.get('range','all')==v }}>{{l}}</option>{% endfor %}</select></div>
 <div><label for="smoker">Smoker</label><select id="smoker" name="smoker"><option value="">All</option>{% for k in ['yes','no'] %}<option value="{{k}}" {{ 'selected' if args.get('smoker')==k }}>{{k|title}}</option>{% endfor %}</select></div>
 <div><label for="region">Region</label><select id="region" name="region"><option value="">All</option>{% for k in regions %}<option value="{{k}}" {{ 'selected' if args.get('region')==k }}>{{k|title}}</option>{% endfor %}</select></div>
 <a class="btn ghost" style="align-self:end" href="{{ url_for('analytics') }}">Reset filters</a>
</form>
{% if count < 2 %}<div class="mt">{{ m.empty('Not enough records yet', 'At least 2 valid predictions are needed to chart trends. This view has ' ~ count ~ '.', url_for('predict'), 'Start Prediction') }}</div>
{% else %}<p class="mt small">Based on {{ count }} valid prediction(s). “n” is the number of records in a group; small groups are not representative. Group differences reflect the profiles you entered. INR charts use the rate saved with each record.{% if unpriced %} {{ unpriced }} record(s) without a rate are left out.{% endif %}</p>
<div class="grid g2">{% for cid,title,text in panels %}<div class="card reveal"><h3>{{ title }}</h3><p class="small">{{ text }}</p><div class="chart" id="{{ cid }}"></div></div>{% endfor %}</div>{% endif %}{% endblock %}"""

T["about.html"] = """{% extends "base.html" %}{% block content %}
<section class="hero"><div><span class="eyebrow">About the model</span><h1>XGBoost Regressor</h1>
<p><b>Machine Learning</b> means a program learns patterns from examples instead of following hand-written rules. <b>Regression</b> is the kind that predicts a number.</p>
<p>This model predicts <code>charges</code>, the medical insurance cost recorded in its dataset.</p></div><div class="hover-zoom">{{ art('brain') }}</div></section>
<div class="grid g4 mt">{% for k,v,d in [('Dataset records', '1,338', 'Medical Insurance Cost dataset (Kaggle)'),('Input features','6','age, sex, bmi, children, smoker, region'),('Train / test split','80 / 20','random_state = 42'),('Reported test R²', r2, 'From the original notebook')] %}<div class="card metric lift"><div class="k">{{k}}</div><div class="v">{{v}}</div><small>{{d}}</small></div>{% endfor %}</div>
<div class="alert">R² of {{ r2 }} is the original notebook's test-set evaluation metric. It measures how much of the variation in test-set charges the model explained. It is <b>not</b> the confidence of a single prediction or a guarantee of real-world accuracy.</div>
<div class="grid g2"><div class="card reveal"><h2>What XGBoost does</h2><p>It builds decision trees one after another. Each new tree is fitted to reduce the error of the trees already built, and their outputs are added together.</p><h3>Why use it here</h3><p>Insurance charges can depend on inputs in non-linear and combined ways. Tree boosting can capture such patterns in small tabular datasets without feature scaling.</p></div>
<div class="card reveal"><h2>Encoding used in training</h2><div class="scroll"><table class="wrap"><thead><tr><th>Order</th><th>Feature</th><th>Values passed to the model</th></tr></thead><tbody>{% for f,d in [('age','Whole number'),('sex','Female = 0, Male = 1'),('bmi','Decimal number'),('children','Whole number'),('smoker','No = 0, Yes = 1'),('region','Northeast = 0, Northwest = 1, Southeast = 2, Southwest = 3')] %}<tr><td>{{ loop.index }}</td><td><code>{{f}}</code></td><td>{{d}}</td></tr>{% endfor %}</tbody></table></div></div></div>
<div class="card mt reveal"><h2>Currency conversion</h2><p>The model was trained on US-dollar charges and always predicts in USD. INSURAVISTA then multiplies that figure by the latest published USD to INR rate and saves the rate with the prediction. Conversion does not change or retrain the model. A rupee figure is still an estimate from US-based data, not an Indian market premium.</p></div>
<div class="card mt reveal"><h2>Prediction workflow</h2><div class="flow">{% for s in ['Your six inputs','Validation','Label encoding','Ordered data frame','XGBoost model','Estimated charges','Saved to history'] %}<span>{{s}}</span>{% if not loop.last %}<b>→</b>{% endif %}{% endfor %}</div></div>
{% if importance %}<div class="card mt"><h2>Feature importance</h2><p class="small">Read from the trained model (its default importance measure). It describes how the trees used each input, not cause and effect.</p><div class="chart" id="c_imp"></div></div>{% endif %}{% endblock %}"""

T["how.html"] = """{% extends "base.html" %}{% block content %}
<span class="eyebrow">The journey</span><h1>How It Works</h1><p>Five steps from your profile to a saved estimate.</p>
{% for t,d,i in [('Enter Personal Information','Provide your age and gender.','user'),('Provide Lifestyle Information','Add BMI, number of children and smoking status, then choose your region.','pulse'),('Process the Input Data','Inputs are validated and categories are converted to the same numeric codes used in training.','layers'),('Generate Prediction Using XGBoost','The six values, in training order, pass through the trained trees.','model'),('View and Save the Estimated Cost','See the estimate, download a PDF and find it again in your history.','bookmark')] %}
<div class="card stepcard lift reveal hover-zoom mt"><span class="num">{{ loop.index }}</span><div><div class="featureic">{{ icon(i) }}</div><h2>{{t}}</h2><p>{{d}}</p></div>{{ art('step' ~ loop.index) }}</div>{% endfor %}
<div class="center mt"><a class="btn primary" href="{{ url_for('predict') }}">Start Prediction</a></div>{% endblock %}"""

T["settings.html"] = """{% extends "base.html" %}{% block content %}
<h1>Settings</h1><p>Changes save automatically and stay after you refresh.</p>
<form id="settingsform">
<div class="card"><h2>Appearance</h2><div class="grid g3">{% for k,l,bg,sidec,cardc in [('light','Light Mode','#FFF0E6','#7A4B5A','#fff'),('dark','Dark Mode','#211A1E','#2D2026','#32262C'),('system','System Default','linear-gradient(90deg,#FFF0E6 55%,#211A1E 55%)','#7A4B5A','#B78FA1')] %}
<label class="themecard"><input type="radio" name="theme" value="{{k}}" {{ 'checked' if prefs.theme==k }}><div><div class="mini" style="background:{{bg}}"><i style="background:{{sidec}}"></i><b style="background:{{cardc}}"></b></div>{{l}}</div></label>{% endfor %}</div>
<h3 class="mt">Accent colour</h3><div class="row">{% for k,c in [('mauve','#7A4B5A'),('rosewood','#8A4650'),('plum','#65445F'),('terracotta','#8C5147')] %}<label class="themecard"><input type="radio" name="accent" value="{{k}}" {{ 'checked' if prefs.accent==k }}><div><span class="swatch" style="background:{{c}}"></span>{{k|title}}</div></label>{% endfor %}</div></div>
<div class="grid g2 mt">
<div class="card"><h2>Prediction preferences</h2><label for="currency">Display currency</label><select id="currency" name="currency">{% for k,l in [('inr','Indian Rupees (₹)'),('usd','US Dollars ($)')] %}<option value="{{k}}" {{ 'selected' if prefs.currency==k }}>{{l}}</option>{% endfor %}</select>
 <p class="small">The model predicts in USD. Rupees are converted at a dated exchange rate.</p>
 <label for="number_format">Number and currency format</label><select id="number_format" name="number_format">{% for k,l in ([('standard','₹1,23,456.78'),('whole','₹1,23,457 (no decimals)'),('code','INR 1,23,456.78')] if prefs.currency=='inr' else [('standard','$12,345.67'),('whole','$12,346 (no decimals)'),('code','USD 12,345.67')]) %}<option value="{{k}}" {{ 'selected' if prefs.number_format==k }}>{{l}}</option>{% endfor %}</select>
 <label for="default_region" class="mt">Default region</label><select id="default_region" name="default_region"><option value="">None</option>{% for k in regions %}<option value="{{k}}" {{ 'selected' if prefs.default_region==k }}>{{k|title}}</option>{% endfor %}</select>
 <div class="switch"><label for="remember_inputs">Remember previous inputs</label><input type="checkbox" id="remember_inputs" name="remember_inputs" {{ 'checked' if prefs.remember_inputs=='on' }}></div></div>
<div class="card"><h2>Notifications</h2>{% for k,l in [('notify_enabled','Show notifications'),('notify_success','Prediction success notifications'),('notify_warning','Warning notifications')] %}<div class="switch"><label for="{{k}}">{{l}}</label><input type="checkbox" id="{{k}}" name="{{k}}" {{ 'checked' if prefs[k]=='on' }}></div>{% endfor %}<p class="small">Error messages are always shown so that failures are never hidden.</p></div>
<div class="card"><h2>Accessibility</h2><label for="font_size">Font size</label><select id="font_size" name="font_size">{% for k,l in [('small','Small'),('medium','Medium'),('large','Large'),('xlarge','Extra large')] %}<option value="{{k}}" {{ 'selected' if prefs.font_size==k }}>{{l}}</option>{% endfor %}</select>
 {% for k,l in [('reduced_motion','Reduced Motion'),('high_contrast','High Contrast')] %}<div class="switch"><label for="{{k}}">{{l}}</label><input type="checkbox" id="{{k}}" name="{{k}}" {{ 'checked' if prefs[k]=='on' }}></div>{% endfor %}
 <p class="small mt"><b>Keyboard:</b> Tab and Shift+Tab move between controls, Space or Enter activates, arrow keys change radio choices, Esc closes menus and dialogs. A “Skip to content” link appears on the first Tab.</p></div>
<div class="card"><h2>Data management</h2><p>{{ n_pred }} prediction(s) and {{ n_prof }} saved profile(s).</p><div class="row"><a class="btn" href="{{ url_for('export_csv') }}">Export history (CSV)</a><a class="btn ghost" href="{{ url_for('profiles') }}">Manage profiles</a>
 <button type="button" class="btn danger" data-delete="/api/predictions/clear" data-title="Clear all history?" data-message="All prediction records will be permanently deleted." data-done="History cleared.">Clear history</button></div>
 <h2 class="mt">Application</h2><p>Name: <b>INSURAVISTA</b><br>Version: <b>{{ version }}</b><br>Model: <b>XGBoost Regressor</b> ({{ 'loaded' if not model_error else 'not loaded' }})</p><button type="button" class="btn ghost sm" id="resetset">Reset settings to defaults</button></div>
</div></form>{% endblock %}"""

T["help.html"] = """{% extends "base.html" %}{% block content %}
<section class="hero"><div><span class="eyebrow">Help & Support</span><h1>How can we help?</h1><p>Short answers about using INSURAVISTA and reading its results.</p><a class="btn primary" href="{{ url_for('predict') }}">Try a prediction</a></div><div class="hover-zoom">{{ art('support') }}</div></section>
<div class="grid g2 mt">
<div class="card"><h2>Using the application</h2><p>Open <b>Cost Prediction</b>, complete the three steps and select <b>Predict cost</b>. Each estimate is saved to <b>Prediction History</b>. Use <b>What-if Analysis</b> to compare scenarios and <b>Saved Profiles</b> to reuse inputs.</p>
<h2>Entering your profile</h2><p>Age and children are whole numbers. BMI may have decimals. Choose the gender, smoking status and region that match the dataset's categories.</p>
<h2>How BMI is interpreted</h2><p>BMI is weight in kilograms divided by height in metres squared. For adults: under 18.5 underweight, 18.5 to 24.9 healthy, 25 to 29.9 overweight, 30 or more obesity. The model receives the number, not the band. BMI does not diagnose health.</p>
<h2>Reading results</h2><p>The amount is the model's estimate of the dataset's <code>charges</code> value, originally in US dollars. It can be shown in rupees at the saved exchange rate. It is not a monthly or annual premium quote. No confidence percentage is shown because this model does not produce one.</p></div>
<div class="card"><h2>Common questions</h2>{% for q,a in [('Is this a real insurance quote?','No. It is an educational Machine Learning estimate. Ask a licensed insurer for a quote.'),('Why can a result be negative?','A regression model can output values below zero for some inputs. INSURAVISTA shows the raw value with a warning and leaves it out of averages.'),('Why did my history disappear?','Records are linked to this browser. Clearing cookies, using another device, or a server restart on temporary hosting can remove access.'),('How are rupee amounts calculated?','The model predicts in US dollars. That figure is multiplied by the latest published USD to INR rate, saved with the prediction. Use the currency button in the top bar to switch views. It is not an Indian insurance price.'),('What if the rate service is down?','A saved rate up to 7 days old may be used and is clearly marked as not live. Otherwise amounts stay in US dollars.')] %}<details><summary>{{q}}</summary><p>{{a}}</p></details>{% endfor %}
<h2 class="mt">Model limitations</h2><p>It was trained on {{ '{:,}'.format(rows_n) }} records and six inputs. It does not know your medical history, plan, insurer or current prices. Estimates outside ages 18 to 64, BMI 15.96 to 53.13 or 0 to 5 children are less reliable.</p>
<h2>Data and privacy</h2><p>Inputs, results, profiles and settings are stored in the application's SQLite database on the server, linked to a random id in a cookie. There is no account or password, and whoever runs the server can read the database. Do not enter names or other identifying details. You can delete records at any time.</p>
<h2>Contact</h2><p>Support email: <b>support@example.com</b> (placeholder, not a working address).</p></div></div>{% endblock %}"""

T["error.html"] = """{% extends "base.html" %}{% import "macros.html" as m with context %}{% block content %}{{ m.empty(title, message, url_for('home'), 'Go to Home') }}{% endblock %}"""

app.jinja_env.loader = DictLoader(T)
app.jinja_env.autoescape = True
app.jinja_env.globals.update(icon=icon, art=art, money=money, when=when, regions=list(REGION),
                             show=show, other=other, amount=amount, record_fx=record_fx,
                             currency_for=currency_for, rate_text=rate_text)


# --------------------------------------------------------------------------
# Page rendering
# --------------------------------------------------------------------------
def page(template, title, active, charts=None, dated=False, show_rate=False, **context):
    notes = [dict(r) for r in db().execute(
        "SELECT * FROM notifications WHERE owner=? ORDER BY id DESC LIMIT 8", (owner(),))]
    unread = db().execute("SELECT COUNT(*) FROM notifications WHERE owner=? AND is_read=0",
                          (owner(),)).fetchone()[0]
    get_model()
    need_plotly = bool(charts) or active == "whatif"
    return render_template(template, title=title, active=active, prefs=settings(),
                           csrf=session["csrf"], css=Markup(CSS), js=Markup(JS), notes=notes,
                           unread=unread, model_error=_model_error, charts=charts,
                           need_plotly=need_plotly, dated=dated, args=request.args,
                           show_rate=show_rate, fx=exchange_rate() if show_rate else None,
                           source_links=SOURCE_LINKS, **context)


def chart(cid, kind, x, y, unit="", ytitle=""):
    return {"id": cid, "type": kind, "x": x, "y": y, "unit": unit, "ytitle": ytitle}


def input_defaults():
    prefs = settings()
    values = {}
    if prefs["default_region"]:
        values["region"] = prefs["default_region"]
    if prefs["remember_inputs"] == "on" and prefs.get("last_inputs"):
        values.update(json.loads(prefs["last_inputs"]))
    return values


def saved_profiles():
    return [dict(r) for r in db().execute(
        "SELECT * FROM profiles WHERE owner=? ORDER BY updated_at DESC, id DESC", (owner(),))]


@app.route("/")
@app.route("/home", endpoint="home_alias")
def home():
    return page("home.html", "Home", "home")


@app.route("/dashboard")
def dashboard():
    where, args = date_filter(request.args)
    rows = fetch_predictions(where, args)
    charts = []
    unit, priced = chart_rows(rows)
    if rows:
        days, counts = daily_activity(rows)
        charts.append(chart("c_activity", "bar", days, counts, ytitle="Predictions"))
        smokers = sum(r["smoker"] == "yes" for r in rows)
        charts.append(chart("c_mix", "donut", ["Smoker", "Non-smoker"], [smokers, len(rows) - smokers]))
        x, y = histogram(priced, unit)
        charts.append(chart("c_dist", "bar", x, y, ytitle="Predictions"))
    return page("dashboard.html", "Dashboard", "dashboard", charts=charts, dated=True, rows=rows,
                show_rate=True, unit=unit, avg=average(priced, unit), avg_usd=average(priced),
                unpriced=len(rows) - len(priced), invalid=sum(r["charges"] < 0 for r in priced))


@app.route("/predict")
def predict():
    values, source = input_defaults(), None
    profile_id = request.args.get("profile", type=int)
    if profile_id:
        record = get_profile(profile_id) or abort(404)
        values, source = record, f"profile “{record['name']}”"
    elif request.args.get("reuse"):
        record = get_prediction(request.args["reuse"]) or abort(404)
        values, source = record, f"prediction {record['id']}"
    return page("predict.html", "Cost Prediction", "predict", values=values, source=source,
                show_rate=True)


@app.route("/history")
def history():
    args = request.args
    where, params = [], []
    query = args.get("q", "").strip()[:40].lower()
    if query:
        if query.isdigit():
            where.append("age = ?")
            params.append(int(query))
        else:
            like = "%" + query.replace("\\", "\\\\").replace("%", r"\%").replace("_", r"\_") + "%"
            where.append(r"(lower(id) LIKE ? ESCAPE '\' OR region LIKE ? ESCAPE '\')")
            params += [like, like]
    if args.get("smoker") in SMOKER:
        where.append("smoker = ?")
        params.append(args["smoker"])
    if args.get("region") in REGION:
        where.append("region = ?")
        params.append(args["region"])
    shown = "(charges * fx_rate)" if settings()["currency"] == "inr" else "charges"
    order = {"new": "created_at DESC, rowid DESC", "old": "created_at ASC, rowid ASC",
             "high": f"{shown} IS NULL, {shown} DESC", "low": f"{shown} IS NULL, {shown} ASC"}.get(args.get("sort"), "created_at DESC, rowid DESC")
    rows = fetch_predictions("".join(f" AND {w}" for w in where), params, order)
    size = 15
    pages = max(1, (len(rows) + size - 1) // size)
    number = max(1, min(args.get("page", 1, type=int), pages))

    def page_url(n):
        keep = {k: args.get(k) for k in ("q", "smoker", "region", "sort") if args.get(k)}
        return url_for("history", page=n, **keep)

    total = db().execute("SELECT COUNT(*) FROM predictions WHERE owner=?", (owner(),)).fetchone()[0]
    return page("history.html", "Prediction History", "history", dated=True, total=total,
                show_rate=True,
                rows=rows[(number - 1) * size:number * size], matched=len(rows),
                page=number, pages=pages, page_url=page_url)


@app.route("/history/<pid>")
def detail(pid):
    record = get_prediction(pid) or abort(404)
    return page("detail.html", "Prediction Details", "history", dated=True, r=record,
                warnings=range_warnings(record), band=bmi_band(record["bmi"]))


@app.route("/compare")
def compare():
    rows = fetch_predictions()
    lookup = {r["id"]: r for r in rows}
    a, b = lookup.get(request.args.get("a")), lookup.get(request.args.get("b"))
    charts, diff = [], None
    if a and b:
        fxa, fxb = record_fx(a), record_fx(b)
        unit = "inr" if settings()["currency"] == "inr" and fxa and fxb else "usd"
        va, vb = value_in(a, unit), value_in(b, unit)
        charts = [chart("c_cmp", "bar", ["Record A", "Record B"], [va, vb], unit=unit)]
        diff = {"main": money(vb - va, currency=unit),
                "usd": money(b["charges"] - a["charges"]) if unit == "inr" else None,
                "percent": (f"{(b['charges'] - a['charges']) / a['charges'] * 100:+.1f}%"
                            if a["charges"] > 0 and b["charges"] >= 0 else None),
                "rates_differ": unit == "inr" and fxa["rate"] != fxb["rate"]}
    return page("compare.html", "Cost Comparison", "compare", charts=charts, dated=True,
                rows=rows, a=a, b=b, labels=LABELS, diff=diff, show_rate=True)


@app.route("/what-if")
def whatif():
    latest = fetch_predictions(limit=1)
    a = {k: latest[0][k] for k in FEATURES} if latest else input_defaults()
    b = dict(a)
    if a.get("smoker") in SMOKER:
        b["smoker"] = "no" if a["smoker"] == "yes" else "yes"
    saved = [{"name": p["name"], "data": {k: p[k] for k in FEATURES}} for p in saved_profiles()]
    return page("whatif.html", "What-if Analysis", "whatif", a=a, b=b, saved=saved, show_rate=True)


@app.route("/profiles")
def profiles():
    edit_id = request.args.get("edit", type=int)
    edit = (get_profile(edit_id) or abort(404)) if edit_id else None
    return page("profiles.html", "Saved Profiles", "profiles", saved=saved_profiles(),
                edit=edit, defaults=input_defaults())


@app.route("/analytics")
def analytics():
    where, params = date_filter(request.args)
    params = list(params)
    for key, mapping in (("smoker", SMOKER), ("region", REGION)):
        if request.args.get(key) in mapping:
            where += f" AND {key} = ?"
            params.append(request.args[key])
    rows = [r for r in fetch_predictions(where, params, "created_at ASC, rowid ASC") if r["charges"] >= 0]
    charts, panels = [], []
    currency, priced = chart_rows(rows)
    unpriced, rows = len(rows) - len(priced), priced
    if len(rows) >= 2:
        def add(cid, title, text, kind, data, unit=currency, ytitle="Average predicted charges"):
            panels.append((cid, title, text))
            charts.append(chart(cid, kind, data[0], data[1], unit, ytitle))

        add("c_trend", "Predicted cost over time", "Each point is one saved prediction, in order. "
            "It reflects what was entered, not a market trend.", "line",
            ([to_local(r["created_at"]).strftime("%Y-%m-%d %H:%M:%S") for r in rows],
             [round(value_in(r, currency), 2) for r in rows]), ytitle="Predicted charges")
        add("c_age", "Average by age group", "Mean estimate for each age group you entered.", "bar",
            group_average(rows, lambda r: "Under 30" if r["age"] < 30 else "30-44" if r["age"] < 45
                          else "45-59" if r["age"] < 60 else "60+", ["Under 30", "30-44", "45-59", "60+"], currency))
        add("c_bmi", "Average by BMI group", "Mean estimate within the adult BMI bands.", "bar",
            group_average(rows, lambda r: bmi_band(r["bmi"]),
                          ["Underweight", "Healthy weight", "Overweight", "Obesity"], currency))
        add("c_smoke", "Smoker vs non-smoker", "Mean estimate by smoking status. Other inputs are not "
            "held equal here; use What-if for that.", "bar",
            group_average(rows, lambda r: "Smoker" if r["smoker"] == "yes" else "Non-smoker",
                          ["Non-smoker", "Smoker"], currency))
        add("c_region", "Average by region", "Mean estimate for each region you entered.", "bar",
            group_average(rows, lambda r: r["region"].title(), [k.title() for k in REGION], currency))
        add("c_hist", "Prediction distribution", "Count of estimates in each cost band.", "bar",
            histogram(rows, currency), unit="", ytitle="Predictions")
    return page("analytics.html", "Analytics", "analytics", charts=charts, dated=True,
                count=len(rows), panels=panels, unpriced=unpriced, show_rate=True)


@app.route("/about")
def about():
    importance = feature_importance()
    charts = [chart("c_imp", "bar", [n for n, _ in importance],
                    [round(v, 4) for _, v in importance], ytitle="Importance share")] if importance else []
    return page("about.html", "About Model", "about", charts=charts, importance=importance,
                r2=REPORTED_R2)


@app.route("/how-it-works")
def how():
    return page("how.html", "How It Works", "how")


@app.route("/settings")
def settings_page():
    count = lambda table: db().execute(
        f"SELECT COUNT(*) FROM {table} WHERE owner=?", (owner(),)).fetchone()[0]
    return page("settings.html", "Settings", "settings_page", version=APP_VERSION,
                n_pred=count("predictions"), n_prof=count("profiles"))


@app.route("/help")
def help_page():
    return page("help.html", "Help & Support", "help_page", rows_n=DATASET_ROWS)


# --------------------------------------------------------------------------
# Actions
# --------------------------------------------------------------------------
def body():
    data = request.get_json(silent=True)
    return data if isinstance(data, dict) else {}


def fail(message, status=400, **extra):
    return jsonify(ok=False, error=message, **extra), status


def prediction_payload(record):
    fx = record_fx(record)
    return jsonify(ok=True, id=record["id"], value=record["charges"],
                   formatted=show(record["charges"], fx), reference=other(record["charges"], fx),
                   currency=currency_for(fx), rate_line=rate_text(fx), stale=bool(fx) and not fx["live"],
                   invalid=record["charges"] < 0, when=when(record["created_at"]),
                   inputs={k: record[k] for k in FEATURES},
                   bmi_band=bmi_band(record["bmi"]), warnings=range_warnings(record))


@app.post("/api/predict")
def api_predict():
    data = body()
    inputs, errors = validate_inputs(data)
    if errors:
        return fail("Please correct the highlighted fields.", errors=errors)
    request_key = str(data.get("request_key", ""))[:64] or None
    lookup = "SELECT * FROM predictions WHERE owner=? AND request_key=?"
    if request_key:
        existing = db().execute(lookup, (owner(), request_key)).fetchone()
        if existing and all(existing[k] == inputs[k] for k in FEATURES):
            return prediction_payload(dict(existing))
        if existing:
            request_key = None
    try:
        value = run_model(inputs)
    except RuntimeError as exc:
        return fail(str(exc), 503)
    except Exception:
        app.logger.exception("Prediction failed")
        return fail("The model could not process these inputs.", 500)
    fx = exchange_rate() or {}
    created = now_iso()
    record = dict(inputs, id=f"IV-{created[:10].replace('-', '')}-{secrets.token_hex(4).upper()}",
                  owner=owner(), created_at=created, charges=value, request_key=request_key,
                  fx_rate=fx.get("rate"), fx_date=fx.get("date"), fx_source=fx.get("source"),
                  fx_live=int(fx["live"]) if fx else None)
    columns = ["id", "owner", "created_at", *FEATURES, "charges", "request_key",
               "fx_rate", "fx_date", "fx_source", "fx_live"]
    try:
        db().execute(f"INSERT INTO predictions({','.join(columns)}) VALUES({','.join('?' * len(columns))})",
                     [record[c] for c in columns])
    except sqlite3.IntegrityError:  # simultaneous duplicate submit
        db().rollback()
        existing = db().execute(lookup, (owner(), request_key)).fetchone()
        return prediction_payload(dict(existing)) if existing else fail("Please try again.", 409)
    if settings()["remember_inputs"] == "on":
        save_setting("last_inputs", json.dumps(inputs))
    if value < 0:
        notify("warning", f"{record['id']}: the model returned an invalid negative value.")
    else:
        notify("success", f"{record['id']} saved: {show(value, record_fx(record))} estimated.")
    db().commit()
    return prediction_payload(record)


@app.post("/api/whatif")
def api_whatif():
    data = body()
    results, errors = {}, {}
    for side in ("a", "b"):
        raw = data.get(side) if isinstance(data.get(side), dict) else {}
        results[side], problems = validate_inputs(raw)
        if problems:
            errors[side] = problems
    if errors:
        return fail("Please correct the highlighted fields.", errors=errors)
    out = {}
    fx = exchange_rate()  # one rate for both sides
    try:
        for side, inputs in results.items():
            value = run_model(inputs)
            out[side] = {"inputs": inputs, "value": value, "shown": amount(value, fx),
                         "formatted": show(value, fx), "reference": other(value, fx),
                         "warnings": range_warnings(inputs)}
    except RuntimeError as exc:
        return fail(str(exc), 503)
    a, b = out["a"]["value"], out["b"]["value"]
    return jsonify(ok=True, a=out["a"], b=out["b"], difference=show(b - a, fx),
                   difference_reference=other(b - a, fx), labels=LABELS,
                   currency=currency_for(fx), rate_line=rate_text(fx),
                   percent=f"{(b - a) / a * 100:+.1f}%" if a > 0 and b >= 0 else None,
                   changed=[k for k in FEATURES if results["a"][k] != results["b"][k]])


def profile_from_request():
    data = body()
    inputs, errors = validate_inputs(data)
    name = " ".join(str(data.get("name", "")).split())[:50]
    if not name:
        errors["name"] = "Give the profile a name."
    return name, inputs, errors


@app.post("/api/profiles")
def api_profile_create():
    name, inputs, errors = profile_from_request()
    if errors:
        return fail("Please correct the highlighted fields.", errors=errors)
    if db().execute("SELECT COUNT(*) FROM profiles WHERE owner=?", (owner(),)).fetchone()[0] >= 50:
        return fail("You can save up to 50 profiles. Delete one first.")
    db().execute("INSERT INTO profiles(owner,name,age,sex,bmi,children,smoker,region,updated_at) "
                 "VALUES(?,?,?,?,?,?,?,?,?)",
                 (owner(), name, *[inputs[k] for k in FEATURES], now_iso()))
    notify("success", f"Profile “{name}” saved.")
    db().commit()
    return jsonify(ok=True)


@app.post("/api/profiles/<int:profile_id>")
def api_profile_update(profile_id):
    if not get_profile(profile_id):
        return fail("Profile not found.", 404)
    name, inputs, errors = profile_from_request()
    if errors:
        return fail("Please correct the highlighted fields.", errors=errors)
    db().execute("UPDATE profiles SET name=?,age=?,sex=?,bmi=?,children=?,smoker=?,region=?,updated_at=? "
                 "WHERE id=? AND owner=?",
                 (name, *[inputs[k] for k in FEATURES], now_iso(), profile_id, owner()))
    db().commit()
    return jsonify(ok=True)


@app.post("/api/profiles/<int:profile_id>/delete")
def api_profile_delete(profile_id):
    done = db().execute("DELETE FROM profiles WHERE id=? AND owner=?", (profile_id, owner())).rowcount
    db().commit()
    return jsonify(ok=True) if done else fail("Profile not found.", 404)


@app.post("/api/predictions/<pid>/delete")
def api_prediction_delete(pid):
    done = db().execute("DELETE FROM predictions WHERE id=? AND owner=?", (pid, owner())).rowcount
    db().commit()
    return jsonify(ok=True) if done else fail("Record not found.", 404)


@app.post("/api/predictions/clear")
def api_prediction_clear():
    if body().get("confirm") is not True:
        return fail("Confirmation is required.")
    db().execute("DELETE FROM predictions WHERE owner=?", (owner(),))
    db().commit()
    return jsonify(ok=True)


@app.post("/api/settings")
def api_settings():
    data = body()
    if not data or any(v not in SETTING_CHOICES.get(k, []) for k, v in data.items()):
        return fail("Unknown setting or value.")
    for key, value in data.items():
        save_setting(key, value)
    if data.get("remember_inputs") == "off":
        db().execute("DELETE FROM settings WHERE owner=? AND key='last_inputs'", (owner(),))
    db().commit()
    return jsonify(ok=True)


@app.post("/api/settings/reset")
def api_settings_reset():
    db().execute("DELETE FROM settings WHERE owner=?", (owner(),))
    db().commit()
    return jsonify(ok=True)


@app.post("/api/notifications/read")
def api_notifications_read():
    db().execute("UPDATE notifications SET is_read=1 WHERE owner=?", (owner(),))
    db().commit()
    return jsonify(ok=True)


# --------------------------------------------------------------------------
# Downloads, health and errors
# --------------------------------------------------------------------------
@app.route("/report/<pid>.pdf")
def report(pid):
    record = get_prediction(pid) or abort(404)
    return send_file(build_pdf(record), mimetype="application/pdf", as_attachment=True,
                     download_name=f"insuravista-{record['id']}.pdf")


@app.route("/export.csv")
def export_csv():
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["prediction_id", "created_at_utc", *FEATURES, "predicted_charges_usd", "valid",
                     "usd_to_inr_rate", "rate_date", "rate_source", "rate_was_live",
                     "predicted_charges_inr"])
    for r in fetch_predictions():
        writer.writerow([r["id"], r["created_at"], *[r[k] for k in FEATURES],
                         f"{r['charges']:.2f}", "yes" if r["charges"] >= 0 else "no",
                         r["fx_rate"] or "", r["fx_date"] or "", r["fx_source"] or "",
                         ("yes" if r["fx_live"] else "no") if r["fx_rate"] else "",
                         f"{r['charges'] * r['fx_rate']:.2f}" if r["fx_rate"] else ""])
    return Response(buf.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=insuravista-history.csv"})


_plotly_source = None


@app.route("/vendor/plotly.js")
def plotly_js():
    """Serve Plotly from the installed Python package, so no CDN is needed."""
    global _plotly_source
    if _plotly_source is None:
        try:
            from plotly.offline import get_plotlyjs
            _plotly_source = get_plotlyjs()
        except Exception:
            app.logger.warning("Plotly is not installed; using built-in bar charts.")
            return Response("/* Plotly unavailable */", mimetype="application/javascript")
    return Response(_plotly_source, mimetype="application/javascript",
                    headers={"Cache-Control": "public, max-age=604800"})


@app.route("/healthz")
def healthz():
    ready = get_model() is not None
    return jsonify(status="ok" if ready else "model_unavailable", model_loaded=ready), 200 if ready else 503


@app.after_request
def security_headers(response):
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "SAMEORIGIN"
    response.headers["Referrer-Policy"] = "same-origin"
    if response.mimetype == "text/html":
        response.headers["Cache-Control"] = "no-store"
    return response


def error_page(status, title, message):
    if request.path.startswith("/api/"):
        return fail(message, status)
    if "uid" not in session:
        return message, status
    return page("error.html", title, "", message=message), status


@app.errorhandler(404)
def not_found(_e):
    return error_page(404, "Page not found", "That page or record does not exist.")


@app.errorhandler(500)
def server_error(_e):
    return error_page(500, "Something went wrong", "An unexpected error occurred. Please try again.")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
