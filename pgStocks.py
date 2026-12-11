"""
Stock & Fund Performance Tracker  (pgStocks.py)
===============================================

A Streamlit dashboard that compares the normalized price performance of stocks,
ETFs, mutual funds and indexes, overlays rolling beta / Sharpe ratio against a
baseline index, discovers "peer" securities automatically from Yahoo Finance,
and lets each user save named dashboard configurations.

Run it
------
    uv run --env-file .env run streamlit run pgStocks.py

How one page load works
-----------------------
Streamlit re-executes this script from top to bottom on EVERY interaction
(each click, each edit).  ``main()`` therefore reads like a pipeline:

    1. Initialise the SQLite databases and draw the title, sign-in box and the
       (optional) database-administration panel.
    2. Load the "store" for the current identity: the guest JSON file, or the
       signed-in user's rows in the users database.
    3. Copy the store into ``st.session_state`` when the identity or the selected
       configuration changed, so the widgets show the saved values.
    4. Draw the sidebar widgets.  Every widget has a ``key``; Streamlit keeps its
       value in ``st.session_state[key]``, which is the single source of truth.
    5. Snapshot those values into ``current_state`` and persist it.
    6. Resolve peers (Yahoo metadata plus an optional screener lookup).
    7. Load prices: saved snapshot -> shared ticker cache -> yfinance download.
    8. Handle the "Save As New" / "Update Loaded Config" buttons.
    9. Draw the chart, the risk-metrics table, the peer table and the price table.

Layout of this file
-------------------
     1. Imports
     2. Constants and default settings
     3. Database models                  (users and their saved configurations)
     4. Authentication                   (password hashing, create/sign-in/delete)
     5. Settings state                   (normalise, snapshot, apply to session)
     6. Store persistence                (guest JSON file / per-user database)
     7. Administration helpers           (admin password, copy configurations)
     8. Generic helpers                  (ticker parsing, formatting, errors)
     9. Price data                       (snapshots, shared-cache downloads)
    10. Security metadata                (Yahoo lookup, display names)
    11. Peer discovery                   (name normalising, funds, stocks, tables)
    12. Charts and risk metrics
    13. Streamlit UI building blocks     (sign-in, admin panel, sidebar, sections)
    14. Entry point                      (``main``)

Data shapes used throughout
---------------------------
settings state   dict with exactly the keys of ``DEFAULT_STATE``; the keys match the
                 sidebar widget keys, except ``risk_free_rate`` (a fraction here,
                 shown as a percentage in the widget ``risk_free_rate_pct``).
store            ``{"current_state": <settings state>,
                    "saved_configurations": {name: <saved configuration>},
                    "selected_configuration": <name, system-defaults marker, or None>}``
saved config     ``{"name", "state", "data_cache", "created_at", "updated_at"}``
data_cache       A price snapshot stored with a saved configuration:
                 ``{"symbols", "requested_start", "requested_end", "data_start",
                 "data_end", "rows", "stored_at", "prices"}``.

Where data lives (all under the platform config directory, e.g. ~/.config/pgStocks)
-----------------------------------------------------------------------------------
    state.json                   guest settings and saved configurations
    pgStocks_users.db            user accounts and their saved configurations
    pgStocks_ticker_cache.db     shared ticker metadata and price history
                                 (managed by ``ticker_cache.py``)

Known quirks (documented, deliberately left unchanged by this reorganisation)
-----------------------------------------------------------------------------
    * Leaving "Baseline Index" empty raises a KeyError (see ``_build_performance_figure``).
    * ``_normalize_strategy_name`` strips words by blind substring replacement,
      so "Clean" becomes "EAN".  It only affects peer de-duplication.
    * The "provider diversity was relaxed" note computed while selecting fund peers
      is discarded by ``discover_peer_funds`` and never shown.
    * Every rerun re-saves the whole store (see ``_save_user_store``).
"""

# ============================================================================
# 1. IMPORTS
# ============================================================================
import datetime
import hashlib
import hmac
import json
import math
import os
import re
import secrets
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
import yfinance as yf
from peewee import CharField, DateTimeField, ForeignKeyField, Model, SqliteDatabase, TextField
from platformdirs import user_config_dir

from ticker_cache import (
    fetch_history_with_cache,
    initialize_ticker_cache_database,
    load_ticker_cache_entry,
    refresh_ticker_metadata,
)

# ============================================================================
# 2. CONSTANTS AND DEFAULT SETTINGS
# ============================================================================

# --- Application identity and file locations -------------------------------
APP_NAME = "pgStocks"
APP_TITLE = "Stock Performance Tracker"  # browser-tab title and page heading

# ``ticker_cache.py`` computes the same directory independently for its database.
CONFIG_DIR = Path(user_config_dir(APP_NAME, APP_NAME))
STATE_FILE = CONFIG_DIR / "state.json"  # guest settings (JSON)
DB_FILE = CONFIG_DIR / "pgStocks_users.db"  # user accounts (SQLite)
# Older versions kept the guest state next to the script; it is still read as a fallback.
LEGACY_STATE_FILE = Path(__file__).with_name("pgStocks_state.json")

# --- Financial calculation settings ----------------------------------------
TRADING_DAYS_PER_YEAR = 252  # used to annualise the Sharpe ratio
ROLLING_WINDOW = 30  # trading days in the rolling beta / Sharpe calculations

# --- Peer discovery settings -----------------------------------------------
MAX_AUTO_PEERS = 10  # upper bound of the "Target Auto Peer Count" slider
FUND_PEER_CANDIDATE_COUNT = 100  # funds requested from the Yahoo screener
STOCK_PEER_CANDIDATE_COUNT = 250  # stocks requested from the Yahoo screener
LOOKUP_CACHE_TTL_SECONDS = 3600  # how long Streamlit memoises metadata / peer lookups
# Exchange codes treated as "primary" US listings when ranking stock peers.
MAJOR_US_EQUITY_EXCHANGES = {"NCM", "NGM", "NMS", "NYQ", "ASE", "BTS"}

# --- Security metadata refresh policy (see _fetch_security_metadata_cached) --
METADATA_REFRESH_INTERVAL = datetime.timedelta(hours=24)  # healthy cached entries
METADATA_ERROR_RETRY_INTERVAL = datetime.timedelta(hours=1)  # entries that hold an error

# --- Authentication settings -----------------------------------------------
PASSWORD_HASH_ITERATIONS = 250_000  # PBKDF2 rounds for newly created hashes
DEFAULT_DATABASE_ADMIN_PASSWORD = "Admin"
# Original hash format (fixed salt, 100k rounds, bare hex digest).  Still accepted at
# sign-in and silently upgraded to the salted format afterwards.
LEGACY_PASSWORD_SALT = b"pgStocks_auth_salt"
LEGACY_PASSWORD_ITERATIONS = 100_000

# --- Saved configuration bookkeeping ---------------------------------------
DEFAULT_CONFIG_NAME = "Default"  # created automatically for every new account
# A built-in choice in the saved-configuration selector; it is never a saved config.
SYSTEM_DEFAULTS_OPTION = "__pgstocks_system_defaults__"
SYSTEM_DEFAULTS_LABEL = "<System Defaults>"
# Pseudo identifiers the admin "copy configuration" tool uses for the guest's data.
GUEST_ADMIN_SOURCE = "__guest_local_settings__"
GUEST_CURRENT_CONFIG = "__current_guest_settings__"

# Default sidebar settings.  The keys double as ``st.session_state`` widget keys.
DEFAULT_STATE = {
    "tickers_input": "^dji, ^GSPC, ^rut, ^ixic, \nvtsax, fcntx, ponax, \nORCL, MSFT,",
    "market_input": "^GSPC",  # baseline index for beta / Sharpe
    "selected_period": "5 Years",  # a key of PERIOD_OPTIONS
    "show_beta": True,
    "show_sharpe": False,
    "risk_free_rate": 0.035,  # annual rate as a fraction (widget shows 3.5 %)
    "peer_source_input": "VTSAX",  # security whose peers are discovered
    "manual_peer_input": "",
    "enable_auto_peers": True,
    "include_peers_in_chart": True,
    "peer_count": 5,
}

# Selectable look-back periods: label -> offset subtracted from today.
# ``None`` means "all available history" (the chart start is clamped by the data).
PERIOD_OPTIONS = {
    "Max": None,
    "5 Years": pd.DateOffset(years=5),
    "3 Years": pd.DateOffset(years=3),
    "2 Years": pd.DateOffset(years=2),
    "1 Year": pd.DateOffset(years=1),
    "6 Months": pd.DateOffset(months=6),
    "3 Months": pd.DateOffset(months=3),
    "1 Month": pd.DateOffset(months=1),
}
PERIOD_LABELS = list(PERIOD_OPTIONS.keys())

# The users database.  Creating the object is free; the file is only touched when
# ``_ensure_user_database`` connects (inside ``main``), so importing this module
# (for example from the tests) has no side effects.
DATABASE = SqliteDatabase(DB_FILE, pragmas={"foreign_keys": 1})


# ============================================================================
# 3. DATABASE MODELS  (user accounts and their saved configurations)
# ============================================================================
def _utc_now():
    """Current UTC time as a naive ``datetime`` (what the database columns store)."""
    return datetime.datetime.now(datetime.UTC).replace(tzinfo=None)


def _utc_now_iso():
    """Current UTC time as an ISO-8601 string (used inside JSON payloads)."""
    return _utc_now().isoformat()


class BaseModel(Model):
    """Base class that binds every model to the users database."""

    class Meta:
        database = DATABASE


class User(BaseModel):
    """An account.  ``current_state`` mirrors the user's last sidebar settings."""

    username = CharField(unique=True)
    password_hash = CharField()  # "pbkdf2_sha256$<iterations>$<salt hex>$<digest hex>"
    created_at = DateTimeField(default=_utc_now)
    last_login = DateTimeField(null=True)
    last_used_config = CharField(null=True)  # name restored automatically at sign-in
    current_state = TextField(null=True)  # JSON settings state


class UserConfiguration(BaseModel):
    """A named, saved dashboard setup belonging to one user."""

    user = ForeignKeyField(User, backref="configurations", on_delete="CASCADE")
    name = CharField()
    state = TextField()  # JSON settings state
    data_cache = TextField(null=True)  # JSON price snapshot (may be large)
    created_at = DateTimeField(default=_utc_now)
    updated_at = DateTimeField(default=_utc_now)

    class Meta:
        database = DATABASE
        indexes = ((("user", "name"), True),)  # a user's configuration names are unique


def _ensure_user_database():
    """Create the config directory, open the connection and create missing tables."""
    DB_FILE.parent.mkdir(parents=True, exist_ok=True)
    DATABASE.connect(reuse_if_open=True)
    DATABASE.create_tables([User, UserConfiguration])


def _json_dumps(value):
    """Serialise ``value`` to indented JSON, stringifying anything non-JSON (dates)."""
    return json.dumps(value, indent=2, default=str)


def _json_loads(value):
    """Parse JSON text, returning ``None`` for empty or malformed input."""
    if not value:
        return None
    try:
        return json.loads(value)
    except (TypeError, json.JSONDecodeError):
        return None


# ============================================================================
# 4. AUTHENTICATION  (password hashing and account management)
# ============================================================================
def _hash_password(password):
    """Hash a password with PBKDF2-HMAC-SHA256 and a fresh random 16-byte salt.

    Returns ``"pbkdf2_sha256$<iterations>$<salt hex>$<digest hex>"``, or ``None`` when
    no password is given.
    """
    if password is None:
        return None
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt, PASSWORD_HASH_ITERATIONS
    )
    return f"pbkdf2_sha256${PASSWORD_HASH_ITERATIONS}${salt.hex()}${digest.hex()}"


def _verify_password(password, stored_hash):
    """Check ``password`` against a stored hash.

    Returns ``(matches, needs_upgrade)``.  ``needs_upgrade`` is True only when the
    hash uses the legacy fixed-salt format, so the caller can re-hash after sign-in.
    """
    if not password or not stored_hash:
        return False, False

    # Current format: pbkdf2_sha256$iterations$salt$digest
    if stored_hash.startswith("pbkdf2_sha256$"):
        try:
            algorithm, iterations, salt_hex, expected_hex = stored_hash.split("$", 3)
            if algorithm != "pbkdf2_sha256":
                return False, False
            actual = hashlib.pbkdf2_hmac(
                "sha256",
                password.encode("utf-8"),
                bytes.fromhex(salt_hex),
                int(iterations),
            ).hex()
        except (TypeError, ValueError):
            return False, False  # malformed hash
        return hmac.compare_digest(actual, expected_hex), False

    # Legacy format: the bare hex digest produced with a fixed, shared salt.
    legacy_digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        LEGACY_PASSWORD_SALT,
        LEGACY_PASSWORD_ITERATIONS,
    ).hex()
    return hmac.compare_digest(legacy_digest, stored_hash), True


def _authenticate_user(username, password):
    """Validate credentials.  Returns the ``User`` (and records the login) or ``None``."""
    if not username or not password:
        return None
    user = User.get_or_none(User.username == str(username).strip())
    if user:
        password_matches, legacy_hash = _verify_password(password, user.password_hash)
    else:
        password_matches, legacy_hash = False, False
    if user and password_matches:
        if legacy_hash:
            user.password_hash = _hash_password(password)  # upgrade to the salted format
        user.last_login = _utc_now()
        user.save()
        return user
    return None


def _create_user(username, password):
    """Create an account plus its "Default" configuration.

    Returns the new ``User``, or ``None`` when the name or password is empty or the
    username is already taken.
    """
    name = str(username or "").strip()
    if not name or not password:
        return None
    if User.get_or_none(User.username == name):
        return None

    user = User.create(
        username=name,
        password_hash=_hash_password(password),
        created_at=_utc_now(),
        last_used_config=DEFAULT_CONFIG_NAME,
        current_state=_json_dumps(DEFAULT_STATE.copy()),
    )

    UserConfiguration.create(
        user=user,
        name=DEFAULT_CONFIG_NAME,
        state=_json_dumps(DEFAULT_STATE.copy()),
        data_cache=None,
        created_at=_utc_now(),
        updated_at=_utc_now(),
    )

    return user


def _delete_user(username):
    """Delete an account and (through the cascade) all of its configurations."""
    if not username:
        return False
    user = User.get_or_none(User.username == str(username).strip())
    if not user:
        return False
    user.delete_instance(recursive=True, delete_nullable=True)
    return True


def _set_user_password(username, password):
    """Replace a user's password hash.  Returns False for a blank password or unknown user."""
    if not password:
        return False
    user = User.get_or_none(User.username == str(username or "").strip())
    if not user:
        return False
    user.password_hash = _hash_password(password)
    user.save()
    return True


# ============================================================================
# 5. SETTINGS STATE  (normalise, snapshot from widgets, apply to widgets)
# ============================================================================
def _default_store():
    """A fresh store with the built-in settings selected as its Default configuration."""
    default_state = DEFAULT_STATE.copy()
    created_at = _utc_now_iso()
    return {
        "current_state": default_state.copy(),
        "saved_configurations": {
            DEFAULT_CONFIG_NAME: {
                "name": DEFAULT_CONFIG_NAME,
                "state": default_state.copy(),
                "data_cache": None,
                "created_at": created_at,
                "updated_at": created_at,
            }
        },
        "selected_configuration": DEFAULT_CONFIG_NAME,
    }


def _normalize_state(state):
    """Return a complete settings state: defaults overlaid with any known saved keys.

    Unknown keys are dropped and missing keys fall back to ``DEFAULT_STATE``, which
    keeps older or hand-edited saved files loadable.
    """
    normalized = DEFAULT_STATE.copy()
    if isinstance(state, dict):
        normalized.update({key: state[key] for key in DEFAULT_STATE if key in state})
    return normalized


def _normalize_saved_configurations(saved_configurations):
    """Clean the ``saved_configurations`` mapping read from the guest JSON file.

    Accepts the current shape (a dict per configuration) and the oldest shape (a bare
    name with no payload), always returning dicts with the five standard keys.
    Entries with a blank name are skipped.
    """
    normalized = {}
    if not isinstance(saved_configurations, dict):
        return normalized

    for raw_name, payload in saved_configurations.items():
        if isinstance(payload, dict):
            name = str(payload.get("name") or raw_name).strip()
            # Very old files stored the settings directly in the payload.
            state = _normalize_state(payload.get("state", payload))
            data_cache = payload.get("data_cache") if isinstance(payload.get("data_cache"), dict) else None
            created_at = payload.get("created_at")
            updated_at = payload.get("updated_at")
        else:
            name = str(raw_name).strip()
            state = _normalize_state({})
            data_cache = None
            created_at = None
            updated_at = None

        if not name:
            continue

        normalized[name] = {
            "name": name,
            "state": state,
            "data_cache": data_cache,
            "created_at": created_at,
            "updated_at": updated_at,
        }

    return normalized


def _build_current_state():
    """Snapshot the sidebar widgets (via ``st.session_state``) into a settings state.

    Values are cleaned the same way every time: tickers are stripped and upper-cased,
    booleans and numbers are coerced, and the risk-free rate is converted from the
    widget's percentage to the fraction stored in the state.
    """
    return {
        "tickers_input": st.session_state.get("tickers_input", DEFAULT_STATE["tickers_input"]),
        "market_input": str(
            st.session_state.get("market_input", DEFAULT_STATE["market_input"])
        ).strip().upper(),
        "selected_period": st.session_state.get(
            "selected_period", DEFAULT_STATE["selected_period"]
        ),
        "show_beta": bool(st.session_state.get("show_beta", DEFAULT_STATE["show_beta"])),
        "show_sharpe": bool(
            st.session_state.get("show_sharpe", DEFAULT_STATE["show_sharpe"])
        ),
        "risk_free_rate": float(
            st.session_state.get(
                "risk_free_rate_pct", float(DEFAULT_STATE["risk_free_rate"]) * 100
            )
        )
        / 100,
        "peer_source_input": str(
            st.session_state.get(
                "peer_source_input", DEFAULT_STATE["peer_source_input"]
            )
        ).strip().upper(),
        "manual_peer_input": st.session_state.get(
            "manual_peer_input", DEFAULT_STATE["manual_peer_input"]
        ),
        "enable_auto_peers": bool(
            st.session_state.get(
                "enable_auto_peers", DEFAULT_STATE["enable_auto_peers"]
            )
        ),
        "include_peers_in_chart": bool(
            st.session_state.get(
                "include_peers_in_chart", DEFAULT_STATE["include_peers_in_chart"]
            )
        ),
        "peer_count": int(
            st.session_state.get("peer_count", DEFAULT_STATE["peer_count"])
        ),
    }


def _apply_state_to_session(state, configuration_name=None):
    """Push a settings state into ``st.session_state`` so the widgets display it.

    Also records the active saved configuration (or the system-defaults marker), and
    pre-fills the selector and the "Name for saving" box with its name when applicable.
    """
    normalized = _normalize_state(state)
    for key, value in normalized.items():
        st.session_state[key] = value
    # The widget works in percent, the state in fractions.
    st.session_state["risk_free_rate_pct"] = float(normalized["risk_free_rate"]) * 100
    is_system_defaults = configuration_name == SYSTEM_DEFAULTS_OPTION
    st.session_state["active_config_name"] = configuration_name
    st.session_state["saved_config_selector"] = (
        SYSTEM_DEFAULTS_OPTION if is_system_defaults else configuration_name or ""
    )
    st.session_state["config_name_input"] = (
        "" if is_system_defaults else configuration_name or ""
    )


def _build_saved_configuration(name, state, data_cache=None, existing_entry=None):
    """Create a saved-configuration record, keeping ``created_at`` of an existing one."""
    timestamp = _utc_now_iso()
    return {
        "name": name,
        "state": _normalize_state(state),
        "data_cache": data_cache,
        "created_at": (
            (existing_entry or {}).get("created_at") if existing_entry else None
        )
        or timestamp,
        "updated_at": timestamp,
    }


def _saved_configuration_summary(configuration_entry):
    """One-line caption describing a saved configuration's stored price snapshot."""
    if not configuration_entry:
        return "No saved configuration selected."

    data_cache = configuration_entry.get("data_cache") or {}
    if not data_cache:
        return "Saved settings available. No price snapshot has been stored yet."

    symbol_count = len(data_cache.get("symbols", []))
    row_count = data_cache.get("rows", 0)
    start_label = data_cache.get("data_start") or "N/A"
    end_label = data_cache.get("data_end") or "N/A"
    updated_label = _format_timestamp(data_cache.get("stored_at"), include_time=True)
    return (
        f"{symbol_count} symbols | {row_count} rows | {start_label} to {end_label} "
        f"| cached {updated_label}"
    )


# ============================================================================
# 6. STORE PERSISTENCE  (guest JSON file / per-user database)
# ============================================================================
# Both back ends read and write the same "store" shape (see the module docstring), so
# the rest of the app does not care which one is in use: ``load_application_store``
# and ``save_application_store`` pick one based on whether someone is signed in.

def load_state_store():
    """Read the guest store from ``state.json`` (or the legacy file next to the script).

    Any problem (missing file, bad JSON, wrong type) yields a fresh default store.
    Three on-disk shapes are accepted: the current store, the older "settings only"
    dict, and anything unrecognisable (ignored).
    """
    state_file = STATE_FILE if STATE_FILE.exists() else LEGACY_STATE_FILE
    if not state_file.exists():
        return _default_store()

    try:
        saved_payload = json.loads(state_file.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return _default_store()

    if not isinstance(saved_payload, dict):
        return _default_store()

    if "current_state" in saved_payload or "saved_configurations" in saved_payload:
        current_state = _normalize_state(saved_payload.get("current_state"))
        saved_configurations = _normalize_saved_configurations(
            saved_payload.get("saved_configurations")
        )
        selected_configuration = saved_payload.get("selected_configuration")
    else:
        # Oldest format: the file held just the settings.
        current_state = _normalize_state(saved_payload)
        saved_configurations = {}
        selected_configuration = None

    if not saved_configurations:
        default_entry = _default_store()["saved_configurations"][DEFAULT_CONFIG_NAME]
        default_entry["state"] = current_state.copy()
        saved_configurations[DEFAULT_CONFIG_NAME] = default_entry
        selected_configuration = DEFAULT_CONFIG_NAME
    elif (
        selected_configuration != SYSTEM_DEFAULTS_OPTION
        and selected_configuration not in saved_configurations
    ):
        selected_configuration = None

    return {
        "current_state": current_state,
        "saved_configurations": saved_configurations,
        "selected_configuration": selected_configuration,
    }


def save_state_store(store):
    """Write the guest store to ``state.json``; show a sidebar warning if that fails."""
    try:
        STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
        STATE_FILE.write_text(json.dumps(store, indent=2), encoding="utf-8")
    except OSError as exc:
        st.sidebar.warning(f"Could not save local settings: {exc}")


def _load_user_store(username):
    """Build a store from a user's database rows.

    Unknown users get a default store.  A user with no configurations gets an
    in-memory "Default" one (it is written to the database on the next save).  The
    selected configuration is the user's last-used one, falling back to "Default".
    The system-defaults marker restores the user's current state, including any edits
    made after loading the built-in defaults.
    """
    user = User.get_or_none(User.username == str(username).strip())
    if not user:
        return _default_store()

    saved_configurations = {}
    for config in UserConfiguration.select().where(UserConfiguration.user == user):
        configuration_state = _normalize_state(_json_loads(config.state) or {})
        configuration_data_cache = _json_loads(config.data_cache)
        saved_configurations[config.name] = {
            "name": config.name,
            "state": configuration_state,
            "data_cache": configuration_data_cache,
            "created_at": config.created_at.isoformat(),
            "updated_at": config.updated_at.isoformat(),
        }

    selected_configuration = (
        user.last_used_config
        if user.last_used_config == SYSTEM_DEFAULTS_OPTION
        or user.last_used_config in saved_configurations
        else None
    )

    if not selected_configuration and DEFAULT_CONFIG_NAME in saved_configurations:
        selected_configuration = DEFAULT_CONFIG_NAME

    if not saved_configurations:
        saved_configurations[DEFAULT_CONFIG_NAME] = {
            "name": DEFAULT_CONFIG_NAME,
            "state": _normalize_state(DEFAULT_STATE.copy()),
            "data_cache": None,
            "created_at": _utc_now_iso(),
            "updated_at": _utc_now_iso(),
        }
        selected_configuration = DEFAULT_CONFIG_NAME

    if selected_configuration == SYSTEM_DEFAULTS_OPTION:
        current_state = _normalize_state(
            _json_loads(user.current_state) or DEFAULT_STATE.copy()
        )
    elif selected_configuration:
        current_state = _normalize_state(
            saved_configurations[selected_configuration]["state"]
        )
    else:
        current_state = _normalize_state(_json_loads(user.current_state) or DEFAULT_STATE.copy())

    return {
        "current_state": current_state,
        "saved_configurations": saved_configurations,
        "selected_configuration": selected_configuration,
    }


def _save_user_store(username, store):
    """Write a store back to the database: the user's row plus every configuration.

    NOTE: every configuration is rewritten (state, price snapshot and ``updated_at``)
    on EVERY call, and ``main`` calls this on every rerun.  It works, but it is the
    largest source of wasted I/O in the app; saving only when something changed would
    avoid it.  Configurations deleted from the in-memory store are not deleted here.
    """
    user = User.get_or_none(User.username == str(username).strip())
    if not user:
        return

    user.current_state = _json_dumps(store.get("current_state", DEFAULT_STATE.copy()))
    user.last_used_config = store.get("selected_configuration")
    user.save()

    existing_configs = {
        config.name: config
        for config in UserConfiguration.select().where(UserConfiguration.user == user)
    }

    for name, payload in (store.get("saved_configurations") or {}).items():
        data_cache = payload.get("data_cache")
        if name in existing_configs:
            existing_configs[name].state = _json_dumps(payload.get("state", {}))
            existing_configs[name].data_cache = _json_dumps(data_cache) if data_cache else None
            existing_configs[name].updated_at = _utc_now()
            existing_configs[name].save()
        else:
            UserConfiguration.create(
                user=user,
                name=name,
                state=_json_dumps(payload.get("state", {})),
                data_cache=_json_dumps(data_cache) if data_cache else None,
                created_at=_utc_now(),
                updated_at=_utc_now(),
            )


def load_application_store():
    """Load the store for whoever is using the app (signed-in user, else the guest)."""
    if st.session_state.get("logged_in_user"):
        return _load_user_store(st.session_state["logged_in_user"])
    return load_state_store()


def save_application_store(store):
    """Save the store for whoever is using the app (signed-in user, else the guest)."""
    if st.session_state.get("logged_in_user"):
        _save_user_store(st.session_state["logged_in_user"], store)
    else:
        save_state_store(store)


def _persist_store(
    state_store, saved_configurations, selected_configuration, current_state=None
):
    """Update the in-memory store with the given pieces, then save it.

    ``current_state`` is optional because some callers (saving a snapshot, say) leave
    the already-stored current settings untouched.
    """
    if current_state is not None:
        state_store["current_state"] = current_state
    state_store["saved_configurations"] = saved_configurations
    state_store["selected_configuration"] = selected_configuration
    save_application_store(state_store)


# ============================================================================
# 7. ADMINISTRATION HELPERS  (admin password, copying configurations)
# ============================================================================
def _database_admin_password():
    """Return the configured admin password, falling back to the built-in default.

    Looked up, in order, in: the ``PGSTOCKS_ADMIN_PASSWORD`` environment variable,
    the ``admin_password`` Streamlit secret, ``[pgstocks] admin_password``, then
    ``DEFAULT_DATABASE_ADMIN_PASSWORD``.
    """
    configured_password = os.getenv("PGSTOCKS_ADMIN_PASSWORD")
    if configured_password:
        return configured_password
    try:
        configured_password = st.secrets.get("admin_password")
        if configured_password:
            return str(configured_password)
        pgstocks_settings = st.secrets.get("pgstocks", {})
        if isinstance(pgstocks_settings, dict):
            configured_password = pgstocks_settings.get("admin_password")
    except Exception:
        # A secrets file is optional, including on Streamlit Community Cloud.
        configured_password = None
    return str(configured_password) if configured_password else DEFAULT_DATABASE_ADMIN_PASSWORD


def _guest_configurations_for_admin():
    """The guest's saved configurations plus a pseudo entry for the current guest settings."""
    guest_store = load_state_store()
    configurations = dict(guest_store.get("saved_configurations") or {})
    configurations[GUEST_CURRENT_CONFIG] = {
        "name": "Current guest settings",
        "state": guest_store.get("current_state", DEFAULT_STATE.copy()),
        "data_cache": None,
    }
    return configurations


def _copy_configuration_to_users(
    source_username,
    source_config_name,
    destination_usernames,
    *,
    destination_config_name=None,
    overwrite=False,
):
    """Copy one saved configuration (settings and price snapshot) to other users.

    The source is either a real user, or the guest when ``source_username`` is
    ``GUEST_ADMIN_SOURCE``.  Existing same-named destination configurations are only
    replaced when ``overwrite`` is True.  All writes happen in one transaction.

    Returns ``(succeeded, message)``; the message is meant for display.
    """
    # --- 1. Read the source configuration ---------------------------------
    if source_username == GUEST_ADMIN_SOURCE:
        source_config = _guest_configurations_for_admin().get(source_config_name)
        if not source_config:
            return False, "Guest source configuration was not found."
        source_config_state = _json_dumps(source_config.get("state", {}))
        source_config_cache = (
            _json_dumps(source_config.get("data_cache"))
            if source_config.get("data_cache")
            else None
        )
        source_config_display_name = source_config.get("name") or source_config_name
    else:
        source_user = User.get_or_none(
            User.username == str(source_username or "").strip()
        )
        if not source_user:
            return False, "Source user was not found."
        source_config = UserConfiguration.get_or_none(
            (UserConfiguration.user == source_user)
            & (UserConfiguration.name == str(source_config_name or "").strip())
        )
        if not source_config:
            return False, "Source configuration was not found."
        source_config_state = source_config.state
        source_config_cache = source_config.data_cache
        source_config_display_name = source_config.name

    # --- 2. Validate the destinations -------------------------------------
    destination_name = str(
        destination_config_name or source_config_display_name
    ).strip()
    if destination_name == SYSTEM_DEFAULTS_OPTION:
        return False, "That configuration name is reserved for the built-in selector option."
    destination_names = list(dict.fromkeys(  # de-duplicated, order preserved
        str(username).strip()
        for username in (destination_usernames or [])
        if str(username).strip()
    ))
    if not destination_name or not destination_names:
        return False, "Choose a destination name and at least one destination user."

    destinations = list(User.select().where(User.username.in_(destination_names)))
    if len(destinations) != len(destination_names):
        return False, "One or more destination users no longer exist."

    existing_destinations = [
        user.username
        for user in destinations
        if UserConfiguration.get_or_none(
            (UserConfiguration.user == user)
            & (UserConfiguration.name == destination_name)
        )
    ]
    if existing_destinations and not overwrite:
        return False, (
            "That configuration already exists for: "
            f"{', '.join(existing_destinations)}. Enable overwrite to replace it."
        )

    # --- 3. Write (all or nothing) ----------------------------------------
    now = _utc_now()
    with DATABASE.atomic():
        for user in destinations:
            target = UserConfiguration.get_or_none(
                (UserConfiguration.user == user)
                & (UserConfiguration.name == destination_name)
            )
            if target:
                target.state = source_config_state
                target.data_cache = source_config_cache
                target.updated_at = now
                target.save()
            else:
                UserConfiguration.create(
                    user=user,
                    name=destination_name,
                    state=source_config_state,
                    data_cache=source_config_cache,
                    created_at=now,
                    updated_at=now,
                )
    return True, f"Copied '{source_config_display_name}' to {len(destinations)} user(s)."


# ============================================================================
# 8. GENERIC HELPERS  (ticker parsing, number formatting, error classification)
# ============================================================================
class TransientLookupError(RuntimeError):
    """A temporary upstream failure (rate limit, 401, timeout) that must not be cached.

    Raising instead of returning is deliberate: ``st.cache_data`` does not cache
    exceptions, so the lookup is simply retried on the next rerun.
    """

    def __init__(self, message, metadata=None):
        super().__init__(message)
        self.metadata = metadata


def parse_ticker_input(raw_value):
    """Split a comma-separated string into unique, upper-cased tickers (order kept)."""
    tickers = []
    seen = set()
    for value in raw_value.split(","):
        ticker = value.strip().upper()
        if ticker and ticker not in seen:
            seen.add(ticker)
            tickers.append(ticker)
    return tickers


def dedupe_tickers(values):
    """Strip, upper-case and de-duplicate an iterable of tickers (order kept, blanks dropped)."""
    deduped = []
    seen = set()
    for value in values:
        ticker = value.strip().upper()
        if ticker and ticker not in seen:
            seen.add(ticker)
            deduped.append(ticker)
    return deduped


def _first_present(mapping, keys):
    """Return the first value among ``keys`` that is not None, "" or [] (else None).

    Yahoo spells the same field differently across endpoints, so callers pass
    several candidate key names in priority order.
    """
    for key in keys:
        value = mapping.get(key)
        if value not in (None, "", []):
            return value
    return None


def _to_float(value):
    """Convert to ``float``, or return ``None`` if that is impossible."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _format_assets(value):
    """Format a dollar amount compactly: ``$2.29T``, ``$347.78B``, ``$12.5M`` or ``$1,234``."""
    if value is None or pd.isna(value):
        return "N/A"
    absolute_value = abs(float(value))
    if absolute_value >= 1_000_000_000_000:
        return f"${value / 1_000_000_000_000:.2f}T"
    if absolute_value >= 1_000_000_000:
        return f"${value / 1_000_000_000:.2f}B"
    if absolute_value >= 1_000_000:
        return f"${value / 1_000_000:.1f}M"
    return f"${value:,.0f}"


def _format_price(value, currency="USD"):
    """Format a price as ``1,234.56 USD`` (``N/A`` when missing)."""
    if value is None or pd.isna(value):
        return "N/A"
    currency_code = (currency or "USD").upper()
    return f"{float(value):,.2f} {currency_code}"


def _format_percent(value):
    """Format a number that is already a percentage, e.g. ``0.42`` -> ``0.42%``."""
    if value is None or pd.isna(value):
        return "N/A"
    return f"{float(value):.2f}%"


def _format_timestamp(value, *, include_time=False):
    """Format a timestamp-like value as ``YYYY-MM-DD`` (optionally with ``HH:MM``).

    Empty values give ``N/A``; unparseable ones are returned as plain text.
    """
    if not value:
        return "N/A"

    try:
        timestamp = pd.Timestamp(value)
    except (TypeError, ValueError):
        return str(value)

    timestamp = timestamp.tz_localize(None) if timestamp.tzinfo else timestamp
    return timestamp.strftime("%Y-%m-%d %H:%M" if include_time else "%Y-%m-%d")


def _is_fund_quote_type(quote_type):
    """True for Yahoo quote types that are funds (ETFs and mutual funds)."""
    return (quote_type or "").upper() in {"ETF", "MUTUALFUND"}


def _is_equity_quote_type(quote_type):
    """True for Yahoo's single-stock quote type."""
    return (quote_type or "").upper() == "EQUITY"


def _is_transient_lookup_error(error_message):
    """Heuristically decide whether an error text describes a temporary Yahoo failure.

    Matching is by substring on the upper-cased message (HTTP 401/429, "unauthorized",
    timeouts, rate limits...), so it can in principle over-match.
    """
    if not error_message:
        return False

    normalized = str(error_message).upper()
    transient_markers = (
        "401",
        "403",
        "429",
        "500",
        "502",
        "503",
        "504",
        "CONNECTION",
        "RATE LIMIT",
        "TEMPORAR",
        "TIMEOUT",
        "TIMED OUT",
        "TOO MANY REQUESTS",
        "TRY AFTER A WHILE",
        "UNAUTHORIZED",
        "SERVICE UNAVAILABLE",
    )
    return any(marker in normalized for marker in transient_markers)


def _format_lookup_error(error_message, *, context):
    """Turn a lookup error into a user-facing sentence.

    ``context`` names what was being looked up ("Automatic fund peer lookup").  A
    401/Unauthorized gets a friendlier explanation; anything else is shown as is.
    """
    normalized = str(error_message or "").strip()
    if not normalized:
        return f"{context} is unavailable right now."

    upper_message = normalized.upper()
    if "401" in upper_message or "UNAUTHORIZED" in upper_message:
        return (
            f"{context} was rejected by Yahoo Finance with a 401 Unauthorized response. "
            "Price history may still work; add manual peers or try automatic lookup again later."
        )

    return normalized


# ============================================================================
# 9. PRICE DATA  (saved snapshots and shared-cache downloads)
# ============================================================================
# Prices reach the chart through three layers, checked in this order:
#   1. the saved configuration's own "snapshot" (``data_cache``, stored with the config),
#   2. the shared SQLite ticker cache (``ticker_cache.fetch_history_with_cache``),
#   3. a yfinance download (made on behalf of layer 2 only when it is out of date).
# All frames here are daily adjusted-close prices: index = dates, columns = tickers.

def _serialize_price_frame(frame):
    """Convert a price DataFrame to a JSON-friendly dict (``None`` for an empty frame).

    ``ticker_cache.py`` has a near-identical ``_serialize_history_frame``; the two use
    the same ``{"index", "columns", "data"}`` layout.
    """
    if frame is None or frame.empty:
        return None

    serializable = frame.sort_index().copy()
    serializable.index = pd.to_datetime(serializable.index).strftime("%Y-%m-%d")
    rows = []
    for row in serializable.itertuples(index=False, name=None):
        rows.append([None if pd.isna(value) else float(value) for value in row])

    return {
        "index": serializable.index.tolist(),
        "columns": [str(column) for column in serializable.columns],
        "data": rows,
    }


def _deserialize_price_frame(payload):
    """Inverse of ``_serialize_price_frame``; returns ``None`` for missing or corrupt data."""
    if not isinstance(payload, dict):
        return None

    try:
        frame = pd.DataFrame(
            payload.get("data", []),
            index=pd.to_datetime(payload.get("index", [])),
            columns=payload.get("columns", []),
        )
    except (TypeError, ValueError):
        return None

    if frame.empty:
        return None

    return frame.apply(pd.to_numeric, errors="coerce").sort_index()


def _load_cached_prices(data_cache, expected_symbols):
    """Load prices from a saved snapshot, or ``None`` if it lacks any expected symbol."""
    if not isinstance(data_cache, dict):
        return None

    frame = _deserialize_price_frame(data_cache.get("prices"))
    if frame is None:
        return None

    expected_symbols = dedupe_tickers(expected_symbols)
    if any(symbol not in frame.columns for symbol in expected_symbols):
        return None

    return frame[expected_symbols].sort_index()


def _download_close_prices(symbols, start, end):
    """Fetch prices for each symbol through the shared ticker cache and join them.

    Symbols with no data are simply left out, so the result may have fewer columns than
    requested; an empty request window gives an empty frame.
    """
    if pd.Timestamp(start) >= pd.Timestamp(end):
        return pd.DataFrame(columns=dedupe_tickers(symbols))

    frames = []
    for symbol in dedupe_tickers(symbols):
        # The second return value (cache-hit flags) is not used by this app.
        history_frame, _info = fetch_history_with_cache(symbol, start, end)
        if history_frame is None or history_frame.empty:
            continue
        if isinstance(history_frame, pd.DataFrame):
            frame = history_frame.copy()
            frame.columns = [str(symbol).upper()]
            frames.append(frame)

    if not frames:
        return pd.DataFrame(columns=dedupe_tickers(symbols))

    combined = pd.concat(frames, axis=1, sort=False).sort_index()
    combined = combined[~combined.index.duplicated(keep="last")]
    return combined


def _combine_price_frames(frames, expected_symbols):
    """Stack row-wise slices of the same symbols (e.g. backfill + snapshot + newer dates).

    Duplicate dates keep the last frame's value; columns follow ``expected_symbols``.
    """
    valid_frames = [frame for frame in frames if frame is not None and not frame.empty]
    if not valid_frames:
        return pd.DataFrame(columns=dedupe_tickers(expected_symbols))

    combined = pd.concat(valid_frames, sort=False).sort_index()
    combined = combined[~combined.index.duplicated(keep="last")]
    ordered_columns = [symbol for symbol in dedupe_tickers(expected_symbols) if symbol in combined]
    return combined[ordered_columns]


def fetch_prices_with_cache(symbols, start, end, data_cache=None):
    """Get prices for ``symbols`` between ``start`` and ``end``, reusing a saved snapshot.

    Without a usable snapshot, everything comes from the shared ticker cache.  With one,
    the snapshot is extended only where needed: older dates are backfilled if the
    request starts before it, newer dates are appended if it ends after it.

    Returns ``(prices, info)`` where ``info`` has ``message`` (shown in the sidebar),
    ``used_saved_cache`` and ``refreshed_cache`` (the two flags are currently unused by
    the UI).
    """
    expected_symbols = dedupe_tickers(symbols)
    cached_prices = _load_cached_prices(data_cache, expected_symbols)
    request_start = pd.Timestamp(start).normalize()
    request_end = pd.Timestamp(end).normalize()
    cache_message = None
    refreshed_cache = False

    # --- No usable snapshot: use the shared cache for the whole range ------
    if cached_prices is None or cached_prices.empty:
        downloaded_prices = _download_close_prices(expected_symbols, start, end)
        if not downloaded_prices.empty:
            return downloaded_prices, {
                "message": "Loaded prices from the shared ticker cache.",
                "used_saved_cache": False,
                "refreshed_cache": True,
            }
        return pd.DataFrame(columns=expected_symbols), {
            "message": None,
            "used_saved_cache": False,
            "refreshed_cache": False,
        }

    # --- Snapshot available: fill in only the missing edges ----------------
    frames = []
    cache_start = cached_prices.index.min().normalize()
    cache_end = cached_prices.index.max().normalize()
    refreshed_parts = []

    if request_start < cache_start:
        earlier_prices = _download_close_prices(expected_symbols, request_start, cache_start)
        if not earlier_prices.empty:
            frames.append(earlier_prices)
            refreshed_parts.append("backfilled earlier history")
            refreshed_cache = True

    frames.append(cached_prices)

    if cache_end < request_end:
        later_start = cache_end + pd.Timedelta(days=1)
        later_prices = _download_close_prices(expected_symbols, later_start, end)
        if not later_prices.empty:
            frames.append(later_prices)
            refreshed_parts.append("added newer dates")
            refreshed_cache = True

    combined = _combine_price_frames(frames, expected_symbols)
    if not combined.empty:
        cache_message = "Loaded prices from the saved snapshot."
        if refreshed_parts:
            cache_message += f" Also {' and '.join(refreshed_parts)}."

    return combined, {
        "message": cache_message,
        "used_saved_cache": True,
        "refreshed_cache": refreshed_cache,
    }


def _build_price_cache_payload(symbols, prices, start, end):
    """Build the ``data_cache`` snapshot stored with a saved configuration.

    Returns ``None`` when there are no prices to store.
    """
    if prices is None or prices.empty:
        return None

    ordered_symbols = [symbol for symbol in dedupe_tickers(symbols) if symbol in prices.columns]
    if not ordered_symbols:
        return None

    cached_prices = prices[ordered_symbols].sort_index()
    return {
        "symbols": ordered_symbols,
        "requested_start": _format_timestamp(start),
        "requested_end": _format_timestamp(end),
        "data_start": _format_timestamp(cached_prices.index.min()),
        "data_end": _format_timestamp(cached_prices.index.max()),
        "rows": int(len(cached_prices.index)),
        "stored_at": _utc_now_iso(),
        "prices": _serialize_price_frame(cached_prices),
    }


def _data_cache_changed(existing_cache, new_cache):
    """True if a new snapshot differs from the stored one in symbols, row count or date span.

    Only those summary fields are compared (not the prices), so a changed historical
    price alone does not count as a change.
    """
    if not existing_cache and not new_cache:
        return False
    if not existing_cache or not new_cache:
        return True

    comparison_keys = ("symbols", "rows", "data_start", "data_end")
    return any(existing_cache.get(key) != new_cache.get(key) for key in comparison_keys)


# ============================================================================
# 10. SECURITY METADATA  (Yahoo lookup with two cache layers)
# ============================================================================
def _empty_security_metadata(ticker):
    """A blank metadata record (name defaults to the ticker) used as a starting point."""
    return {
        "ticker": ticker,
        "name": ticker,
        "quote_type": None,
        "category": None,
        "family": None,
        "sector": None,
        "industry": None,
        "exchange": None,
        "market_cap": None,
        "price": None,
        "change_percent": None,
        "currency": None,
        "error": None,
    }


def _lookup_yahoo_search_name(ticker):
    """Look up an exact ticker match through Yahoo's public search endpoint.

    This endpoint can still fail or return no match, so its result is used only as a
    secondary name source after yfinance metadata does not provide a real name.
    """
    query = urlencode({"q": ticker, "quotesCount": 10, "newsCount": 0})
    request = Request(
        f"https://query2.finance.yahoo.com/v1/finance/search?{query}",
        headers={
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/131.0.0.0 Safari/537.36"
            ),
            "Accept": "application/json",
        },
    )
    try:
        with urlopen(request, timeout=8) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        return None, f"Yahoo search HTTP {exc.code}: {exc.reason}"
    except (URLError, TimeoutError, OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return None, f"Yahoo search failed: {exc}"

    quotes = payload.get("quotes", []) if isinstance(payload, dict) else []
    for quote in quotes:
        if not isinstance(quote, dict):
            continue
        symbol = str(quote.get("symbol") or "").strip()
        if symbol.upper() != ticker.upper():
            continue
        name = _first_present(quote, ("longname", "shortname", "name"))
        if name and str(name).strip().casefold() != ticker.casefold():
            return str(name).strip(), None
    return None, None


def _has_resolved_security_name(metadata, ticker):
    name = str((metadata or {}).get("name") or "").strip()
    return bool(name and name.casefold() != str(ticker).strip().casefold())


@st.cache_data(show_spinner=False, ttl=LOOKUP_CACHE_TTL_SECONDS)
def _fetch_security_metadata_cached(ticker):
    """Look up name, type, category/family or sector/industry, exchange, size and price.

    Three layers are consulted, cheapest first:
      1. Streamlit's in-memory cache (this decorator; one hour),
      2. the shared SQLite ticker cache (24 hours, or one hour if the saved entry holds
         an error, so failed lookups are retried sooner),
      3. Yahoo Finance via ``yf.Ticker`` (``info`` first; for funds that still lack a
         category or family, ``funds_data.fund_overview`` as a fallback),
      4. Yahoo Finance's search endpoint for an exact-symbol company name.

    On a transient failure (rate limit, 401, timeout) the stale cached record is
    returned with ``error`` set when it has a valid name, or ``TransientLookupError``
    is raised when there is no valid name. Exceptions are not cached by Streamlit.
    """
    normalized_ticker = str(ticker or "").strip().upper()

    # --- Layer 2: the shared SQLite cache ----------------------------------
    cached_entry = load_ticker_cache_entry(normalized_ticker)
    cached_metadata = None
    if cached_entry and cached_entry.metadata:
        cached_metadata = _empty_security_metadata(normalized_ticker)
        cached_metadata.update(cached_entry.metadata)
        cached_metadata["ticker"] = normalized_ticker
        cached_metadata["name"] = (
            cached_metadata.get("name") or cached_entry.name or normalized_ticker
        )
        has_name = _has_resolved_security_name(cached_metadata, normalized_ticker)
        checked_at = cached_entry.metadata_last_checked_at
        if checked_at is not None:
            now_utc = pd.Timestamp.now(tz="UTC").tz_localize(None)
            age = now_utc - checked_at
            refresh_interval = (
                METADATA_ERROR_RETRY_INTERVAL
                if cached_metadata.get("error") or not has_name
                else METADATA_REFRESH_INTERVAL
            )
            if age < refresh_interval:
                if has_name:
                    return cached_metadata  # still fresh: no Yahoo call needed
                raise TransientLookupError(
                    cached_metadata.get("error") or "Company name is not resolved yet.",
                    metadata=cached_metadata,
                )

    def stale_metadata_for(error):
        """Use an old cache record only when it contains a real company name."""
        if cached_metadata and _has_resolved_security_name(cached_metadata, normalized_ticker):
            stale = cached_metadata.copy()
            stale["error"] = str(error)
            return stale
        failed = metadata.copy()
        failed["name"] = normalized_ticker
        failed["error"] = str(error)
        raise TransientLookupError(str(error), metadata=failed)

    # --- Layer 3: Yahoo Finance ---------------------------------------------
    metadata = _empty_security_metadata(normalized_ticker)
    instrument = None
    instrument_error = None
    try:
        instrument = yf.Ticker(normalized_ticker)
    except Exception as exc:
        instrument_error = str(exc)

    info = {}
    info_error = instrument_error
    if instrument is not None:
        try:
            info = instrument.info or {}
        except Exception as exc:
            info_error = str(exc)

    # Yahoo uses different key names for stocks, funds and ETFs; try each in turn.
    resolved_name = _first_present(
        info, ("longName", "shortName", "displayName", "name")
    )
    if resolved_name and str(resolved_name).strip().casefold() == normalized_ticker.casefold():
        resolved_name = None
    search_error = None
    if not resolved_name:
        resolved_name, search_error = _lookup_yahoo_search_name(normalized_ticker)
    metadata["name"] = str(resolved_name).strip() if resolved_name else normalized_ticker
    metadata["quote_type"] = (
        _first_present(info, ("quoteType", "quote_type")) or ""
    ).upper() or None
    metadata["category"] = _first_present(info, ("category", "categoryName"))
    metadata["family"] = _first_present(info, ("fundFamily", "family"))
    metadata["sector"] = _first_present(info, ("sector", "sectorDisp"))
    metadata["industry"] = _first_present(info, ("industry", "industryDisp"))
    metadata["exchange"] = _first_present(info, ("exchange", "fullExchangeName"))
    metadata["market_cap"] = _to_float(
        _first_present(info, ("marketCap", "intradayMarketCap"))
    )
    metadata["price"] = _to_float(
        _first_present(info, ("regularMarketPrice", "currentPrice", "navPrice"))
    )
    metadata["change_percent"] = _to_float(
        _first_present(
            info,
            ("regularMarketChangePercent", "regularMarketPercentChange", "ytdReturn"),
        )
    )
    metadata["currency"] = _first_present(info, ("currency", "financialCurrency"))

    if not resolved_name:
        lookup_error = search_error or info_error or (
            f"Yahoo Finance did not return a company name for {normalized_ticker}."
        )
        metadata["error"] = lookup_error
        if cached_metadata and _has_resolved_security_name(cached_metadata, normalized_ticker):
            return stale_metadata_for(lookup_error)
        if _is_transient_lookup_error(lookup_error):
            return stale_metadata_for(lookup_error)

        # Save only an unresolved marker for the short error retry interval. The cache
        # layer clears any ticker-as-name value left by an older app version.
        refresh_ticker_metadata(
            normalized_ticker,
            {"name": None, "error": lookup_error},
        )
        raise TransientLookupError(lookup_error, metadata=metadata)

    if cached_metadata:
        for key, value in cached_metadata.items():
            if key not in {"ticker", "name", "error"} and metadata.get(key) in (None, ""):
                metadata[key] = value

    if info_error:
        metadata["error"] = info_error

    # Stocks, and funds whose info already carries category and family, are done.
    if _is_equity_quote_type(metadata["quote_type"]):
        refresh_ticker_metadata(normalized_ticker, metadata)
        return metadata

    if metadata["category"] and metadata["family"]:
        refresh_ticker_metadata(normalized_ticker, metadata)
        return metadata

    # Funds missing category/family: ask the (slower) fund-overview endpoint.
    fund_overview_error = None
    try:
        if instrument is None:
            raise RuntimeError(instrument_error or "Yahoo Finance metadata is unavailable.")
        fund_overview = instrument.funds_data.fund_overview or {}
    except Exception as exc:
        fund_overview = {}
        fund_overview_error = str(exc)

    metadata["category"] = metadata["category"] or _first_present(
        fund_overview, ("categoryName", "category")
    )
    metadata["family"] = metadata["family"] or _first_present(
        fund_overview, ("family", "fundFamily")
    )

    if not metadata["category"] and not metadata["family"]:
        error_messages = [message for message in (info_error, fund_overview_error) if message]
        if error_messages:
            combined_error = " | ".join(error_messages)
            metadata["error"] = combined_error

    refresh_ticker_metadata(normalized_ticker, metadata)
    return metadata


def fetch_security_metadata(ticker):
    """Metadata for ``ticker``; a transient failure becomes a blank record with ``error`` set."""
    try:
        return _fetch_security_metadata_cached(ticker)
    except TransientLookupError as exc:
        metadata = exc.metadata or _empty_security_metadata(ticker)
        metadata["error"] = str(exc)
        return metadata


def _build_security_display_names(tickers):
    """Map each ticker to a chart label: ``"TICKER - Full Name"`` (or just the ticker)."""
    raw_names = {}
    for ticker in tickers:
        metadata = fetch_security_metadata(ticker)
        raw_names[ticker] = metadata["name"] or ticker

    display_names = {}
    for ticker, name in raw_names.items():
        if name == ticker or not name:
            display_names[ticker] = ticker
        else:
            display_names[ticker] = f"{ticker} - {name}"

    return display_names


# ============================================================================
# 11. PEER DISCOVERY
# ============================================================================
# Two kinds of peers are found through the Yahoo Finance screener:
#   * funds / ETFs: same Morningstar-style category, one fund per provider where
#     possible, with share classes of the same fund collapsed into one;
#   * stocks: same industry (falling back to sector), ranked by closeness of market
#     cap and by whether they trade on a major US exchange.
# The expensive, cacheable part (ranking up to 100/250 candidates) is separated from
# the cheap part (excluding tickers and trimming to the requested count) so that moving
# the "Target Auto Peer Count" slider never repeats the Yahoo query.

# --- 11a. Name normalisation (provider and strategy keys) -------------------
# Reference tables for the normalisers below (module-level so they are built once).

# Provider names that should be treated as the same company.
_PROVIDER_ALIASES = {
    "CAPITAL": "AMERICAN FUNDS",
    "CAPITAL GROUP": "AMERICAN FUNDS",
    "CAPITAL RESEARCH": "AMERICAN FUNDS",
    "CAPITAL RESEARCH MANAGEMENT": "AMERICAN FUNDS",
    "AMERICAN FUNDS DISTRIBUTOR": "AMERICAN FUNDS",
    "AMERICAN FUNDS INC": "AMERICAN FUNDS",
    "AMERICAN FUNDS CORPORATION": "AMERICAN FUNDS",
    "AMERICAN FUNDS COMPANY": "AMERICAN FUNDS",
    "FIDELITY INVESTMENTS": "FIDELITY",
    "FIDELITY INVESTMENT": "FIDELITY",
    "FIDELITY INC": "FIDELITY",
    "FIDELITY CORPORATION": "FIDELITY",
    "VANGUARD GROUP": "VANGUARD",
    "VANGUARD INVESTMENTS": "VANGUARD",
    "CHARLES SCHWAB CORPORATION": "SCHWAB",
    "SCHWAB INVESTMENTS": "SCHWAB",
    "T ROWE PRICE GROUP": "T ROWE PRICE",
    "T ROWE PRICE ASSOCIATES": "T ROWE PRICE",
    "BLACKROCK FUND ADVISORS": "BLACKROCK",
    "STATE STREET GLOBAL ADVISORS": "STATE STREET",
}
# Corporate-suffix words dropped from a provider name before comparing.
_PROVIDER_STOPWORDS = {
    "CO",
    "COMPANY",
    "CORP",
    "CORPORATION",
    "DISTRIBUTOR",
    "DISTRIBUTORS",
    "INC",
    "INCORPORATED",
    "LTD",
    "LLC",
    "LP",
    "LIMITED",
    "GROUP",
    "INVESTMENT",
    "INVESTMENTS",
    "ASSOCIATES",
    "ADVISORS",
    "ADVISOR",
}
# (text found in a fund name, provider it implies); the first match wins, so the more
# specific markers come first.
_KNOWN_PROVIDER_MARKERS = (
    ("STRATEGIC ADVISERS FIDELITY", "FIDELITY"),
    ("AMERICAN FUNDS", "AMERICAN FUNDS"),
    ("CAPITAL GROUP", "AMERICAN FUNDS"),
    ("T ROWE PRICE", "T ROWE PRICE"),
    ("T. ROWE PRICE", "T ROWE PRICE"),
    ("DODGE & COX", "DODGE & COX"),
    ("DIMENSIONAL", "DIMENSIONAL"),
    ("FIRST EAGLE", "FIRST EAGLE"),
    ("JPMORGAN", "JPMORGAN"),
    ("MORGAN STANLEY", "MORGAN STANLEY"),
    ("FRANKLIN", "FRANKLIN"),
    ("INVESCO", "INVESCO"),
    ("FIDELITY", "FIDELITY"),
    ("VANGUARD", "VANGUARD"),
    ("SCHWAB", "SCHWAB"),
    ("BLACKROCK", "BLACKROCK"),
    ("ISHARES", "ISHARES"),
    ("SPDR", "SPDR"),
    ("PIMCO", "PIMCO"),
    ("MFS", "MFS"),
)
# Provider / share-class words removed from a fund name by substring replacement,
# applied in order.  NOTE: no word boundaries, so "CLEAN" becomes "EAN".
_STRATEGY_REMOVALS = {
    "VANGUARD": " ",
    "FIDELITY INVESTMENTS": " ",
    "FIDELITY": " ",
    "AMERICAN FUNDS": " ",
    "CAPITAL GROUP": " ",
    "CHARLES SCHWAB": " ",
    "SCHWAB": " ",
    "BLACKROCK": " ",
    "ISHARES": " ",
    "STATE STREET": " ",
    "SPDR": " ",
    "T ROWE PRICE": " ",
    "T. ROWE PRICE": " ",
    "INDEX TRUST": " ",
    "TRUST": " ",
    "FUND": " ",
    "FD": " ",
    "ADMIRAL": " ",
    "INVESTOR": " ",
    "INSTITUTIONAL": " ",
    "INST": " ",
    "SERVICE": " ",
    "SHARES": " ",
    "CLASS": " ",
    "CL": " ",
}
# Abbreviations expanded to full words so "TOTAL STK MKT IDX" matches "TOTAL STOCK MARKET INDEX".
_STRATEGY_TOKEN_EXPANSIONS = {
    "IDX": ["INDEX"],
    "MKT": ["MARKET"],
    "STK": ["STOCK"],
    "TTL": ["TOTAL"],
    "TTLSTK": ["TOTAL", "STOCK"],
    "TTLSTOCK": ["TOTAL", "STOCK"],
    "TOT": ["TOTAL"],
    "INVMT": ["INVESTMENT"],
    "AMER": ["AMERICA"],
    "CO": ["COMPANY"],
}
# Share-class suffixes ignored when comparing funds (the same fund in other classes).
_SHARE_CLASS_TOKENS = {
    "A",
    "B",
    "C",
    "ADM",
    "ADV",
    "ADVISOR",
    "F1",
    "F2",
    "F3",
    "I",
    "IN",
    "INST",
    "INSTL",
    "INSTITUTIONAL",
    "INV",
    "INVEST",
    "INVESTOR",
    "K",
    "L",
    "PL",
    "PLS",
    "PLUS",
    "R",
    "R2",
    "R3",
    "R4",
    "R5",
    "R6",
    "SEL",
    "SELECT",
    "Y",
    "Z",
    "529",
    "529A",
    "529B",
    "529C",
    "529D",
    "529E",
    "529F",
}

def _normalize_provider_name(value):
    """Canonical, upper-case provider name ("Capital Group" -> "AMERICAN FUNDS").

    Punctuation is removed, corporate suffixes (INC, LLC, GROUP...) dropped, and known
    aliases collapsed.  Returns ``None`` for empty input.
    """
    if not value:
        return None
    normalized = str(value).upper()
    for separator in ("&", "/", ",", ".", "-", "(", ")"):
        normalized = normalized.replace(separator, " ")
    normalized = re.sub(r"[^A-Z0-9]+", " ", normalized)
    normalized = " ".join(normalized.split())

    if normalized in _PROVIDER_ALIASES:
        return _PROVIDER_ALIASES[normalized]

    tokens = []
    for token in normalized.split():
        if token in _PROVIDER_STOPWORDS:
            continue
        tokens.append(token)
    canonical = " ".join(tokens) if tokens else None
    if canonical in _PROVIDER_ALIASES:
        return _PROVIDER_ALIASES[canonical]
    return canonical


def _infer_provider_from_fund_name(name):
    """Guess the provider from a fund's name when Yahoo gives no fund family (else None)."""
    normalized_name = _normalize_provider_name(name)
    if not normalized_name:
        return None

    for marker, provider in _KNOWN_PROVIDER_MARKERS:
        if marker in normalized_name:
            return provider

    return None


def _normalize_strategy_tokens(tokens):
    """Drop two-token share-class codes ("F 1", "R 6", "529 A") from a token list."""
    normalized_tokens = []
    index = 0
    while index < len(tokens):
        token = tokens[index]
        next_token = tokens[index + 1] if index + 1 < len(tokens) else None

        if token in {"F", "R"} and next_token in {"1", "2", "3", "4", "5", "6"}:
            index += 2
            continue
        if token == "529" and next_token in {"A", "B", "C", "D", "E", "F"}:
            index += 2
            continue

        normalized_tokens.append(token)
        index += 1

    return normalized_tokens


def _normalize_strategy_name(value):
    """Reduce a fund name to a "strategy key" that is identical across share classes.

    "Vanguard Total Stk Mkt Idx Instl" and "... Idx Invest" both become
    ``"TOTAL STOCK MARKET INDEX"``, so only one of them is offered as a peer.
    Steps: remove provider and class words, tokenise, drop share-class tokens, expand
    abbreviations, and collapse a leading "S&P 500" to "500".
    """
    if not value:
        return None
    normalized = str(value).upper()
    for old_value, new_value in _STRATEGY_REMOVALS.items():
        normalized = normalized.replace(old_value, new_value)
    normalized = re.sub(r"[^A-Z0-9]+", " ", normalized)

    tokens = _normalize_strategy_tokens(normalized.split())
    normalized_tokens = []
    for token in tokens:
        if token in _SHARE_CLASS_TOKENS:
            continue
        normalized_tokens.extend(_STRATEGY_TOKEN_EXPANSIONS.get(token, [token]))

    if normalized_tokens[:3] == ["S", "P", "500"]:
        normalized_tokens = normalized_tokens[2:]

    return " ".join(normalized_tokens)


# --- 11b. Fund peer selection ----------------------------------------------
def _append_ranked_peers(
    selected_peers,
    candidates,
    selected_tickers,
    used_providers,
    used_strategies,
    used_provider_assets,
    peer_limit,
    *,
    allow_used_provider,
    allow_source_provider,
    allow_used_strategy,
    source_provider,
):
    """One selection pass: walk ranked candidates and append those that pass the filters.

    The collections ``selected_peers``, ``selected_tickers``, ``used_providers``,
    ``used_strategies`` and ``used_provider_assets`` are updated IN PLACE so that
    successive passes (with looser filters) build on each other.

    A candidate is skipped when it is already selected, or when:
      * its provider was already used           (unless ``allow_used_provider``),
      * its provider is the source fund's own    (unless ``allow_source_provider``),
      * its (provider, strategy) pair was used   (unless ``allow_used_strategy``),
      * its (provider, total assets) pair was used: identical assets from the same
        provider means it is just another share class of a fund already chosen.

    Returns the number of peers added in this pass.
    """
    added_count = 0
    for candidate in candidates:
        if len(selected_peers) >= peer_limit:
            break
        if candidate["Ticker"] in selected_tickers:
            continue

        provider = candidate["Provider"]
        strategy_key = candidate["StrategyKey"]
        provider_strategy_signature = (
            provider,
            strategy_key,
        ) if strategy_key else None
        provider_asset_signature = (
            provider,
            candidate["Assets"],
        ) if provider != "UNKNOWN" and candidate["Assets"] is not None else None

        if not allow_used_provider and provider != "UNKNOWN" and provider in used_providers:
            continue
        if not allow_source_provider and source_provider and provider == source_provider:
            continue
        if not allow_used_strategy and provider_strategy_signature and provider_strategy_signature in used_strategies:
            continue
        if provider_asset_signature and provider_asset_signature in used_provider_assets:
            continue

        selected_peers.append(candidate)
        selected_tickers.add(candidate["Ticker"])
        if provider != "UNKNOWN":
            used_providers.add(provider)
        if provider_strategy_signature is not None:
            used_strategies.add(provider_strategy_signature)
        if provider_asset_signature is not None:
            used_provider_assets.add(provider_asset_signature)
        added_count += 1

    return added_count

# --- 11c. Yahoo screener queries -------------------------------------------
def _make_screen_query(query_class, category, exchange):
    """Build a fund screener query: category equals X, and optionally exchange equals Y."""
    clauses = [query_class("eq", ["categoryname", category])]
    if exchange:
        clauses.append(query_class("eq", ["exchange", exchange]))
    if len(clauses) == 1:
        return clauses[0]
    return query_class("and", clauses)


def _screen_fund_peers(query_class, category, exchange, request_size):
    """Run the fund screener, largest funds first.

    Tries category + exchange first and, if that errors, category alone.  A transient
    error is raised as ``TransientLookupError``; any other error from the last attempt
    is re-raised.
    """
    query_attempts = [_make_screen_query(query_class, category, exchange)]
    if exchange:
        query_attempts.append(_make_screen_query(query_class, category, None))

    last_error = None
    for query in query_attempts:
        try:
            return yf.screen(
                query,
                size=request_size,
                sortField="fundnetassets",
                sortAsc=False,
            )
        except Exception as exc:
            last_error = exc
            if _is_transient_lookup_error(exc):
                raise TransientLookupError(str(exc)) from exc

    if last_error is not None:
        raise last_error
    return {}


def _screen_equity_peers(sector, industry, request_size):
    """Run the stock screener by industry, falling back to sector if that fails.

    Returns ``(response, field_used, value_used)``; ``field_used`` is "industry" or
    "sector" so the caller can tell the user when the fallback happened.
    """
    query_attempts = []
    if industry:
        query_attempts.append(("industry", industry))
    if sector:
        query_attempts.append(("sector", sector))

    last_error = None
    for peer_field, peer_value in query_attempts:
        try:
            response = yf.screen(
                yf.EquityQuery("eq", [peer_field, peer_value]),
                size=request_size,
                sortField="ticker",
                sortAsc=True,
            )
            return response, peer_field, peer_value
        except Exception as exc:
            last_error = exc
            if _is_transient_lookup_error(exc):
                raise TransientLookupError(str(exc)) from exc

    if last_error is not None:
        raise last_error
    return {}, None, None


# --- 11d. Fund peers ---------------------------------------------------------
@st.cache_data(show_spinner=False, ttl=LOOKUP_CACHE_TTL_SECONDS)
def _discover_peer_funds_cached(
    ticker, category, quote_type, exchange, source_family, source_name, peer_limit
):
    """Screen for same-category funds and rank them (cached for an hour).

    Returns ``(peers, error_message, selection_note)``; ``peers`` is a ranked list of
    dicts (Ticker, Name, Category, Family, Provider, Assets, StrategyKey,
    SameFamilyAsSource) with at most ``peer_limit`` entries.

    Ranking: funds from other providers first, then by total assets, largest first
    (funds with unknown assets last), then ticker.  Selection then runs in three passes,
    each looser than the last (see ``_append_ranked_peers``):
      1. at most one fund per provider, excluding the source fund's provider;
      2. further funds from providers already used (source provider still excluded);
      3. the source fund's own provider too.
    Funds that repeat a strategy or share class already picked are never added.
    """
    if not category:
        return [], "No category was found for the selected peer source fund.", None

    # Pick the screener query class that matches the source (ETF vs mutual fund).
    query_class = None
    normalized_quote_type = (quote_type or "").upper()
    if normalized_quote_type and normalized_quote_type not in {"ETF", "MUTUALFUND"}:
        return [], "Peer screening currently supports mutual funds and ETFs.", None
    if normalized_quote_type == "ETF" and hasattr(yf, "ETFQuery"):
        query_class = yf.ETFQuery
    elif hasattr(yf, "FundQuery"):
        query_class = yf.FundQuery

    if query_class is None or not hasattr(yf, "screen"):
        return [], "This yfinance version does not expose fund screening.", None

    request_size = FUND_PEER_CANDIDATE_COUNT
    try:
        response = _screen_fund_peers(query_class, category, exchange, request_size)
    except Exception as exc:
        if _is_transient_lookup_error(exc):
            raise TransientLookupError(str(exc)) from exc
        return [], _format_lookup_error(exc, context="Automatic fund peer lookup"), None

    # --- Turn the raw screener quotes into candidate records ---------------
    quotes = response.get("quotes", []) if isinstance(response, dict) else []
    candidates = []
    for quote in quotes:
        symbol = (quote.get("symbol") or quote.get("ticker") or "").upper()
        if not symbol or symbol == ticker.upper():
            continue  # skip blanks and the source fund itself

        family = (
            quote.get("fundFamily")
            or quote.get("family")
            or quote.get("issuerName")
            or ""
        )
        display_name = (
            quote.get("longName")
            or quote.get("shortName")
            or quote.get("displayName")
            or symbol
        )
        quote_category = _first_present(quote, ("categoryName", "category")) or category
        inferred_provider = _infer_provider_from_fund_name(display_name)

        provider = _normalize_provider_name(family) or inferred_provider
        assets = _to_float(
            _first_present(
                quote,
                (
                    "fundNetAssets",
                    "fundnetassets",
                    "totalAssets",
                    "netAssets",
                    "aum",
                ),
            )
        )
        candidates.append(
            {
                "Ticker": symbol,
                "Name": display_name,
                "Category": quote_category or category,
                "Family": family or provider or "",
                "Provider": provider or "UNKNOWN",
                "Assets": assets,
                "StrategyKey": _normalize_strategy_name(display_name),
                "SameFamilyAsSource": (
                    provider is not None
                    and provider == _normalize_provider_name(source_family)
                ),
            }
        )

    # Other providers first, then largest assets first, unknown assets last.
    candidates.sort(
        key=lambda peer: (
            peer["SameFamilyAsSource"],
            -(peer["Assets"] if peer["Assets"] is not None else -1),
            peer["Ticker"],
        )
    )

    # --- Select peers in three progressively looser passes -----------------
    peers = []
    selection_note = None
    used_providers = set()
    source_strategy_key = _normalize_strategy_name(source_name or ticker)
    source_provider = _normalize_provider_name(source_family)
    # Seed with the source fund so its own share classes are never suggested.
    used_strategies = (
        {(source_provider or "UNKNOWN", source_strategy_key)}
        if source_strategy_key
        else set()
    )
    selected_tickers = set()
    used_provider_assets = set()

    phase_counts = []
    phase_counts.append(  # pass 1: one fund per provider, never the source's provider
        _append_ranked_peers(
            peers,
            candidates,
            selected_tickers,
            used_providers,
            used_strategies,
            used_provider_assets,
            peer_limit,
            allow_used_provider=False,
            allow_source_provider=False,
            allow_used_strategy=False,
            source_provider=source_provider,
        )
    )
    phase_counts.append(  # pass 2: allow repeat providers
        _append_ranked_peers(
            peers,
            candidates,
            selected_tickers,
            used_providers,
            used_strategies,
            used_provider_assets,
            peer_limit,
            allow_used_provider=True,
            allow_source_provider=False,
            allow_used_strategy=False,
            source_provider=source_provider,
        )
    )
    phase_counts.append(  # pass 3: allow the source's own provider
        _append_ranked_peers(
            peers,
            candidates,
            selected_tickers,
            used_providers,
            used_strategies,
            used_provider_assets,
            peer_limit,
            allow_used_provider=True,
            allow_source_provider=True,
            allow_used_strategy=False,
            source_provider=source_provider,
        )
    )
    if len(peers) < peer_limit:
        selection_note = (
            f"Only {len(peers)} eligible peers were available after removing duplicate strategies and share classes."
        )
    elif phase_counts[1] > 0 or phase_counts[2] > 0:
        selection_note = (
            "Provider diversity was relaxed to fill the requested peer count."
        )

    return peers, None, selection_note


def discover_peer_funds(
    ticker,
    category,
    quote_type,
    exchange,
    source_family,
    source_name,
    peer_limit,
    excluded_tickers=(),
):
    """Peers for a fund/ETF: the cached ranked list minus exclusions, trimmed to ``peer_limit``.

    ``excluded_tickers`` (the user's manual peers) and the source itself are removed.
    Returns ``(peers, error_message, note)``.

    NOTE: the note computed inside the cached ranking is replaced here, so messages such
    as "Provider diversity was relaxed..." are never displayed.
    """
    try:
        ranked_peers, error, note = _discover_peer_funds_cached(
            ticker,
            category,
            quote_type,
            exchange,
            source_family,
            source_name,
            FUND_PEER_CANDIDATE_COUNT,
        )
        if error:
            return [], error, note
        excluded = {str(value).strip().upper() for value in excluded_tickers}
        excluded.add(str(ticker or "").strip().upper())
        eligible_peers = [
            peer for peer in ranked_peers if peer["Ticker"].upper() not in excluded
        ]
        selected_peers = eligible_peers[: max(0, int(peer_limit))]
        if len(selected_peers) < peer_limit:
            note = (
                f"Only {len(selected_peers)} eligible peers were available for the selected criteria."
            )
        else:
            note = None
        return selected_peers, None, note
    except TransientLookupError as exc:
        return [], _format_lookup_error(exc, context="Automatic fund peer lookup"), None


# --- 11e. Stock peers --------------------------------------------------------
def _coerce_equity_market_cap(quote):
    """Market cap from a screener quote, trying the several field names Yahoo uses."""
    return _to_float(
        _first_present(
            quote,
            (
                "marketCap",
                "intradaymarketcap",
                "intradayMarketCap",
                "lastclosemarketcap.lasttwelvemonths",
            ),
        )
    )


def _score_equity_peer(candidate, source_market_cap):
    """Sort key for a stock peer candidate; LOWER is better.

    Returns ``(exchange_band, size_band, size_gap, ticker)``:
      * exchange_band: 0 for a primary exchange, else 1;
      * size_band: 0 if the candidate's market cap is 0.5x-8x the source's, 1 if
        0.25x-15x, otherwise 2;
      * size_gap: absolute log of the market-cap ratio (closer = smaller).
    A missing or invalid market cap yields ``(1, 1, 999.0, ticker)``, which keeps the
    candidate eligible only in the later, looser selection passes.
    """
    market_cap = candidate["MarketCap"]
    if market_cap is None or source_market_cap is None:
        return (1, 1, 999.0, candidate["Ticker"])

    market_cap = float(market_cap)
    source_market_cap = float(source_market_cap)
    if (
        not math.isfinite(market_cap)
        or not math.isfinite(source_market_cap)
        or market_cap <= 0
        or source_market_cap <= 0
    ):
        return (1, 1, 999.0, candidate["Ticker"])

    size_ratio = market_cap / source_market_cap
    if size_ratio <= 0 or not math.isfinite(size_ratio):
        return (1, 1, 999.0, candidate["Ticker"])

    size_gap = abs(math.log(size_ratio))
    if 0.5 <= size_ratio <= 8:
        size_band = 0
    elif 0.25 <= size_ratio <= 15:
        size_band = 1
    else:
        size_band = 2

    exchange_band = 0 if candidate["PrimaryExchange"] else 1
    return (exchange_band, size_band, size_gap, candidate["Ticker"])


@st.cache_data(show_spinner=False, ttl=LOOKUP_CACHE_TTL_SECONDS)
def _discover_peer_stocks_cached(
    ticker, sector, industry, exchange, source_market_cap, peer_limit
):
    """Screen for same-industry stocks and rank them by similarity (cached for an hour).

    Returns ``(peers, error_message, selection_note)``.  Candidates are sorted with
    ``_score_equity_peer`` and then chosen in five passes that relax the requirements
    step by step: primary exchange with a similar size, primary exchange with a roughly
    similar size, primary exchange at any size, any exchange with a roughly similar
    size, and finally anything.
    """
    if not industry and not sector:
        return [], "No industry or sector was found for the selected stock.", None

    if not hasattr(yf, "EquityQuery") or not hasattr(yf, "screen"):
        return [], "This yfinance version does not expose stock screening.", None

    request_size = min(max(peer_limit * 25, 60), 250)
    try:
        response, peer_field, peer_value = _screen_equity_peers(
            sector, industry, request_size
        )
    except Exception as exc:
        if _is_transient_lookup_error(exc):
            raise TransientLookupError(str(exc)) from exc
        return [], _format_lookup_error(exc, context="Automatic stock peer lookup"), None

    # --- Turn the raw screener quotes into candidate records ---------------
    quotes = response.get("quotes", []) if isinstance(response, dict) else []
    candidates = []
    seen_symbols = {ticker.upper()}  # never suggest the source itself
    for quote in quotes:
        symbol = (quote.get("symbol") or quote.get("ticker") or "").upper()
        if not symbol or symbol in seen_symbols:
            continue
        seen_symbols.add(symbol)

        quote_exchange = (quote.get("exchange") or "").upper()
        market_cap = _coerce_equity_market_cap(quote)
        price = _to_float(
            _first_present(quote, ("regularMarketPrice", "intradayprice", "currentPrice"))
        )
        change_percent = _to_float(
            _first_present(quote, ("regularMarketChangePercent", "percentchange"))
        )
        display_name = (
            quote.get("longName")
            or quote.get("shortName")
            or quote.get("displayName")
            or symbol
        )
        candidates.append(
            {
                "Ticker": symbol,
                "Name": display_name,
                "Industry": quote.get("industry") or industry or "N/A",
                "Sector": quote.get("sector") or sector or "N/A",
                "Exchange": quote_exchange or exchange or "N/A",
                "MarketCap": market_cap,
                "Price": price,
                "ChangePercent": change_percent,
                "Currency": quote.get("currency") or "USD",
                "PrimaryExchange": (
                    quote_exchange in MAJOR_US_EQUITY_EXCHANGES
                    or quote_exchange == (exchange or "").upper()
                ),
            }
        )

    candidates.sort(key=lambda candidate: _score_equity_peer(candidate, source_market_cap))

    # --- Select peers in five progressively looser passes ------------------
    selected_peers = []
    selection_note = None
    phase_counts = []

    def add_phase(*, require_primary_exchange, max_size_band):
        """Append not-yet-chosen candidates meeting this pass's limits; return how many."""
        added = 0
        for candidate in candidates:
            if len(selected_peers) >= peer_limit:
                break
            if candidate in selected_peers:
                continue

            exchange_band, size_band, _, _ = _score_equity_peer(
                candidate, source_market_cap
            )
            if require_primary_exchange and exchange_band != 0:
                continue
            if max_size_band is not None and size_band > max_size_band:
                continue

            selected_peers.append(candidate)
            added += 1
        return added

    phase_counts.append(add_phase(require_primary_exchange=True, max_size_band=0))
    phase_counts.append(add_phase(require_primary_exchange=True, max_size_band=1))
    phase_counts.append(add_phase(require_primary_exchange=True, max_size_band=None))
    phase_counts.append(add_phase(require_primary_exchange=False, max_size_band=1))
    phase_counts.append(add_phase(require_primary_exchange=False, max_size_band=None))

    if industry and peer_field == "sector":
        selection_note = (
            "Industry screening was unavailable, so sector screening was used instead."
        )
    elif len(selected_peers) < peer_limit:
        selection_note = (
            f"Only {len(selected_peers)} related stocks were available for the selected screening criteria."
        )
    elif phase_counts[2] > 0 or phase_counts[3] > 0 or phase_counts[4] > 0:
        selection_note = (
            "Exchange and market-cap matching were relaxed to fill the requested peer count."
        )

    return selected_peers, None, selection_note


def discover_peer_stocks(
    ticker,
    sector,
    industry,
    exchange,
    source_market_cap,
    peer_limit,
    excluded_tickers=(),
):
    """Peers for a stock: cached ranked list minus exclusions, trimmed to ``peer_limit``.

    Always asks the cached ranking for ``STOCK_PEER_CANDIDATE_COUNT`` candidates so the
    cache entry is shared by every peer count.  The "industry unavailable, sector used"
    note is kept; other notes are recomputed here.  Returns ``(peers, error, note)``.
    """
    try:
        ranked_peers, error, note = _discover_peer_stocks_cached(
            ticker,
            sector,
            industry,
            exchange,
            source_market_cap,
            STOCK_PEER_CANDIDATE_COUNT,
        )
        if error:
            return [], error, note
        excluded = {str(value).strip().upper() for value in excluded_tickers}
        excluded.add(str(ticker or "").strip().upper())
        eligible_peers = [
            peer for peer in ranked_peers if peer["Ticker"].upper() not in excluded
        ]
        selected_peers = eligible_peers[: max(0, int(peer_limit))]
        if len(selected_peers) < peer_limit:
            note = (
                f"Only {len(selected_peers)} related stocks were available for the selected criteria."
            )
        elif note and "Industry screening was unavailable" in note:
            pass  # keep the sector-fallback note
        else:
            note = None
        return selected_peers, None, note
    except TransientLookupError as exc:
        return [], _format_lookup_error(exc, context="Automatic stock peer lookup"), None


# --- 11f. Peer tables (what the "Peers" section displays) -----------------
def build_peer_table(manual_peers, auto_peers, peer_source, peer_source_metadata):
    """Peer table in the stock layout for stocks, the fund layout otherwise."""
    if _is_equity_quote_type((peer_source_metadata or {}).get("quote_type")):
        return build_stock_peer_table(manual_peers, auto_peers, peer_source)
    return build_fund_peer_table(manual_peers, auto_peers, peer_source)


def build_fund_peer_table(manual_peers, auto_peers, peer_source):
    """Fund peer table: manual peers first (looked up individually), then discovered ones.

    Discovered peers that duplicate the source or a manual peer are omitted.  Manual
    peers show "N/A" for AUM because that is only available from the screener.
    """
    rows = []
    for ticker in manual_peers:
        metadata = fetch_security_metadata(ticker)
        rows.append(
            {
                "Ticker": ticker,
                "Name": metadata["name"],
                "Category": metadata["category"] or "N/A",
                "Provider": metadata["family"] or "N/A",
                "AUM": "N/A",
            }
        )

    seen = {peer_source, *manual_peers}
    for peer in auto_peers:
        ticker = peer["Ticker"]
        if ticker in seen:
            continue
        seen.add(ticker)
        rows.append(
            {
                "Ticker": ticker,
                "Name": peer["Name"],
                "Category": peer["Category"] or "N/A",
                "Provider": peer["Family"] or "N/A",
                "AUM": _format_assets(peer["Assets"]),
            }
        )

    return pd.DataFrame(rows)


def build_stock_peer_table(manual_peers, auto_peers, peer_source):
    """Stock peer table (industry, sector, price, daily change, market cap); same rules as the fund table."""
    rows = []
    for ticker in manual_peers:
        metadata = fetch_security_metadata(ticker)
        rows.append(
            {
                "Ticker": ticker,
                "Name": metadata["name"],
                "Industry": metadata["industry"] or "N/A",
                "Sector": metadata["sector"] or "N/A",
                "Last Price": _format_price(metadata["price"], metadata["currency"]),
                "Daily Change": _format_percent(metadata["change_percent"]),
                "Market Cap": _format_assets(metadata["market_cap"]),
            }
        )

    seen = {peer_source, *manual_peers}
    for peer in auto_peers:
        ticker = peer["Ticker"]
        if ticker in seen:
            continue
        seen.add(ticker)
        rows.append(
            {
                "Ticker": ticker,
                "Name": peer["Name"],
                "Industry": peer["Industry"] or "N/A",
                "Sector": peer["Sector"] or "N/A",
                "Last Price": _format_price(peer["Price"], peer["Currency"]),
                "Daily Change": _format_percent(peer["ChangePercent"]),
                "Market Cap": _format_assets(peer["MarketCap"]),
            }
        )

    return pd.DataFrame(rows)


# ============================================================================
# 12. CHARTS AND RISK METRICS
# ============================================================================
def annualized_sharpe_ratio(returns, annual_risk_free_rate):
    """Annualised Sharpe ratio of a series of DAILY returns.

    ``mean(daily return - daily risk-free rate) / std(daily return) * sqrt(252)``,
    where the daily risk-free rate is the annual rate divided by 252.  Returns ``None``
    when it is undefined (zero or missing standard deviation).
    """
    std_dev = returns.std()
    if pd.isna(std_dev) or std_dev == 0:
        return None

    daily_risk_free_rate = annual_risk_free_rate / TRADING_DAYS_PER_YEAR
    excess_returns = returns - daily_risk_free_rate
    sharpe_ratio = excess_returns.mean() / std_dev * (TRADING_DAYS_PER_YEAR ** 0.5)
    return sharpe_ratio if pd.notna(sharpe_ratio) else None


def _normalize_prices(prices):
    """Rebase every column to 100 at its first available price.

    Gaps are forward- then back-filled only to find the starting row, so a security
    that begins trading later still starts at 100 on its own first price.
    """
    return prices.div(prices.ffill().bfill().iloc[0]).mul(100)


def _build_performance_figure(
    prices,
    prices_norm,
    comparison_tickers,
    market,
    selected_period,
    show_beta,
    show_sharpe,
    risk_free_rate,
    display_names,
):
    """Draw the main chart and return the matplotlib figure.

    Left axis: each security's normalised price (start = 100), with a legend.
    Right axis (only when beta and/or Sharpe is enabled): 30-day rolling beta
    (dotted) and rolling Sharpe ratio (dash-dot) per security, in the same colour as
    that security's price line and without legend entries.
    """
    fig, ax = plt.subplots(figsize=(12, 6))

    # Price lines.  Remember each line's colour so the risk overlays can match it.
    ticker_colors = {}
    for ticker in comparison_tickers:
        series = prices_norm[ticker].dropna()
        if not series.empty:
            price_line = ax.plot(
                series.index,
                series,
                label=display_names.get(ticker, ticker),
                linewidth=2,
            )[0]
            ticker_colors[ticker] = price_line.get_color()

    ax.set_title(f"Stock Performance - {selected_period}", fontsize=14, fontweight="bold")
    ax.set_ylabel("Index (Start = 100)", fontsize=12)
    ax.set_xlabel("Date", fontsize=12)
    ax.grid(True, alpha=0.2)

    # NOTE: an empty "Baseline Index" is not in ``prices`` and raises KeyError here.
    market_prices = prices[market]
    market_returns = market_prices.pct_change()

    # Optional rolling risk overlays on a secondary y-axis.
    if show_beta or show_sharpe:
        ax2 = ax.twinx()

        for ticker in comparison_tickers:
            stock_returns = prices[ticker].pct_change()

            if show_beta:
                # beta = Cov(stock, market) / Var(market) over a rolling window
                beta_series = (
                    stock_returns.rolling(window=ROLLING_WINDOW).cov(market_returns)
                    / market_returns.rolling(window=ROLLING_WINDOW).var()
                )
                ax2.plot(
                    beta_series.index,
                    beta_series,
                    label="_nolegend_",
                    linestyle="dotted",
                    alpha=0.7,
                    color=ticker_colors.get(ticker),
                )

            if show_sharpe:
                # Only full windows are scored (a shorter window returns None -> NaN).
                rolling_sharpe = stock_returns.rolling(window=ROLLING_WINDOW).apply(
                    lambda values: annualized_sharpe_ratio(
                        pd.Series(values), risk_free_rate
                    )
                    if len(values) == ROLLING_WINDOW
                    else None,
                    raw=False,
                )
                ax2.plot(
                    rolling_sharpe.index,
                    rolling_sharpe,
                    label="_nolegend_",
                    linestyle="dashdot",
                    alpha=0.8,
                    color=ticker_colors.get(ticker),
                )

        ax2.set_ylabel("Rolling Risk Metrics (30-day)", fontsize=12)

    # Legend only for the price lines (the overlays are labelled "_nolegend_").
    primary_lines, primary_labels = ax.get_legend_handles_labels()
    ax.legend(primary_lines, primary_labels, loc="upper left")

    plt.tight_layout()
    return fig


def _build_risk_metrics_table(
    prices, comparison_tickers, market, risk_free_rate, display_names
):
    """Whole-period risk table versus the baseline index.

    For each security: beta (covariance with the baseline / baseline variance), the
    standard deviation of its daily returns, and the annualised Sharpe ratio, all on
    the dates both series share.  With fewer than two shared return dates every metric
    is "N/A".  A baseline with zero variance gives beta 0.
    """
    market_prices = prices[market]
    market_returns = market_prices.pct_change().dropna()
    metrics_data = []
    for ticker in comparison_tickers:
        stock_returns = prices[ticker].pct_change().dropna()
        common_index = stock_returns.index.intersection(market_returns.index)
        if len(common_index) > 1:
            aligned_returns = stock_returns.loc[common_index]
            aligned_market_returns = market_returns.loc[common_index]
            cov = aligned_returns.cov(aligned_market_returns)
            var = aligned_market_returns.var()
            beta = cov / var if var != 0 else 0
            std_dev = aligned_returns.std()
            sharpe_ratio = annualized_sharpe_ratio(aligned_returns, risk_free_rate)
            metrics_data.append(
                {
                    "Ticker": ticker,
                    "Name": display_names.get(ticker, ticker),
                    "Beta": round(beta, 2),
                    "Std Dev of Returns": round(std_dev, 4),
                    "Sharpe Ratio": (
                        round(sharpe_ratio, 2) if sharpe_ratio is not None else "N/A"
                    ),
                }
            )
        else:
            metrics_data.append(
                {
                    "Ticker": ticker,
                    "Name": display_names.get(ticker, ticker),
                    "Beta": "N/A",
                    "Std Dev of Returns": "N/A",
                    "Sharpe Ratio": "N/A",
                }
            )
    return pd.DataFrame(metrics_data)


# ============================================================================
# 13. STREAMLIT UI BUILDING BLOCKS
# ============================================================================
# Each function below draws one region of the page.  Widgets keep their values in
# ``st.session_state`` under the keys listed here (settings widgets use the keys of
# ``DEFAULT_STATE`` plus ``risk_free_rate_pct``):
#
#   logged_in_user, login_username, login_password, login_feedback   sign-in box
#   loaded_store_identity       "<user or guest>:<configuration>" last copied to widgets
#   active_config_name          saved configuration, system-defaults marker, or None
#   saved_config_selector       selectbox of saved configurations and system defaults
#   config_name_input           "Name for saving" text box
#   pending_configuration       {"name", "state"} to apply on the next rerun
#   config_feedback             one-shot message shown after a save/load rerun
#   database_admin_*            admin panel unlock state, feedback and form fields
#
# Several handlers end in ``st.rerun()``.  Streamlit implements that by raising a
# control-flow exception, so code after it in the same function never runs.

# --- 13a. Sign-in box ---------------------------------------------------------
def _init_login_session_state():
    """Make sure the sign-in session keys exist before their widgets are drawn."""
    for key, default in (
        ("logged_in_user", None),
        ("login_feedback", None),
        ("login_username", ""),
        ("login_password", ""),
    ):
        if key not in st.session_state:
            st.session_state[key] = default


def _set_login_feedback(level, message):
    """Queue a message (``level`` is a Streamlit method name) for the sign-in box."""
    st.session_state["login_feedback"] = {"level": level, "message": message}


def _render_sign_in_panel():
    """Sidebar "User sign-in" box.

    Signed out: username/password fields with Sign In and Register buttons.
    Signed in: who you are, Sign Out, and Delete Account (which deletes immediately,
    without a confirmation step).
    """
    with st.sidebar.expander("User sign-in", expanded=True):
        if st.session_state["logged_in_user"]:
            st.success(f"Signed in as {st.session_state['logged_in_user']}")
            if st.button("Sign Out", key="sign_out"):
                st.session_state["logged_in_user"] = None
                _set_login_feedback("info", "Signed out successfully.")
                st.rerun()
            if st.button("Delete Account", key="delete_account"):
                if _delete_user(st.session_state["logged_in_user"]):
                    st.session_state["logged_in_user"] = None
                    _set_login_feedback("info", "Account deleted successfully.")
                    st.rerun()
                else:
                    _set_login_feedback("error", "Could not delete the account.")
        else:
            st.text_input("Username", key="login_username")
            st.text_input("Password", type="password", key="login_password")
            auth_col1, auth_col2 = st.columns(2)
            with auth_col1:
                if st.button("Sign In", key="sign_in"):
                    user = _authenticate_user(
                        st.session_state["login_username"],
                        st.session_state["login_password"],
                    )
                    if user:
                        st.session_state["logged_in_user"] = user.username
                        _set_login_feedback("success", f"Signed in as {user.username}.")
                        st.rerun()
                    else:
                        _set_login_feedback("error", "Invalid username or password.")
            with auth_col2:
                if st.button("Register", key="register"):
                    user = _create_user(
                        st.session_state["login_username"],
                        st.session_state["login_password"],
                    )
                    if user:
                        st.session_state["logged_in_user"] = user.username
                        _set_login_feedback(
                            "success",
                            f"Account created and signed in as {user.username}.",
                        )
                        st.rerun()
                    else:
                        _set_login_feedback(
                            "warning",
                            "Choose a unique username and a non-empty password.",
                        )

        # Show the most recent sign-in message (set above, possibly on a prior rerun).
        if st.session_state["login_feedback"]:
            getattr(
                st,
                st.session_state["login_feedback"].get("level", "info"),
            )(st.session_state["login_feedback"]["message"])


# --- 13b. Database administration panel -----------------------------------------
def _set_admin_feedback(level, message):
    """Queue a message (``level`` is a Streamlit method name) for the admin panel."""
    st.session_state["database_admin_feedback"] = {"level": level, "message": message}


def _render_database_admin_panel():
    """Sidebar "Database administration" panel.

    Shows a password form first and, once unlocked, the user table and the add / reset /
    drop / copy tools. The unlock state is kept in the session as a SHA-256 of the
    configured password, so changing the password locks everyone out again.
    """
    configured_password = _database_admin_password()
    configured_hash = (
        hashlib.sha256(configured_password.encode("utf-8")).hexdigest()
        if configured_password
        else None
    )
    with st.sidebar.expander("Database administration", expanded=False):
        authenticated_hash = st.session_state.get("database_admin_auth_hash")
        if not authenticated_hash or not hmac.compare_digest(
            authenticated_hash, configured_hash
        ):
            _render_admin_unlock_form(configured_password, configured_hash)
            return

        st.caption(f"User database: {DB_FILE}")
        if st.button("Lock database tools", key="database_admin_sign_out"):
            st.session_state.pop("database_admin_auth_hash", None)
            st.rerun()

        _render_admin_feedback()

        users = list(User.select().order_by(User.username))
        user_names = [user.username for user in users]
        guest_configurations = _guest_configurations_for_admin()
        _render_admin_users_table(users, guest_configurations)
        _render_admin_add_user_form()

        # The remaining tools need at least one existing account.
        if user_names:
            _render_admin_reset_password_form(user_names)
            _render_admin_drop_user_controls(user_names)
            _render_admin_copy_controls(user_names, guest_configurations)


def _render_admin_unlock_form(configured_password, configured_hash):
    """Password form shown while the admin tools are locked."""
    with st.form("database_admin_sign_in"):
        entered_password = st.text_input(
            "Admin password", type="password", key="database_admin_password"
        )
        submitted = st.form_submit_button("Unlock database tools")
    if submitted:
        if hmac.compare_digest(entered_password, configured_password):
            st.session_state["database_admin_auth_hash"] = configured_hash
            st.session_state["database_admin_feedback"] = None
            st.rerun()
        st.error("Incorrect administrator password.")


def _render_admin_feedback():
    """Display the last admin action's result, if there is one."""
    feedback = st.session_state.get("database_admin_feedback")
    # Older versions stored a (level, message) tuple; upgrade it to the dict form.
    if isinstance(feedback, tuple) and len(feedback) == 2:
        feedback = {"level": feedback[0], "message": feedback[1]}
        st.session_state["database_admin_feedback"] = feedback
    if isinstance(feedback, dict) and feedback.get("message"):
        getattr(st, feedback.get("level", "info"))(feedback["message"])


def _render_admin_users_table(users, guest_configurations):
    """Table of accounts (plus a row for the guest's local settings) with configuration counts."""
    user_rows = []
    user_rows.append(
        {
            "Username": "Guest (local settings)",
            "Created": None,
            "Last login": None,
            "Configurations": len(guest_configurations),
        }
    )
    for user in users:
        user_rows.append(
            {
                "Username": user.username,
                "Created": user.created_at,
                "Last login": user.last_login,
                "Configurations": UserConfiguration.select()
                .where(UserConfiguration.user == user)
                .count(),
            }
        )
    st.dataframe(pd.DataFrame(user_rows), width="stretch", hide_index=True)


def _render_admin_add_user_form():
    """Form that creates an account (same rules as self-registration)."""
    with st.form("database_admin_add_user"):
        new_username = st.text_input("New username")
        new_password = st.text_input("Initial password", type="password")
        add_user = st.form_submit_button("Add user")
    if add_user:
        created_user = _create_user(new_username, new_password)
        if created_user:
            _set_admin_feedback("success", f"Added user '{created_user.username}'.")
        else:
            _set_admin_feedback(
                "error", "Choose a unique username and a non-empty password."
            )
        st.rerun()


def _render_admin_reset_password_form(user_names):
    """Form that sets a new password for an existing account."""
    with st.form("database_admin_reset_password"):
        reset_username = st.selectbox("User to reset", user_names)
        reset_password = st.text_input("New password", type="password")
        reset_user = st.form_submit_button("Reset password")
    if reset_user:
        reset = _set_user_password(reset_username, reset_password)
        if reset:
            _set_admin_feedback(
                "success", f"Reset the password for '{reset_username}'."
            )
        else:
            _set_admin_feedback("error", "Enter a new password for an existing user.")
        st.rerun()


def _render_admin_drop_user_controls(user_names):
    """Delete an account and its configurations; requires ticking a confirmation box."""
    delete_username = st.selectbox(
        "User to drop", user_names, key="database_admin_delete_username"
    )
    confirm_delete = st.checkbox(
        f"Confirm deletion of {delete_username}",
        key=f"database_admin_confirm_delete_{delete_username}",
    )
    delete_user = st.button("Drop user", key="database_admin_delete_submit")
    if delete_user:
        deleted = confirm_delete and _delete_user(delete_username)
        if deleted:
            _set_admin_feedback(
                "success",
                f"Deleted user '{delete_username}' and their configurations.",
            )
        else:
            _set_admin_feedback(
                "warning", "Confirm the deletion and choose an existing user."
            )
        # If the deleted account is the one signed in here, sign it out too.
        if deleted and st.session_state.get("logged_in_user") == delete_username:
            st.session_state["logged_in_user"] = None
            st.session_state.pop("loaded_store_identity", None)
        st.rerun()


def _render_admin_copy_controls(user_names, guest_configurations):
    """Copy a saved configuration (from a user or the guest) to one or more users."""
    st.subheader("Copy a configuration")

    # --- Choose the source -------------------------------------------------
    source_options = [GUEST_ADMIN_SOURCE, *user_names]
    source_username = st.selectbox(
        "Copy from user",
        source_options,
        format_func=lambda value: (
            "Guest (local settings)"
            if value == GUEST_ADMIN_SOURCE
            else value
        ),
        key="database_admin_copy_source_user",
    )
    if source_username == GUEST_ADMIN_SOURCE:
        source_config_names = list(guest_configurations)
    else:
        source_user = User.get(User.username == source_username)
        source_config_names = [
            config.name
            for config in UserConfiguration.select()
            .where(UserConfiguration.user == source_user)
            .order_by(UserConfiguration.name)
        ]

    if not source_config_names:
        st.caption("The selected source user has no saved configurations.")
        return

    source_config_name = st.selectbox(
        "Source configuration",
        source_config_names,
        format_func=lambda value: (
            "Current guest settings"
            if value == GUEST_CURRENT_CONFIG
            else value
        ),
        key=f"database_admin_copy_source_config_{source_username}",
    )

    # --- Choose the destinations and options ---------------------------------
    # A real user cannot be copied onto themselves; the guest can go to anyone.
    destination_user_names = [
        username
        for username in user_names
        if source_username == GUEST_ADMIN_SOURCE
        or username != source_username
    ]
    destinations = st.multiselect(
        "Copy to users",
        destination_user_names,
        key="database_admin_copy_destinations",
    )
    destination_config_name = st.text_input(
        "Destination configuration name (blank keeps the source name)",
        key="database_admin_copy_name",
    )
    overwrite_existing = st.checkbox(
        "Overwrite a configuration with the same name",
        key="database_admin_copy_overwrite",
    )
    if st.button("Copy configuration", key="database_admin_copy_submit"):
        succeeded, message = _copy_configuration_to_users(
            source_username,
            source_config_name,
            destinations,
            destination_config_name=destination_config_name,
            overwrite=overwrite_existing,
        )
        _set_admin_feedback("success" if succeeded else "warning", message)
        st.rerun()


# --- 13c. Syncing the store with the widgets ----------------------------------
def _sync_session_with_store(saved_state, saved_configurations, selected_configuration):
    """Make ``st.session_state`` consistent with the freshly loaded store.

    Runs on every rerun, before the sidebar widgets are drawn, and:
      * copies the stored settings into the widgets when the identity (user/guest) or
        the selected configuration changed since the last copy;
      * fills any missing session keys with the stored values;
      * applies a configuration queued by a Load / Save click on the previous rerun;
      * repairs values that no longer make sense (a deleted configuration, an unknown
        period);
      * chooses a default peer source when the field is blank.
    """
    # 1. New identity or configuration -> overwrite the widgets with the stored values.
    current_store_identity = (
        f"{st.session_state.get('logged_in_user') or 'guest'}:"
        f"{selected_configuration or ''}"
    )
    if st.session_state.get("loaded_store_identity") != current_store_identity:
        _apply_state_to_session(saved_state, selected_configuration)
        st.session_state["loaded_store_identity"] = current_store_identity

    # 2. Fill in anything still missing (first visit).
    for state_key, default_value in saved_state.items():
        if state_key not in st.session_state:
            st.session_state[state_key] = default_value

    if "risk_free_rate_pct" not in st.session_state:
        st.session_state["risk_free_rate_pct"] = float(saved_state["risk_free_rate"]) * 100
    if "active_config_name" not in st.session_state:
        st.session_state["active_config_name"] = selected_configuration
    if "saved_config_selector" not in st.session_state:
        st.session_state["saved_config_selector"] = selected_configuration or ""
    if "config_name_input" not in st.session_state:
        st.session_state["config_name_input"] = selected_configuration or ""

    # 3. A Load / Save click on the previous rerun queued a configuration to show.
    #    It has to be applied here, before the widgets exist, because Streamlit does
    #    not allow changing a widget's value after it has been drawn.
    pending_configuration = st.session_state.pop("pending_configuration", None)
    if pending_configuration:
        _apply_state_to_session(
            pending_configuration.get("state"),
            pending_configuration.get("name"),
        )

    # 4. Repair stale values.
    if (
        st.session_state["active_config_name"] not in saved_configurations
        and st.session_state["active_config_name"] != SYSTEM_DEFAULTS_OPTION
    ):
        st.session_state["active_config_name"] = None
    if (
        st.session_state["saved_config_selector"] not in saved_configurations
        and st.session_state["saved_config_selector"] != SYSTEM_DEFAULTS_OPTION
    ):
        st.session_state["saved_config_selector"] = ""
    if st.session_state.get("selected_period") not in PERIOD_LABELS:
        st.session_state["selected_period"] = DEFAULT_STATE["selected_period"]

    # 5. Blank peer source -> the first non-index ticker in the list (else the first
    #    ticker, else the default).
    initial_tickers = parse_ticker_input(
        st.session_state.get("tickers_input", DEFAULT_STATE["tickers_input"])
    )
    if not str(st.session_state.get("peer_source_input", "")).strip():
        if initial_tickers:
            st.session_state["peer_source_input"] = next(
                (ticker for ticker in initial_tickers if not ticker.startswith("^")),
                initial_tickers[0],
            )
        else:
            st.session_state["peer_source_input"] = DEFAULT_STATE["peer_source_input"]


# --- 13d. Sidebar: saved configurations ---------------------------------------
def _render_saved_configurations_sidebar(saved_configurations):
    """Draw the "Saved Configurations" section.

    Returns ``(selected_saved_name, load_clicked, save_new_clicked,
    update_loaded_clicked, sidebar_status)``.  The three click flags are acted on later
    by ``main`` (loading immediately, saving after prices are fetched so the snapshot
    can be included).  ``sidebar_status`` is a placeholder filled in once the status is
    known.
    """
    st.sidebar.header("Saved Configurations")

    # One-shot message left by the previous rerun's Load / Save / Update.
    feedback = st.session_state.pop("config_feedback", None)
    if feedback:
        getattr(st.sidebar, feedback.get("level", "info"))(feedback["message"])

    saved_config_names = sorted(saved_configurations)
    selected_saved_name = st.sidebar.selectbox(
        "Configuration to load",
        options=["", SYSTEM_DEFAULTS_OPTION] + saved_config_names,
        key="saved_config_selector",
        format_func=lambda value: (
            "Current unsaved configuration"
            if not value
            else SYSTEM_DEFAULTS_LABEL
            if value == SYSTEM_DEFAULTS_OPTION
            else value
        ),
        help="Choose system defaults or a saved configuration to load below.",
    )
    selected_config_entry = (
        saved_configurations.get(selected_saved_name) if selected_saved_name else None
    )
    if selected_config_entry:
        st.sidebar.caption(_saved_configuration_summary(selected_config_entry))

    st.sidebar.text_input(
        "Name for saving",
        key="config_name_input",
        placeholder="e.g. Retirement Funds",
        help="Used when saving the current sidebar settings as a new named configuration.",
    )
    saved_button_col1, saved_button_col2 = st.sidebar.columns(2)
    with saved_button_col1:
        load_selected_clicked = st.button(
            "Load Selected",
            disabled=not selected_saved_name,
            use_container_width=True,
        )
    with saved_button_col2:
        save_new_clicked = st.button("Save As New", use_container_width=True)
    update_loaded_clicked = st.sidebar.button(
        "Update Loaded Config",
        disabled=(
            st.session_state.get("active_config_name") not in saved_configurations
        ),
        use_container_width=True,
        help="Overwrites the currently loaded configuration with any edits and refreshes its saved data snapshot.",
    )
    sidebar_status = st.sidebar.empty()

    return (
        selected_saved_name,
        load_selected_clicked,
        save_new_clicked,
        update_loaded_clicked,
        sidebar_status,
    )


def _handle_load_selected_click(selected_saved_name, state_store, saved_configurations):
    """Load the chosen saved configuration into the widgets, then rerun.

    The configuration is queued in ``pending_configuration`` (applied by
    ``_sync_session_with_store`` on the rerun) and recorded as the selected one.
    """
    if selected_saved_name == SYSTEM_DEFAULTS_OPTION:
        st.session_state["pending_configuration"] = {
            "name": SYSTEM_DEFAULTS_OPTION,
            "state": DEFAULT_STATE.copy(),
        }
        _persist_store(
            state_store,
            saved_configurations,
            SYSTEM_DEFAULTS_OPTION,
            current_state=DEFAULT_STATE.copy(),
        )
        st.session_state["config_feedback"] = {
            "level": "success",
            "message": f"Loaded {SYSTEM_DEFAULTS_LABEL}.",
        }
    elif not selected_saved_name or selected_saved_name not in saved_configurations:
        st.session_state["config_feedback"] = {
            "level": "warning",
            "message": "Select a saved configuration to load.",
        }
    else:
        st.session_state["pending_configuration"] = {
            "name": selected_saved_name,
            "state": saved_configurations[selected_saved_name]["state"],
        }
        _persist_store(
            state_store,
            saved_configurations,
            selected_saved_name,
            current_state=_normalize_state(
                saved_configurations[selected_saved_name]["state"]
            ),
        )
        st.session_state["config_feedback"] = {
            "level": "success",
            "message": f'Loaded "{selected_saved_name}".',
        }
    st.rerun()


# --- 13e. Sidebar: settings widgets ---------------------------------------------
def _render_settings_sidebar():
    """Draw the settings widgets (tickers, baseline, peers, period, options).

    Nothing is returned: each widget stores its value in ``st.session_state`` under its
    ``key``, and ``_build_current_state`` reads them back afterwards.
    """
    st.sidebar.header("Configuration Details")
    st.sidebar.text_area(
        "Edit Tickers (comma-separated)",
        key="tickers_input",
        height=110,
        help="""Enter stock tickers separated by commas. Some common indexes
            include the DJIA (^DJI), S&P 500 (^GSPC), Russell 2000 (^RUT),
            and NASDAQ (^IXIC). E.g. ^dji, ^rut, ^ixic, vtsax, fcntx,
            ponax, ORCL, MSFT,""",
    )
    st.sidebar.text_input(
        "Baseline Index",
        key="market_input",
        help="""Enter the ticker for the baseline index.
            Common ones: ^GSPC (S&P 500), ^DJI (Dow Jones),
            ^IXIC (NASDAQ), ^RUT (Russell 2000)""",
    )

    st.sidebar.header("Peer Lookup")
    st.sidebar.text_input(
        "Peer Source Security",
        key="peer_source_input",
        help="Fund, ETF, or stock ticker used for peer discovery.",
    )
    st.sidebar.text_area(
        "Manual Peer Overrides",
        key="manual_peer_input",
        height=80,
        help="Optional peers to add manually. These are appended to the chart if enabled below.",
    )
    st.sidebar.checkbox(
        "Find Automatic Peers",
        key="enable_auto_peers",
        help="Uses Yahoo Finance categories for funds and industries for stocks to suggest related peers.",
    )
    st.sidebar.checkbox(
        "Add Peers to Comparison Chart",
        key="include_peers_in_chart",
        help="Appends manual peers and discovered peer funds to the downloaded ticker set.",
    )
    st.sidebar.slider(
        "Target Auto Peer Count",
        min_value=1,
        max_value=MAX_AUTO_PEERS,
        key="peer_count",
    )

    st.sidebar.header("Time Period")
    st.sidebar.selectbox(
        "Select period:",
        PERIOD_LABELS,
        key="selected_period",
    )

    st.sidebar.header("Options")
    st.sidebar.checkbox(
        "Show Beta",
        key="show_beta",
        help="Plots the 30-day rolling beta relative to the selected baseline index.",
    )
    st.sidebar.checkbox(
        "Show Sharpe Ratio",
        key="show_sharpe",
        help="Plots the 30-day rolling Sharpe ratio on the secondary axis.",
    )
    st.sidebar.number_input(
        "Annual Risk-Free Rate (%)",
        min_value=-10.0,
        max_value=20.0,
        key="risk_free_rate_pct",
        step=0.25,
        help="Used for Sharpe ratio calculations in the table and optional plot.",
    )


def _render_status(
    status_line, sidebar_status, current_state, active_config_name, active_config_entry
):
    """Fill the status line under the title and the sidebar status caption.

    They say who is using the app, which saved configuration is loaded, and whether the
    widgets still match the saved version.
    """
    config_is_dirty = bool(
        active_config_entry
        and current_state != _normalize_state(active_config_entry.get("state"))
    )

    user_display = st.session_state.get("logged_in_user") or "guest"
    loaded_config_display = (
        SYSTEM_DEFAULTS_LABEL
        if active_config_name == SYSTEM_DEFAULTS_OPTION
        else active_config_name or "Current unsaved configuration"
    )
    status_message = f"User: {user_display} · Configuration: {loaded_config_display}"
    if active_config_entry:
        status_message += " (modified since saving)" if config_is_dirty else " (saved)"
    elif active_config_name == SYSTEM_DEFAULTS_OPTION:
        status_message += " (system defaults)"
    elif active_config_name:
        # Defensive: a name without an entry (normally repaired earlier in the run).
        status_message += " (modified since saving)"
    else:
        status_message += " (unsaved)"
    status_line.write(status_message)

    if active_config_entry:
        status_text = f'Loaded configuration: "{active_config_name}"'
        if config_is_dirty:
            sidebar_status.caption(f"{status_text} | unsaved edits")
        else:
            sidebar_status.caption(f"{status_text} | synced with saved version")
    elif active_config_name == SYSTEM_DEFAULTS_OPTION:
        sidebar_status.caption(
            "System defaults loaded; edits are not saved as a named configuration."
        )
    else:
        sidebar_status.caption("Working in an unsaved configuration.")


# --- 13f. Peers and prices for this run -----------------------------------------
def _resolve_peers(peer_source, enable_auto_peers, peer_count, manual_peers):
    """Look up the peer source's metadata and, if enabled, its automatic peers.

    Returns ``(peer_source_metadata, auto_peers, peer_lookup_error, peer_lookup_note)``.
    Automatic lookup supports funds/ETFs and stocks; anything else (an index, say)
    yields an explanatory error instead.
    """
    peer_source_metadata = None
    auto_peers = []
    peer_lookup_error = None
    peer_lookup_note = None

    if peer_source:
        peer_source_metadata = fetch_security_metadata(peer_source)
        if enable_auto_peers:
            if _is_fund_quote_type(peer_source_metadata["quote_type"]):
                auto_peers, peer_lookup_error, peer_lookup_note = discover_peer_funds(
                    peer_source,
                    peer_source_metadata["category"],
                    peer_source_metadata["quote_type"],
                    peer_source_metadata["exchange"],
                    peer_source_metadata["family"],
                    peer_source_metadata["name"],
                    peer_count,
                    manual_peers,
                )
            elif _is_equity_quote_type(peer_source_metadata["quote_type"]):
                auto_peers, peer_lookup_error, peer_lookup_note = discover_peer_stocks(
                    peer_source,
                    peer_source_metadata["sector"],
                    peer_source_metadata["industry"],
                    peer_source_metadata["exchange"],
                    peer_source_metadata["market_cap"],
                    peer_count,
                    manual_peers,
                )
            else:
                peer_lookup_error = (
                    "Automatic peer lookup currently supports mutual funds, ETFs, and stocks."
                )
    return peer_source_metadata, auto_peers, peer_lookup_error, peer_lookup_note


def _comparison_tickers(tickers, manual_peers, auto_peers, include_peers_in_chart):
    """Tickers to chart: the user's list, plus manual and automatic peers if enabled."""
    comparison_tickers = list(tickers)
    if include_peers_in_chart:
        comparison_tickers = comparison_tickers + manual_peers + [
            peer["Ticker"] for peer in auto_peers
        ]
    return dedupe_tickers(comparison_tickers)


def _load_prices(required_symbols, start, end, saved_data_cache):
    """Fetch and validate prices for the chart.

    Returns ``(prices, price_fetch_info, price_fetch_error)``.  ``price_fetch_error`` is
    a user-facing message (missing symbols, no data, or a download exception) or
    ``None`` on success, in which case ``prices`` holds exactly ``required_symbols``.
    """
    prices = None
    price_fetch_error = None
    price_fetch_info = {
        "message": None,
        "used_saved_cache": False,
        "refreshed_cache": False,
    }

    try:
        prices, price_fetch_info = fetch_prices_with_cache(
            required_symbols,
            start,
            end,
            saved_data_cache,
        )
        missing_symbols = [
            symbol for symbol in required_symbols if symbol not in prices.columns
        ]
        if missing_symbols:
            price_fetch_error = f"Missing price data for: {', '.join(missing_symbols)}"
        else:
            prices = prices[required_symbols].dropna(how="all")
            if prices.empty:
                price_fetch_error = (
                    "No price data was returned for the selected symbols and period."
                )
    except Exception as exc:
        price_fetch_error = f"Error downloading data: {exc}"

    return prices, price_fetch_info, price_fetch_error


# --- 13g. Saving price snapshots and configurations ---------------------------------
def _refresh_snapshot_if_changed(
    state_store,
    saved_configurations,
    active_config_name,
    active_config_entry,
    current_state,
    current_data_cache,
):
    """Keep the loaded configuration's price snapshot current, automatically.

    Only applies while the widgets still match the saved settings.  When the freshly
    built snapshot differs from the stored one (new dates, different symbols), the
    configuration is re-saved with it.  Returns a caption to show, or ``None``.
    """
    active_config_matches_current = bool(
        active_config_entry
        and current_state == _normalize_state(active_config_entry.get("state"))
    )
    if not (
        active_config_matches_current
        and current_data_cache
        and _data_cache_changed(active_config_entry.get("data_cache"), current_data_cache)
    ):
        return None

    saved_configurations[active_config_name] = _build_saved_configuration(
        active_config_name,
        current_state,
        current_data_cache,
        active_config_entry,
    )
    _persist_store(state_store, saved_configurations, active_config_name)
    return f'Saved data snapshot refreshed through {current_data_cache["data_end"]}.'


def _handle_save_new_click(
    state_store, saved_configurations, current_state, current_data_cache
):
    """"Save As New": store the current settings (and price snapshot) under a new name."""
    new_name = str(st.session_state.get("config_name_input", "")).strip()
    if not new_name:
        st.sidebar.warning("Enter a configuration name before saving.")
    elif new_name == SYSTEM_DEFAULTS_OPTION:
        st.sidebar.warning("That configuration name is reserved for System Defaults.")
    elif new_name in saved_configurations:
        st.sidebar.warning(
            f'"{new_name}" already exists. Load it and use Update Loaded Config, or choose a new name.'
        )
    else:
        saved_configurations[new_name] = _build_saved_configuration(
            new_name,
            current_state,
            current_data_cache,
        )
        st.session_state["pending_configuration"] = {
            "name": new_name,
            "state": current_state,
        }
        _persist_store(state_store, saved_configurations, new_name)
        if current_data_cache:
            message = f'Saved "{new_name}" with the current price snapshot.'
        else:
            message = (
                f'Saved "{new_name}" without a price snapshot because the latest download did not succeed.'
            )
        st.session_state["config_feedback"] = {
            "level": "success",
            "message": message,
        }
        st.rerun()


def _handle_update_loaded_click(
    state_store, saved_configurations, current_state, current_data_cache
):
    """"Update Loaded Config": overwrite the loaded configuration with the current settings and snapshot."""
    target_name = st.session_state.get("active_config_name")
    if not target_name or target_name not in saved_configurations:
        st.sidebar.warning("Load a saved configuration before updating it.")
    else:
        saved_configurations[target_name] = _build_saved_configuration(
            target_name,
            current_state,
            current_data_cache,
            saved_configurations.get(target_name),
        )
        st.session_state["pending_configuration"] = {
            "name": target_name,
            "state": current_state,
        }
        _persist_store(state_store, saved_configurations, target_name)
        if current_data_cache:
            message = f'Updated "{target_name}" and refreshed its saved price snapshot.'
        else:
            message = (
                f'Updated "{target_name}" but could not refresh its price snapshot because the latest download failed.'
            )
        st.session_state["config_feedback"] = {
            "level": "success",
            "message": message,
        }
        st.rerun()


# --- 13h. Main page sections ----------------------------------------------------
def _render_peers_section(
    peer_source,
    peer_source_metadata,
    manual_peers,
    auto_peers,
    enable_auto_peers,
    peer_lookup_error,
    peer_lookup_note,
):
    """The "Peers" section: what the peer source is, any lookup message, and the peer table."""
    # Classify the peer source so the caption and table use the right wording.
    peer_source_mode = "unknown"
    if peer_source_metadata:
        if _is_fund_quote_type(peer_source_metadata["quote_type"]):
            peer_source_mode = "fund"
        elif _is_equity_quote_type(peer_source_metadata["quote_type"]):
            peer_source_mode = "stock"

    st.subheader("Peers")
    if not peer_source:
        st.info(
            "Enter a fund, ETF, or stock ticker in Peer Source Security to discover related peers."
        )
    elif peer_source_metadata and peer_source_metadata["error"]:
        st.warning(
            f"Could not load peer source metadata for {peer_source}: {peer_source_metadata['error']}"
        )
    else:
        source_name = (
            (peer_source_metadata["name"] if peer_source_metadata else None) or peer_source
        )
        if peer_source_mode == "fund":
            category_label = (
                peer_source_metadata["category"] if peer_source_metadata else None
            ) or "N/A"
            family_label = (
                peer_source_metadata["family"] if peer_source_metadata else None
            ) or "N/A"
            st.caption(
                f"Peer source: {peer_source} ({source_name}) | Category: {category_label} | Family: {family_label}"
            )
        elif peer_source_mode == "stock":
            industry_label = (
                peer_source_metadata["industry"] if peer_source_metadata else None
            ) or "N/A"
            sector_label = (
                peer_source_metadata["sector"] if peer_source_metadata else None
            ) or "N/A"
            st.caption(
                f"Peer source: {peer_source} ({source_name}) | Industry: {industry_label} | Sector: {sector_label}"
            )
        else:
            st.caption(f"Peer source: {peer_source} ({source_name})")

        if peer_lookup_error and enable_auto_peers:
            st.info(f"Automatic peer lookup is unavailable right now: {peer_lookup_error}")
        elif peer_lookup_note and enable_auto_peers:
            st.info(peer_lookup_note)

        peer_table = build_peer_table(
            manual_peers, auto_peers, peer_source, peer_source_metadata
        )
        if peer_table.empty:
            st.info("No peers to show yet. Add manual peers or enable automatic peer discovery.")
        else:
            st.dataframe(peer_table, width="stretch", hide_index=True)


# ============================================================================
# 14. ENTRY POINT
# ============================================================================
def _init_databases():
    """Open the users database and the shared ticker-cache database (idempotent)."""
    _ensure_user_database()
    initialize_ticker_cache_database()


def main():
    """Build the whole page.  Streamlit calls this on every rerun (see the module docstring)."""
    # Must be the first Streamlit call of a run.
    st.set_page_config(page_title=APP_TITLE)
    _init_databases()

    # --- Header, sign-in and administration ---------------------------------
    st.title(APP_TITLE)
    status_line = st.empty()  # filled in below, once the configuration status is known
    _init_login_session_state()
    _render_sign_in_panel()
    _render_database_admin_panel()

    # --- Load the store and bring the widgets in line with it ---------------
    state_store = load_application_store()
    saved_state = state_store["current_state"]
    saved_configurations = state_store["saved_configurations"]
    selected_configuration = state_store["selected_configuration"]
    _sync_session_with_store(saved_state, saved_configurations, selected_configuration)

    # --- Sidebar ---------------------------------------------------------------
    (
        selected_saved_name,
        load_selected_clicked,
        save_new_clicked,
        update_loaded_clicked,
        sidebar_status,
    ) = _render_saved_configurations_sidebar(saved_configurations)
    if load_selected_clicked:
        _handle_load_selected_click(selected_saved_name, state_store, saved_configurations)
    _render_settings_sidebar()

    # --- Snapshot the widgets and persist them ----------------------------------
    current_state = _build_current_state()
    tickers = parse_ticker_input(current_state["tickers_input"])
    market = current_state["market_input"]
    peer_source = current_state["peer_source_input"]
    manual_peers = parse_ticker_input(current_state["manual_peer_input"])
    risk_free_rate = current_state["risk_free_rate"]
    selected_period = current_state["selected_period"]
    active_config_name = st.session_state.get("active_config_name")
    active_config_entry = (
        saved_configurations.get(active_config_name) if active_config_name else None
    )

    _render_status(
        status_line, sidebar_status, current_state, active_config_name, active_config_entry
    )
    _persist_store(
        state_store,
        saved_configurations,
        active_config_name
        if active_config_entry or active_config_name == SYSTEM_DEFAULTS_OPTION
        else None,
        current_state=current_state,
    )

    if not tickers:
        st.error("Please enter at least one ticker symbol.")
        st.stop()

    # --- Peers and the list of securities to chart --------------------------------
    peer_source_metadata, auto_peers, peer_lookup_error, peer_lookup_note = _resolve_peers(
        peer_source,
        current_state["enable_auto_peers"],
        current_state["peer_count"],
        manual_peers,
    )
    comparison_tickers = _comparison_tickers(
        tickers, manual_peers, auto_peers, current_state["include_peers_in_chart"]
    )

    # --- Prices -------------------------------------------------------------------
    end = pd.Timestamp.today()
    selected_period_offset = PERIOD_OPTIONS[selected_period]
    start = (
        pd.Timestamp("1900-01-01")  # "Max": the data source clamps this to the first available date
        if selected_period_offset is None
        else end - selected_period_offset
    )
    # The baseline index is needed for beta/Sharpe even if it is not charted.
    required_symbols = dedupe_tickers(comparison_tickers + [market])

    # A saved price snapshot is only trusted while the widgets match the saved settings.
    active_config_matches_current = bool(
        active_config_entry
        and current_state == _normalize_state(active_config_entry.get("state"))
    )
    saved_data_cache = (
        active_config_entry.get("data_cache") if active_config_matches_current else None
    )

    st.sidebar.info(f'Preparing data for: {", ".join(required_symbols)}')
    prices, price_fetch_info, price_fetch_error = _load_prices(
        required_symbols, start, end, saved_data_cache
    )

    # --- Saved-configuration actions that need the fresh prices -----------------
    # Building the snapshot serialises the whole price table, so it is only done when
    # the download succeeded.
    current_data_cache = (
        _build_price_cache_payload(required_symbols, prices, start, end)
        if price_fetch_error is None
        else None
    )
    auto_cache_message = _refresh_snapshot_if_changed(
        state_store,
        saved_configurations,
        active_config_name,
        active_config_entry,
        current_state,
        current_data_cache,
    )
    if save_new_clicked:
        _handle_save_new_click(
            state_store, saved_configurations, current_state, current_data_cache
        )
    if update_loaded_clicked:
        _handle_update_loaded_click(
            state_store, saved_configurations, current_state, current_data_cache
        )

    # --- Data notes and fatal errors ---------------------------------------------
    if price_fetch_info["message"]:
        st.sidebar.caption(price_fetch_info["message"])
    if auto_cache_message:
        st.sidebar.caption(auto_cache_message)
    if price_fetch_error:
        st.error(price_fetch_error)
        st.stop()

    # --- Main page content ----------------------------------------------------------
    security_display_names = _build_security_display_names(comparison_tickers)
    prices_norm = _normalize_prices(prices)

    fig = _build_performance_figure(
        prices,
        prices_norm,
        comparison_tickers,
        market,
        selected_period,
        current_state["show_beta"],
        current_state["show_sharpe"],
        risk_free_rate,
        security_display_names,
    )
    st.pyplot(fig)

    st.subheader(f"Risk Metrics for {selected_period} (relative to Baseline Index)")
    metrics_df = _build_risk_metrics_table(
        prices, comparison_tickers, market, risk_free_rate, security_display_names
    )
    st.dataframe(metrics_df, width="stretch")

    _render_peers_section(
        peer_source,
        peer_source_metadata,
        manual_peers,
        auto_peers,
        current_state["enable_auto_peers"],
        peer_lookup_error,
        peer_lookup_note,
    )

    st.subheader("Normalized Price Data")
    st.dataframe(prices_norm[comparison_tickers], width="stretch")


# Streamlit runs this file as ``__main__``; importing it (for tests) does not draw a page.
if __name__ == "__main__":
    main()
