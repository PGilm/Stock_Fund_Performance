# Stock Performance Tracker

A Streamlit app for tracking stock, ETF, and index performance with per-user saved configuration storage.

This app lets you:
- compare normalized performance for multiple tickers over selected time periods, including the maximum available Yahoo Finance history
- measure rolling beta and Sharpe ratio relative to a baseline index
- discover peer funds or stocks automatically from a peer source ticker
- save named dashboard configurations per user
- restore the last-used user configuration automatically on login

## Features

- **User authentication**: sign in or register from the sidebar.
- **Saved configurations**: save and load named dashboard setups for each user.
- **Database storage**: user accounts and saved configurations are stored in a local SQLite database.
- **Auto peers**: discover related securities for ETFs, mutual funds, and stocks.
- **Shared ticker caching**: downloaded ticker metadata and adjusted-close price history are stored in a centralized SQLite cache and reused across users.
- **Snapshot caching**: data snapshots are also saved with each configuration for fast dashboard restores.
- **Database administration**: authorized administrators can add and remove users, reset passwords, and copy a saved configuration to multiple users.

## Quick start

1. Install the dependencies with [uv](https://docs.astral.sh/uv/). `pyproject.toml` and `uv.lock` are the single source of truth for dependencies, and the Python version comes from `.python-version`:

   ```bash
   uv sync
   ```

2. Create your local environment file from the example:

   ```bash
   cp .env.example .env
   ```

3. Run the application (`--env-file .env` loads the file from step 2):

   ```bash
   uv run --env-file .env streamlit run pgStocks.py
   ```

4. Open the URL shown by Streamlit in your browser.

## How to use it

1. Use the sidebar to enter:
   - a list of tickers to compare
   - a baseline index for risk metrics
   - a peer source ticker for related-security discovery
   - manual peer overrides and peer count
   - the analysis period, including `Max` for all available Yahoo Finance history, 5, 3, 2, and 1 year periods, beta/sharpe options, and risk-free rate
2. Save your current configuration using a memorable name.
3. Sign in or register in the sidebar to keep your personal configurations.
4. When signed in, the app restores your last used saved configuration automatically.

## Data Storage

The app stores user data in your platform-specific config directory. On Linux, the default files are:

- `~/.config/pgStocks/pgStocks_users.db` for users and saved configurations
- `~/.config/pgStocks/pgStocks_ticker_cache.db` for shared ticker metadata and price history

The ticker cache is shared by all users of the local app. It keeps the longest history it has seen for each ticker, backfills older missing ranges when a user asks for a longer period, and appends newer dates as needed so Yahoo Finance is only called for missing or refreshed market data.

## Database administration

The **Database administration** panel works without additional setup. Its default password is `Admin`; override it with `PGSTOCKS_ADMIN_PASSWORD` or an `admin_password` Streamlit secret. The panel allows you to add and drop accounts, reset passwords, and copy a user's saved configuration to one or more other users. It also lists the guest's local configurations as a copy source, including the current guest settings. Existing destination configurations are preserved unless you select the overwrite option.

On Streamlit Community Cloud, set an `admin_password` secret to replace the default before sharing the app publicly.

```toml
# .streamlit/secrets.toml
admin_password = "replace-the-default-password"
```

A new or empty installation starts with the built-in `Default` configuration and its default ticker list, so no local state file or Streamlit secret is needed to launch the dashboard.

The panel displays the active users database path. User passwords are stored as salted PBKDF2 hashes; existing accounts are upgraded to the salted format when they next sign in.

Ticker metadata refreshes at most daily when available, and price history is checked once per market session. New tickers and older requested ranges use a full-history download so the shared cache stays comprehensive. Repeated requests for the same missing range are cached temporarily, and peer screening reuses a ranked candidate list for one hour; moving the peer-count slider therefore extends the same ordered list without screening again.

## Notes

- If you are not signed in, the app still works as a guest using the local JSON state file.
- The app uses `yfinance` for market prices, security metadata, and peer screening.
- Existing saved configurations are kept per user and are not shared across accounts.
- Community Cloud does not guarantee persistence for local files, so its SQLite databases and guest settings can be reset when the app restarts. Use an external database or storage service if account and configuration data must survive restarts.
