# Finance scripts repo

Every script, grouped by topic: open [`tools.html`](tools.html) (built from
[`tools_catalog.toml`](tools_catalog.toml); the command to rebuild it is at the top of that file).

This repo contains python scripts and libre office functions for performing financial analytics.

## Setup

**Starting Host & Directory:** this Mac, `~/dev/financial-analytics`

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -e .
```

Expected output: the last command ends with `Successfully installed financial-analytics-0.0.0`.

> [!IMPORTANT]
> `core/` and `quote_server/` are importable only inside this repo's virtualenv, after `pip install -e .`. Run every Python tool in this repo with the venv's Python.

**Run a tool (either way):**

```bash
.venv/bin/python bond-analytics/bond_price_server.py
```

```bash
source .venv/bin/activate
python bond-analytics/bond_price_server.py
```

Expected output of `.venv/bin/python -c "import core; print(core.__file__)"`:

```
/Users/<user>/dev/financial-analytics/core/__init__.py
```

**Troubleshooting**

| Symptom | Cause | Fix |
|---|---|---|
| `ImportError: cannot import name 'webull_bond_fetcher' from 'core' (/Users/<user>/dev/<other-repo>/core/__init__.py)` | A global `python3` that has another repo's `core` installed | Run with `.venv/bin/python` |
| `ModuleNotFoundError: No module named 'core'` or `'quote_server'` | `pip install -e .` has not been run in `.venv` | `.venv/bin/pip install -e .` |
| `ModuleNotFoundError: No module named 'fastapi'` (or another package) | Dependencies not installed in `.venv` | `.venv/bin/pip install -r requirements.txt` |
| A LaunchAgent fails to start with one of the errors above | Its plist points at a different Python | Re-run its install script with `.venv/bin/python` |

## API Keys and Environment Variables

This project uses API keys from various financial data providers. For security, all API keys should be stored in environment variables instead of in the code.

### Setting up environment variables

#### Using a .env file (recommended)

1. Create a file named `.env` in the project root directory
2. Add your API keys to this file in the format:
   ```
   ALPHA_VANTAGE_KEY=your_api_key_here
   # Add other API keys as needed
   ```
3. Make sure `.env` is listed in your `.gitignore` file so it won't be committed to the repository
4. Install the dotenv package with `pip install python-dotenv`
5. Add this code at the beginning of any script that needs to use these variables:
   ```python
   from dotenv import load_dotenv
   load_dotenv()  # Load variables from .env file
   ```

#### Using system environment variables

You can also set environment variables directly in your shell:

```bash
# For Unix/Linux/macOS
export ALPHA_VANTAGE_KEY=your_api_key_here

# For Windows (Command Prompt)
set ALPHA_VANTAGE_KEY=your_api_key_here

# For Windows (PowerShell)
$env:ALPHA_VANTAGE_KEY="your_api_key_here"
```

### Required API Keys

- **Alpha Vantage**: Required for `value_screener.py` and `test_alpha_vantage.py`. Get a free key at [Alpha Vantage](https://www.alphavantage.co/support/#api-key).
- **Financial Modeling Prep (FMP)**: Required for `getBookValueFMP`. Get a free key at [FMP](https://financialmodelingprep.com).


## The Tools

### calculate_YTW

This script calculates a bond's Yield to Maturity (YTM) using the industry-standard Bond Equivalent Yield (BEY) method, which accounts for accrued interest and semi-annual coupon payments.

> **Dependencies**
> - Python 3.10 or later  
> - No third-party dependencies (only Python standard library modules are used)

![](https://github.com/sancheza/Finance-scripts/blob/main/assets/calculate_YTW_demo.gif)

### getBookValueFMP

This is a Google Sheets function that populates book value in a worksheet for a set of tickers.

#### Usage
Create a Google worksheet with stock tickers in one column and a trigger cell used for activating the function in another. In the demo below, tickers are housed in column A and the trigger cell is N2. The trigger cell is useful if you are using a free API with limits. If not, feel free to remove it.

You will need to update the function with your API key. You can obtain it at the link listed below under Dependencies.

The function will populate the cell in which it is called as well as the two to the right of it. See cells I2 through K2 in the demo below.

> **Dependencies**
> - Google Sheets
> - Financial Modeling Prep (FMP) free API key [(get it here)](https://financialmodelingprep.com)

![](https://github.com/sancheza/Finance-scripts/blob/main/assets/getBookValueFMP-demo.gif)


### get_dividend
This script retrieves the Forward Dividend Yield for a given stock ticker from Yahoo Finance. It can be run from the terminal or called by a Libre Office macro to populate relevant cells.

> **Dependencies**
> - Python 3.10 or later
> - requests
> - BeautifulSoup

![](https://github.com/sancheza/Finance-scripts/blob/main/assets/get_dividend_demo.gif)

### get_earnings_date
This script retrieves the next earnings date for a given stock ticker. It can be run from the terminal or called by other scripts.

> **Dependencies**
> - Python 3.10 or later
> - requests
> - beautifulsoup4

### get_ex_dividend
This script retrieves the Ex-Dividend date for a given stock ticker. Similar to get_earnings_date, it can be run from the terminal or integrated into other workflows.

> **Dependencies**
> - Python 3.10 or later
> - requests
> - beautifulsoup4

### get_fair_value
This script fetches fair value estimates for a given stock ticker.

> **Dependencies**
> - Python 3.10 or later
> - playwright
> - beautifulsoup4

### get_forwardpe
This script retrieves the Forward P/E ratio for a given stock ticker. It provides a reliable way to get forward valuation metrics.

> **Dependencies**
> - Python 3.10 or later
> - yfinance

### get_pb
This script retrieves the Price-to-Book (P/B) ratio for a given stock ticker.

> **Dependencies**
> - Python 3.10 or later
> - yfinance

### get_projected_fcf
This script fetches the projected Free Cash Flow (FCF) for a given stock ticker.

> **Dependencies**
> - Python 3.10 or later
> - playwright
> - beautifulsoup4

### get_ticker_range
This script downloads historical price data for a list of tickers and calculates the 30-day low and high prices. It outputs a summary table with the range data.

> **Dependencies**
> - Python 3.10 or later
> - yfinance
> - pandas

### get_yearly_performance
This script retrieves stock performance data for a given ticker and year. It returns the start price, end price, dollar change, and percent change for the specified year.

> **Dependencies**
> - Python 3.10 or later
> - yfinance
> - pandas

### value_price_screener
This tool performs value analytics by identifying historically undervalued dividend-paying companies from the S&P 500 and measuring their performance in the year following the target year. It enables rigorous backtesting of value investing principles using accurate historical data.

> **Dependencies**
> - Python 3.10 or later  
> - yfinance  
> - pandas  
> - requests  
> - wcwidth

![](https://github.com/sancheza/Finance-scripts/blob/main/assets/value_price_screener_demo.gif)

### value_screener
This script screens stocks using value investing principles. It analyzes financial data from Alpha Vantage, SEC EDGAR, and Yahoo Finance to identify stocks that may be undervalued and that meet value criteria for safety, profitability, and growth.

By default, the script evaluates all S&P 500 tickers (NYSE and NASDAQ) as listed on Wikipedia. You can customize the universe by editing the code or cached data.

> **Dependencies**
> - Python 3.10 or later  
> - yfinance  
> - pandas  
> - pandas_datareader  
> - ijson  
> - requests  
> - alpha_vantage

![](https://github.com/sancheza/Finance-scripts/blob/main/assets/value_screener_demo.gif)

### value_screener_peak_drawdown
This script analyzes the current S&P 500 constituents and identifies stocks that are down a specified percentage or more from their peak price over the past N years, with an optional minimum market capitalization filter.

> **Dependencies**
> - Python 3.10 or later  
> - yfinance  
> - pandas  
> - wcwidth

![](https://github.com/sancheza/Finance-scripts/blob/main/assets/value_screener_peak_drawdown_demo.gif)

## Bond Analytics Tools

The following tools are located in the `bond-analytics/` directory and focus on US Treasury bond analysis.

### bond_alert
This script monitors US Treasury bond yields (10Y, 20Y, 30Y, and 10Y TIPS) using the FRED API. It checks if yields exceed configured thresholds and sends email alerts when thresholds are breached.

> **Dependencies**
> - Python 3.10 or later
> - requests
> - python-dotenv

### bond_market_analyzer
This script analyzes Treasury bonds from the secondary market. It parses input data (CUSIP, price, yield) and calculates various metrics including Yield to Maturity (YTM) using the Bond Equivalent Yield (BEY) method. It fetches live quotes via `webull_bond_fetcher` by default, with `finra_bond_fetcher` available as a dormant fallback (`--source finra`). Can also be scheduled to run daily via `setup_daily_fetch_launchd.py`.

> **Dependencies**
> - Python 3.10 or later
> - requests (used by calculate_YTW, webull_bond_fetcher, and finra_bond_fetcher)

### bond_market_analyzer_viewer
This script reads treasury bond data from a JSON file and displays it in a well-formatted table. It's used to visualize data generated by other bond analytics tools.

> **Dependencies**
> - Python 3.10 or later
> - Standard library only

### bond_price_server
This script serves an interactive, multi-bond price comparison chart in the browser (the static page in `web/`), with checkboxes to show/hide individual bonds and preset time ranges (1M/3M/6M/1Y/5Y/All). It exposes a small JSON API that fetches each watchlist CUSIP's price/yield history from Webull server-side (avoiding browser CORS restrictions) and caches successful fetches to disk so a failed fetch for one CUSIP doesn't blank out the others. The bond list is configured in `data/json/bond_price_watchlist.json`.

> **Dependencies**
> - Python 3.10 or later
> - Standard library only (uses webull_bond_fetcher module)

### bond_return_calc
This script calculates the total return for Treasury bonds. It uses the Newton-Raphson method to compute yield and accounts for settlement dates, coupon payments, and semi-annual compounding.

> **Dependencies**
> - Python 3.10 or later
> - scipy
> - python-dateutil
> - tabulate
> - thefuzz

### bond_yield_high_alert
This script monitors configured Treasury maturity series (2Y, 10Y, 20Y, 30Y, and 10Y TIPS) against their own lookback highs using Webull's intraday yield data, and plays a sound and shows a persistent popup when a yield makes a new lookback high. The comparison uses the window measured before the live print, so a level that merely holds does not re-alert. The popup requires an active GUI (Aqua) login session; running it headless (e.g. over SSH with no one signed in) fails with a clear error instead of showing anything. Configure the series in `.env`:

```
BOND_TYPES=2Y_NOTE,10Y_NOTE,20Y_BOND,30Y_BOND,10Y_TIPS
```

Set the lookback with `LOOKBACK_TRADING_DAYS` near the top of the script (7 by default). That one constant drives the window, the reported `<N>D_high=` label, the popup text, and the help text:

```python
LOOKBACK_TRADING_DAYS = 7
```

Check once, without sound or popup:

```bash
cd bond-analytics && python3 bond_yield_high_alert.py --dry-run
```

```
term=10Y_NOTE label=10-Year Treasury Note current_yield=5.179% 7D_high=5.228% high_date=2026-09-25 window=2026-09-17..2026-09-25 as_of=2026-09-25T12:25:00-04:00 [no alert]
No configured series is above its 7-trading-day high.
```

**Scheduling on macOS** installs a LaunchAgent that runs the check on a cadence during the cash session (07:00 to the 17:00 ET close, weekdays) and does nothing outside it. The sound options given at install time are carried into the scheduled command.

```bash
# Install, checking every 5 minutes
cd bond-analytics && python3 bond_yield_high_alert.py --install-schedule 5

# Confirm it will fire, when it next fires, and that it has been running
python3 bond_yield_high_alert.py --schedule-status
```

```
Scheduled:     yes
Last executed: 2026-09-25 12:40:02 EDT
Cadence:       every 5 min, Mon-Fri 07:00-17:00 ET (121 firings per session)
Next run:      Fri 25 Sep 12:45 EDT (in 3 min)
Runs:          2 (last exit code 0)
Label:         com.asanchez.bondanalytics.bondhigh
Plist:         /Users/asanchez/Library/LaunchAgents/com.asanchez.bondanalytics.bondhigh.plist
Log:           /Users/asanchez/dev/financial-analytics/bond-analytics/logs/bond_yield_high_schedule.log
```

`Scheduled` is the yes/no answer to "will this fire again": `yes` only when launchd has the agent loaded, and `no` when either no plist is installed or the installed one is not loaded (status prints the `launchctl bootstrap` command that fixes the second case). `Last executed` is when the scheduled job last wrote to its log, and `never` until it runs once; a foreground run in another terminal does not change it.
Change the cadence by re-running `--install-schedule` with a new value; it regenerates the plist and reloads it, so the plist itself isn't hand-edited. Preview any of these with `--dry-run` first. Remove the schedule with:

```bash
cd bond-analytics && python3 bond_yield_high_alert.py --remove-schedule
```

Other alert sounds: `--sound` takes `asset` (the bundled MP3, default), `beeps`, `buzz`, `chime`, `klaxon`, `siren`, or `none`; `--sound-file PATH`, `--sound-repeats N`, and `--raise-volume` adjust playback.

> **Dependencies**
> - Python 3.10 or later
> - requests
> - python-dotenv
> - tkinter (Tcl/Tk) for the popup — a Homebrew Python install needs `brew install python-tk`

### finra_bond_fetcher
This script fetches Treasury security reference and last-trade data from FINRA's public Fixed Income data service. It was the original data source for `bond_market_analyzer.py` but is now dormant (kept in the codebase and reachable via `--source finra`) after being superseded by `webull_bond_fetcher.py`, due to an unreliable reference coupon field and stale pricing for thinly-traded CUSIPs.

> **Dependencies**
> - Python 3.10 or later
> - requests

### generate_auction_calendar
This script generates a Treasury auction calendar by fetching upcoming auction dates from the TreasuryDirect website. It provides a comprehensive schedule of upcoming Treasury bill, note, and bond auctions.

> **Dependencies**
> - Python 3.10 or later
> - requests
> - beautifulsoup4

### get_bond_yield
This script fetches current Treasury yields from the FRED (Federal Reserve Economic Data) API. It supports various maturities including Treasury Bills (4W, 8W, 13W, etc.) and Treasury Notes/Bonds (2Y, 5Y, 10Y, 20Y, 30Y).

> **Dependencies**
> - Python 3.10 or later
> - requests

### setup_daily_fetch_launchd
This script generates and installs the macOS LaunchAgent that runs `bond_market_analyzer.py --daily` on a schedule (10:00 local time by default). It's safe to re-run: it always regenerates the plist from the constants at the top of the file and reloads it, so rescheduling is just editing those constants and re-running.

> **Dependencies**
> - Python 3.10 or later (macOS only)
> - Standard library only

### webull_bond_fetcher (`core/webull_bond_fetcher.py`)
This module fetches near-real-time Treasury bond quotes (last price, bid/ask, yield, coupon) and historical price/yield series from Webull's public quote page by CUSIP, via a page-scrape rather than an official API. It's the active/default data source for `bond_market_analyzer.py` and `bond_price_server.py`.

> **Dependencies**
> - Python 3.10 or later
> - requests


## Quote Server

Serves stock and Treasury bond prices to spreadsheets on `127.0.0.1`. Full usage, API, LibreOffice Calc integration (`GETQUOTE()`), error codes, and troubleshooting: [`quote_server/README.md`](quote_server/README.md).

```bash
quote_server/scripts/start_quote_server.sh
```

## LibreOffice Macros

The following macros are located in the `macros/` directory and integrate with LibreOffice Calc to populate financial data in spreadsheets.

### get_fair_value_macro
This LibreOffice Calc macro reads ticker symbols from column A and populates the corresponding "Fair Value" columns by calling the get_fair_value.py script. Numeric values are stored as numbers for calculations, while "N/A" entries are stored as text.

> **Dependencies**
> - LibreOffice Calc
> - Python 3.10 or later

### forward_pe_macro
This LibreOffice Calc macro reads ticker symbols from column A and populates the corresponding "Forward PE" column by calling the get_forwardpe.py script. It stores numeric values as numbers and "N/A" entries as text.

> **Dependencies**
> - LibreOffice Calc
> - Python 3.10 or later

### get_pb_macro
This LibreOffice Calc macro reads ticker symbols from column A and populates the corresponding "P/B" column by calling the get_pb.py script. It stores numeric values as numbers and "N/A" entries as text.

> **Dependencies**
> - LibreOffice Calc
> - Python 3.10 or later

### get_ex_dividend_macro
This LibreOffice Calc macro reads ticker symbols from column A and populates the corresponding "Ex-Dividend" column by calling the get_ex_dividend.py script.

> **Dependencies**
> - LibreOffice Calc
> - Python 3.10 or later

### get_dividend_macro
This LibreOffice Calc macro reads ticker symbols from column A and populates the corresponding "Dividend Yield" column by calling the get_dividend.py script. It stores numeric values as numbers and "N/A" entries as text.

> **Dependencies**
> - LibreOffice Calc
> - Python 3.10 or later

