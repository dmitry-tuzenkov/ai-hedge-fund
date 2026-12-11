"""OpenBB-backed DataClient — a community/no-API-key alternative to Financial Datasets.

OpenBB (https://openbb.co) is an aggregator: one Python SDK in front of many
upstream providers (Yahoo Finance, SEC EDGAR, FMP, Polygon, ...). This class
satisfies `hedge_fund.data.protocol.DataClient` structurally (see that module
for the full contract every provider must honor), so a mandate can point at
it instead of Financial Datasets. Nothing in the engine imports this module —
pass an instance wherever a `DataClient` is expected:

    from hedge_fund.data.openbb_client import OpenBBClient
    from hedge_fund.data.cached import CachedDataClient

    fd = CachedDataClient(OpenBBClient())
    result = backtest_fund(fund, start, end, fd, universe)

Install: ``pip install openbb openbb-equity openbb-yfinance`` into this
project's own virtualenv (not a Poetry extra — OpenBB's metapackage hard-
pulls ``openbb-devtools``, which needs ``pytest>=9``, head-on into this
project's own ``pytest ^7.4`` dev pin; a plain pip install sidesteps that
without forcing a project-wide pytest major bump for an optional client
nobody has to install). Needs Python <3.15 for now: ``openbb-yfinance``
depends on ``pywry``, which doesn't yet have a 3.15-compatible release.
Requires OpenBB >=5.0 specifically: the 4.x line is AGPL-3.0, a poor fit to
pull into an MIT project; 5.0 relicensed to Apache-2.0 and, as part of the
same rewrite, split `equity`/provider packages out of the base install.

What this gets you for free, no API key anywhere (provider="yfinance" /
"sec" / "nasdaq", all bundled by the three packages above):
- `get_prices`, `get_snapshot` — daily OHLCV and a live quote.
- `get_news` — Yahoo's live feed (via yfinance) ignores the requested date
  range server-side and always returns today's current headlines; this
  client re-filters the result against [start_date, end_date] itself, so
  a backtest gets an honest empty list for any past date rather than
  today's news mislabeled as history. In practice this makes `get_news`
  usable only for "what's out right now" (a live/paper fund), not for
  retrieving real historical news coverage in a backtest.
- `get_insider_trades` (provider="sec") — real SEC Form 4 filings read
  straight from EDGAR, with a genuine filing_date/transaction_date.
- `get_company_facts` — profile metadata. `cik`/`sic_*` are always None;
  Yahoo's profile doesn't carry them.
- `get_earnings` / `get_earnings_history` (provider="nasdaq", the default):
  nasdaq's `date` on each row is the real public earnings-release date —
  genuinely later than the fiscal period it reports on, confirmed live
  (e.g. a "Sep 2026" period announced 2026-11-02) — so `filing_date` here
  is real, not guessed, and `hedge_fund/signals/pead.py` gets to time its
  drift window off real information. The field set is thin (EPS + revenue,
  actual/estimated; no balance sheet or cash flow) and the history is
  shallow — expect roughly the last 4 quarters, not years back.
- `get_financial_metrics` (provider="nasdaq"): a real annual-only history
  (no quarterly) of margins and three liquidity ratios (current/quick/cash)
  plus return_on_equity — much narrower than Financial Datasets' full
  field set (no valuation multiples, leverage, turnover, growth, or
  per-share figures; all left None rather than guessed), but genuinely
  point-in-time: each row's `filing_date` is looked up from the earnings
  history above by matching fiscal period, so it is real whenever that
  period's earnings release was also fetched, and only falls back to the
  conservative `filing_lag_days` exclusion (see below) when it wasn't.

What is structurally degraded here, and why — read before backtesting:

- provider="yfinance" is refused outright for `get_financial_metrics`:
  Yahoo's `fundamental.metrics` returns only the CURRENT snapshot, never
  history, so it cannot answer "what was known as of this past date" at
  all — using it would silently leak today's numbers into a backtest.
- provider="fmp" is **not currently installable** alongside this stack:
  the latest `openbb-fmp` on PyPI (1.6.1) still pins the pre-5.0
  `openbb-core` (<2.0), while `openbb-equity`/`openbb-yfinance` need
  `openbb-core>=2.0.1` — installing it breaks the rest (confirmed live:
  it downgrades openbb-core and the other extensions stop importing).
  If that gap closes upstream, passing fundamentals_provider="fmp" still
  works here and gets a richer field set (valuation, leverage, per-share)
  via `equity.fundamental.metrics`/`ratios` — but even then, FMP only
  gives a fiscal *period end*, never a real public date, so filing_date
  stays None for that path and the conservative `filing_lag_days` exclusion
  (default 95 days — longer than any 10-K/10-Q's statutory deadline) is
  what keeps a backtest from leaking the future, same as before.
- `get_market_cap` is derived from `get_prices`' close on `end_date` (which
  *is* point-in-time) times the provider's *current* shares outstanding —
  an approximation: share counts drift slowly, but this will not track a
  secondary offering or a large buyback precisely as of a past date.
- `screen` / `screener_fields`: not implemented; both raise
  `NotImplementedError`. Financial Datasets' screener answers "which
  companies passed this filter as of a past date" from each company's
  filing history (see `hedge_fund/data/screener.py`); nothing in OpenBB,
  including yfinance's own screener, can answer that — only "right now".
  Implementing it would mean quietly running every backtest's screen on
  today's numbers, exactly the look-ahead the FD screener module refuses.
"""

from __future__ import annotations

import calendar
from datetime import date as _date
from datetime import datetime, timedelta, timezone
from typing import Any

from hedge_fund.data.models import (
    CompanyFacts,
    CompanyNews,
    Earnings,
    EarningsData,
    EarningsRecord,
    FinancialMetrics,
    InsiderTrade,
    Price,
    PriceSnapshot,
)
from hedge_fund.data.screener import OrderBy, ScreenerFields, ScreenFilter, ScreenRow

INSTALL_HINT = "OpenBB is not installed: pip install openbb openbb-equity openbb-yfinance"
DEFAULT_FILING_LAG_DAYS = 95
_INTERVAL_UNITS = {"minute": "m", "hour": "h"}


class OpenBBClient:
    """A `DataClient` backed by the OpenBB SDK. See the module docstring for
    which methods are free/complete and which are degraded by design.

    *obb* is injectable for tests; leave it None to lazily import the real
    `openbb` package on first use (so importing this module, or
    constructing a client that is never called, never pays OpenBB's own
    (substantial) import cost).
    """

    def __init__(
        self,
        *,
        price_provider: str = "yfinance",
        news_provider: str = "yfinance",
        insider_provider: str = "sec",
        fundamentals_provider: str = "nasdaq",
        filing_lag_days: int = DEFAULT_FILING_LAG_DAYS,
        obb: Any = None,
    ) -> None:
        if fundamentals_provider == "yfinance":
            raise ValueError("fundamentals_provider='yfinance' cannot honor point-in-time requests " "(it only exposes the current snapshot, never history); pass 'nasdaq' " "(the default — free, no key) or 'fmp' (needs OPENBB_FMP_API_KEY and its own " "package, which is not currently installable alongside openbb-equity/-yfinance; " "see the module docstring).")
        self._price_provider = price_provider
        self._news_provider = news_provider
        self._insider_provider = insider_provider
        self._fundamentals_provider = fundamentals_provider
        self._filing_lag_days = filing_lag_days
        self._obb = obb

    @property
    def _client(self) -> Any:
        if self._obb is None:
            try:
                from openbb import obb
            except ImportError as exc:
                raise ImportError(INSTALL_HINT) from exc
            self._obb = obb
        return self._obb

    # ------------------------------------------------------------------
    # Prices
    # ------------------------------------------------------------------

    def get_prices(
        self,
        ticker: str,
        start_date: str,
        end_date: str,
        interval: str = "day",
        interval_multiplier: int = 1,
    ) -> list[Price]:
        kwargs: dict = {}
        if interval == "day":
            pass
        elif interval in _INTERVAL_UNITS:
            # Yahoo's own intraday history is short (roughly 1-2 months for
            # minute/hour bars) — fine for a live/paper fund, not a deep
            # backtest. OpenBB surfaces whatever Yahoo refuses to serve as
            # an empty result, not an error.
            kwargs["interval"] = f"{interval_multiplier}{_INTERVAL_UNITS[interval]}"
        else:
            raise ValueError(f"OpenBBClient does not support interval={interval!r}; " "yfinance only serves 'day', 'minute', or 'hour' bars")
        rows = self._results(
            self._client.equity.price.historical,
            ticker,
            start_date=start_date,
            end_date=end_date,
            provider=self._price_provider,
            **kwargs,
        )
        return [
            Price(
                open=float(row.open),
                close=float(row.close),
                high=float(row.high),
                low=float(row.low),
                volume=int(row.volume or 0),
                time=_bar_time(row.date),
            )
            for row in rows
        ]

    def get_snapshot(self, ticker: str) -> PriceSnapshot | None:
        rows = self._results(self._client.equity.price.quote, ticker, provider=self._price_provider)
        if not rows:
            return None
        row = rows[0]
        price = getattr(row, "last_price", None)
        if price is None:
            return None
        prev_close = getattr(row, "prev_close", None)
        day_change = (price - prev_close) if prev_close else None
        day_change_percent = (day_change / prev_close) if day_change and prev_close else None
        return PriceSnapshot(
            ticker=ticker,
            price=float(price),
            # Not the server's trade timestamp (quote() doesn't carry one) —
            # this is "now", the moment the quote was fetched.
            time=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            day_change=day_change,
            day_change_percent=day_change_percent,
        )

    # ------------------------------------------------------------------
    # Financial Metrics — see the module docstring: degraded by design.
    # ------------------------------------------------------------------

    def get_financial_metrics(
        self,
        ticker: str,
        end_date: str,
        period: str = "ttm",
        limit: int = 10,
    ) -> list[FinancialMetrics]:
        if self._fundamentals_provider == "nasdaq":
            return self._nasdaq_financial_metrics(ticker, end_date, period, limit)
        return self._fmp_style_financial_metrics(ticker, end_date, period, limit)

    def _nasdaq_financial_metrics(self, ticker: str, end_date: str, period: str, limit: int) -> list[FinancialMetrics]:
        end = _date.fromisoformat(end_date)
        cutoff = end - timedelta(days=self._filing_lag_days)
        filing_dates = self._earnings_filing_dates(ticker)
        rows = [row for row in self._results(self._client.equity.fundamental.ratios, ticker, limit=max(limit * 4, 20), provider="nasdaq") if getattr(row, "period_ending", None) is not None]
        out: list[FinancialMetrics] = []
        for row in sorted(rows, key=lambda r: r.period_ending, reverse=True):
            period_end = row.period_ending
            filing_date = filing_dates.get((period_end.year, period_end.month))
            if filing_date is not None:
                if filing_date > end:
                    continue  # the real earnings release postdates end_date: genuinely not public yet
            elif period_end > cutoff:
                continue  # no matching earnings release found — fall back to the conservative lag
            out.append(
                FinancialMetrics(
                    ticker=ticker,
                    report_period=period_end.isoformat(),
                    period=getattr(row, "fiscal_period", None) or period,
                    currency=None,
                    filing_date=filing_date.isoformat() if filing_date else None,
                    filing_datetime=None,
                    gross_margin=getattr(row, "gross_profit_margin", None),
                    operating_margin=getattr(row, "operating_profit_margin", None),
                    net_margin=getattr(row, "net_profit_margin", None),
                    return_on_equity=getattr(row, "return_on_equity", None),
                    current_ratio=getattr(row, "current_ratio", None),
                    quick_ratio=getattr(row, "quick_ratio", None),
                    cash_ratio=getattr(row, "cash_ratio", None),
                    # nasdaq's free ratios feed doesn't cover valuation
                    # multiples, leverage, turnover, growth, or per-share
                    # figures — left None rather than guessed.
                )
            )
            if len(out) >= limit:
                break
        return out

    def _earnings_filing_dates(self, ticker: str) -> dict[tuple[int, int], _date]:
        """(fiscal year, fiscal month) -> the real public earnings-release
        date for that period, from nasdaq's historical_eps. Used to give
        get_financial_metrics a genuine filing_date by matching periods,
        since nasdaq's ratios endpoint has no filing date of its own."""
        lookup: dict[tuple[int, int], _date] = {}
        for row in self._results(self._client.equity.fundamental.historical_eps, ticker, limit=40, provider="nasdaq"):
            period_end = _parse_fiscal_label(getattr(row, "fiscal_period_ending", None))
            announced = getattr(row, "date", None)
            if period_end is not None and isinstance(announced, _date):
                lookup[(period_end.year, period_end.month)] = announced
        return lookup

    def _fmp_style_financial_metrics(self, ticker: str, end_date: str, period: str, limit: int) -> list[FinancialMetrics]:
        cutoff = _date.fromisoformat(end_date) - timedelta(days=self._filing_lag_days)
        # FMP's own default (ttm="only") returns a single current TTM blob —
        # the same problem as yfinance. ttm="exclude" asks for the real
        # per-period history instead; these two kwargs are FMP-specific, so
        # only sent when that's the provider in use.
        fmp_kwargs = {"ttm": "exclude", "period": "quarter" if period in ("ttm", "quarterly") else "annual"} if self._fundamentals_provider == "fmp" else {}
        request_limit = max(limit * 4, 20)
        metrics_rows = {
            row.period_ending: row
            for row in self._results(
                self._client.equity.fundamental.metrics,
                ticker,
                limit=request_limit,
                provider=self._fundamentals_provider,
                **fmp_kwargs,
            )
            if getattr(row, "period_ending", None) is not None
        }
        ratios_rows = {
            row.period_ending: row
            for row in self._results(
                self._client.equity.fundamental.ratios,
                ticker,
                limit=request_limit,
                provider=self._fundamentals_provider,
                **fmp_kwargs,
            )
            if getattr(row, "period_ending", None) is not None
        }
        out: list[FinancialMetrics] = []
        for period_end in sorted(set(metrics_rows) | set(ratios_rows), reverse=True):
            if period_end > cutoff:
                continue  # not safely public yet as of end_date (conservative filing lag)
            out.append(_to_financial_metrics(ticker, period_end, period, metrics_rows.get(period_end), ratios_rows.get(period_end)))
            if len(out) >= limit:
                break
        return out

    def get_market_cap(self, ticker: str, end_date: str) -> float | None:
        prices = self.get_prices(ticker, end_date, end_date)
        if not prices:
            return None
        rows = self._results(self._client.equity.profile, ticker, provider="yfinance")
        shares = getattr(rows[0], "shares_outstanding", None) if rows else None
        if shares is None:
            return None
        return prices[-1].close * shares

    # ------------------------------------------------------------------
    # News
    # ------------------------------------------------------------------

    def get_news(
        self,
        ticker: str,
        end_date: str,
        start_date: str | None = None,
        limit: int = 1000,
    ) -> list[CompanyNews]:
        rows = self._results(
            self._client.news.company,
            symbol=ticker,
            end_date=end_date,
            start_date=start_date,
            limit=limit,
            provider=self._news_provider,
        )
        # Yahoo's feed (via yfinance) ignores start_date/end_date server-side
        # and always hands back its current live headlines, dated today —
        # confirmed by requesting a 1990 window and getting today's news
        # back unfiltered. Re-filtering here is what keeps a backtest from
        # silently mistaking today's news for some past date's: it turns
        # that failure into an honest empty result instead.
        out = []
        for row in rows:
            date = _iso(getattr(row, "date", None))
            if date is None or date > end_date or (start_date is not None and date < start_date):
                continue
            out.append(
                CompanyNews(
                    ticker=ticker,
                    title=row.title,
                    source=row.source or self._news_provider,
                    date=date,
                    url=row.url,
                )
            )
        return out

    # ------------------------------------------------------------------
    # Insider Trades — real filing dates via SEC EDGAR (provider="sec")
    # ------------------------------------------------------------------

    def get_insider_trades(
        self,
        ticker: str,
        end_date: str,
        start_date: str | None = None,
        limit: int = 1000,
    ) -> list[InsiderTrade]:
        rows = self._results(
            self._client.equity.ownership.insider_trading,
            ticker,
            limit=limit,
            provider=self._insider_provider,
        )
        out = []
        for row in rows:
            filing_date = _iso(getattr(row, "filing_date", None))
            if filing_date is None or filing_date > end_date:
                continue
            if start_date is not None and filing_date < start_date:
                continue
            owned_after = getattr(row, "securities_owned", None)
            transacted = getattr(row, "securities_transacted", None)
            disposed = str(getattr(row, "acquisition_or_disposition", "")).lower().startswith("d")
            owned_before = None
            if owned_after is not None and transacted is not None:
                owned_before = owned_after + transacted if disposed else owned_after - transacted
            price = getattr(row, "transaction_price", None)
            out.append(
                InsiderTrade(
                    ticker=ticker,
                    name=getattr(row, "owner_name", None) or "",
                    filing_date=filing_date,
                    is_board_director=bool(getattr(row, "director", False)),
                    issuer=getattr(row, "company_name", None),
                    title=getattr(row, "owner_title", None),
                    transaction_date=_iso(getattr(row, "transaction_date", None)),
                    transaction_type="disposition" if disposed else "acquisition",
                    transaction_shares=transacted,
                    transaction_price_per_share=price,
                    transaction_value=(transacted * price) if transacted is not None and price is not None else None,
                    shares_owned_before_transaction=owned_before,
                    shares_owned_after_transaction=owned_after,
                    security_title=getattr(row, "security_type", None),
                )
            )
            if len(out) >= limit:
                break
        return out

    # ------------------------------------------------------------------
    # Company Facts
    # ------------------------------------------------------------------

    def get_company_facts(self, ticker: str) -> CompanyFacts | None:
        rows = self._results(self._client.equity.profile, ticker, provider="yfinance")
        if not rows:
            return None
        row = rows[0]
        city, state, country = (getattr(row, a, None) for a in ("hq_address_city", "hq_state", "hq_country"))
        location = ", ".join(part for part in (city, state, country) if part) or None
        return CompanyFacts(
            ticker=ticker,
            name=getattr(row, "name", None),
            sector=getattr(row, "sector", None),
            industry=getattr(row, "industry_category", None),
            exchange=getattr(row, "stock_exchange", None),
            location=location,
            # Yahoo's profile carries none of these:
            cik=None,
            category=None,
            sec_filings_url=None,
            sic_code=None,
            sic_industry=None,
            sic_sector=None,
        )

    # ------------------------------------------------------------------
    # Earnings — same point-in-time limits as get_financial_metrics
    # ------------------------------------------------------------------

    def get_earnings(self, ticker: str) -> Earnings | None:
        history = self.get_earnings_history(ticker, limit=1)
        if not history:
            return None
        record = history[0]
        return Earnings(
            ticker=ticker,
            report_period=record.report_period,
            fiscal_period=record.fiscal_period,
            currency=record.currency,
            quarterly=record.quarterly,
        )

    def get_earnings_history(self, ticker: str, limit: int = 12) -> list[EarningsRecord]:
        rows = self._results(
            self._client.equity.fundamental.historical_eps,
            ticker,
            limit=limit,
            provider=self._fundamentals_provider,
        )
        out = []
        for row in rows[:limit]:
            # nasdaq carries both: `fiscal_period_ending` (a "Sep 2026"
            # label for the period) and `date`, the real public release
            # date — genuinely later, confirmed live. Other providers
            # (fmp) have no such label; their `date` is only the fiscal
            # period end, not a real public date, so filing_date stays
            # unknown for those — see the module docstring.
            period_end = _parse_fiscal_label(getattr(row, "fiscal_period_ending", None))
            announced = _iso(getattr(row, "date", None))
            report_period = period_end.isoformat() if period_end is not None else announced
            filing_date = announced if period_end is not None else None
            if report_period is None:
                continue
            out.append(
                EarningsRecord(
                    ticker=ticker,
                    report_period=report_period,
                    source_type="eps",
                    filing_date=filing_date,
                    filing_datetime=None,
                    quarterly=EarningsData(
                        revenue=getattr(row, "revenue_actual", None),
                        estimated_revenue=getattr(row, "revenue_estimated", None),
                        earnings_per_share=getattr(row, "eps_actual", None),
                        estimated_earnings_per_share=getattr(row, "eps_estimated", None),
                    ),
                )
            )
        return out

    # ------------------------------------------------------------------
    # Screener — not implemented; see the module docstring.
    # ------------------------------------------------------------------

    def screen(
        self,
        as_of: str,
        filters: list[ScreenFilter],
        *,
        order_by: OrderBy | None = None,
        limit: int = 0,
    ) -> list[ScreenRow]:
        raise NotImplementedError("OpenBBClient has no point-in-time screener: no provider behind OpenBB " "(including yfinance's own screener) can answer 'which companies passed " "this filter as of a past date' — only 'right now'. Use FDClient for " "screen(), or filter a fixed universe yourself.")

    def screener_fields(self) -> ScreenerFields:
        raise NotImplementedError("OpenBBClient has no point-in-time screener; see screen().")

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _results(self, fn, *args, **kwargs) -> list:
        try:
            return fn(*args, **kwargs).results
        except Exception as exc:
            # OpenBB's own "nothing found" signal (unknown symbol, no rows
            # for the window, ...) — a data fact, not an infra failure, so
            # it means [] here rather than a crash. Everything else (auth,
            # network, rate limits, a provider validation error) still
            # propagates unchanged: fail loud stays fail loud.
            from openbb_core.provider.utils.errors import EmptyDataError

            if isinstance(exc, EmptyDataError) or isinstance(exc.__cause__, EmptyDataError):
                return []
            raise


def _bar_time(value: Any) -> str:
    if isinstance(value, datetime):
        moment = value if value.tzinfo else value.replace(tzinfo=timezone.utc)
        return moment.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
    # A daily bar's date, with no intraday time component to add.
    day = value.isoformat() if isinstance(value, _date) else str(value)
    return f"{day}T00:00:00Z"


def _parse_fiscal_label(label: Any) -> _date | None:
    """Nasdaq's historical_eps names a period like 'Sep 2026' — a fiscal
    month/year, not a date. Converts it to that month's last calendar day,
    so it compares against period_ending/report_period from other calls."""
    if not isinstance(label, str):
        return None
    try:
        parsed = datetime.strptime(label, "%b %Y")
    except ValueError:
        return None
    last_day = calendar.monthrange(parsed.year, parsed.month)[1]
    return _date(parsed.year, parsed.month, last_day)


def _iso(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, (_date, datetime)):
        return value.isoformat()
    return str(value)


def _to_financial_metrics(
    ticker: str,
    period_end: _date,
    period: str,
    metrics_row: Any,
    ratios_row: Any,
) -> FinancialMetrics:
    def m(name: str) -> float | None:
        return getattr(metrics_row, name, None) if metrics_row is not None else None

    def r(name: str) -> float | None:
        return getattr(ratios_row, name, None) if ratios_row is not None else None

    source = metrics_row if metrics_row is not None else ratios_row
    return FinancialMetrics(
        ticker=ticker,
        report_period=period_end.isoformat(),
        period=getattr(source, "fiscal_period", None) or period,
        currency=getattr(source, "currency", None),
        filing_date=None,
        filing_datetime=None,  # see module docstring
        market_cap=m("market_cap"),
        enterprise_value=m("enterprise_value"),
        price_to_earnings_ratio=r("price_to_earnings"),
        price_to_book_ratio=r("price_to_book"),
        price_to_sales_ratio=r("price_to_sales"),
        enterprise_value_to_ebitda_ratio=m("ev_to_ebitda"),
        enterprise_value_to_revenue_ratio=m("ev_to_sales"),
        free_cash_flow_yield=m("free_cash_flow_yield"),
        peg_ratio=r("price_to_earnings_growth"),
        gross_margin=r("gross_profit_margin"),
        operating_margin=r("operating_profit_margin"),
        net_margin=r("net_profit_margin"),
        return_on_equity=m("return_on_equity"),
        return_on_assets=m("return_on_assets"),
        return_on_invested_capital=m("return_on_invested_capital"),
        asset_turnover=r("asset_turnover"),
        inventory_turnover=r("inventory_turnover"),
        receivables_turnover=r("receivables_turnover"),
        days_sales_outstanding=m("days_of_sales_outstanding"),
        operating_cycle=m("operating_cycle"),
        current_ratio=r("current_ratio"),
        quick_ratio=r("quick_ratio"),
        cash_ratio=r("cash_ratio"),
        operating_cash_flow_ratio=r("operating_cash_flow_ratio"),
        debt_to_equity=r("debt_to_equity"),
        debt_to_assets=r("debt_to_assets"),
        interest_coverage=r("interest_coverage_ratio"),
        payout_ratio=r("dividend_payout_ratio"),
        earnings_per_share=r("net_income_per_share"),
        book_value_per_share=r("book_value_per_share"),
        free_cash_flow_per_share=r("free_cash_flow_per_share"),
        # Period-over-period growth needs separate */growth endpoints this
        # client does not call (scope); left None rather than guessed.
    )
