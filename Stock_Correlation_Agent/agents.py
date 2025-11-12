from typing import Optional, Dict

import pandas as pd
from pandas.tseries.frequencies import to_offset
from statsmodels.tsa.arima.model import ARIMA
import yfinance as yf

try:
    from prophet import Prophet
except ModuleNotFoundError:  # pragma: no cover - optional dependency
    Prophet = None

class DataFetcher:
    def fetch(self, ticker: str, period: str = "10y", interval: str = "1d"):
        data = yf.download(ticker, period=period, interval=interval)
        return data

class Forecaster:
    def forecast(self, data: pd.DataFrame, short_steps: int = 5, long_months: int = 8):
        close_prices = data['Close'].dropna()
        if close_prices.empty:
            empty = pd.Series([], dtype=float)
            return {"short": empty, "long": empty}

        last_timestamp = pd.to_datetime(close_prices.index[-1])

        short_series = self._arima_short_forecast(close_prices, last_timestamp, short_steps)
        long_series = self._prophet_long_forecast(close_prices, long_months)

        if long_series is None or long_series.empty:
            fallback_steps = max(short_steps, int(long_months * 21))
            long_series = self._arima_extended_forecast(close_prices, last_timestamp, fallback_steps)

        if long_series is None or long_series.empty:
            long_series = self._baseline_projection(close_prices, last_timestamp, long_months)

        long_series = long_series.dropna()

        return {"short": short_series, "long": long_series}

    def _arima_short_forecast(self, close_prices: pd.Series, last_timestamp: pd.Timestamp, short_steps: int):
        model = ARIMA(close_prices, order=(5, 1, 0))
        model_fit = model.fit()
        short_values = model_fit.forecast(steps=short_steps)
        return self._make_series(short_values, last_timestamp, "B")

    def _arima_extended_forecast(self, close_prices: pd.Series, last_timestamp: pd.Timestamp, steps: int):
        model = ARIMA(close_prices, order=(5, 1, 0))
        model_fit = model.fit()
        values = model_fit.forecast(steps=steps)
        return self._make_series(values, last_timestamp, "B")

    def _prophet_long_forecast(self, close_prices: pd.Series, long_months: int):
        if Prophet is None:
            return pd.Series([], dtype=float)

        df = close_prices.reset_index()
        df.columns = ["ds", "y"]
        df["ds"] = pd.to_datetime(df["ds"])

        model = Prophet(daily_seasonality=True, weekly_seasonality=True, yearly_seasonality=True)
        try:
            model.fit(df)
        except Exception:
            return pd.Series([], dtype=float)

        periods = max(120, int(long_months * 30))
        future = model.make_future_dataframe(periods=periods, freq="D")
        forecast_df = model.predict(future)

        last_timestamp = df["ds"].iloc[-1]
        future_forecast = forecast_df[forecast_df["ds"] > last_timestamp]
        if future_forecast.empty:
            return pd.Series([], dtype=float)

        # Keep only the requested horizon
        horizon_end = last_timestamp + pd.DateOffset(months=long_months)
        future_forecast = future_forecast[future_forecast["ds"] <= horizon_end]
        if future_forecast.empty:
            return pd.Series([], dtype=float)

        series = future_forecast.set_index("ds")["yhat"]
        return series.dropna()

    @staticmethod
    def _make_series(values, last_timestamp: pd.Timestamp, freq: str):
        offset = to_offset(freq)
        start = last_timestamp + offset
        index = pd.date_range(start=start, periods=len(values), freq=freq)
        return pd.Series(values, index=index, name="forecast")

    def _baseline_projection(self, close_prices: pd.Series, last_timestamp: pd.Timestamp, long_months: int):
        last_price = float(close_prices.iloc[-1])
        horizon_days = max(60, int(long_months * 21))
        recent_changes = close_prices.diff().dropna().tail(20)
        daily_slope = recent_changes.mean() if not recent_changes.empty else 0.0
        values = [last_price + daily_slope * (idx + 1) for idx in range(horizon_days)]
        return self._make_series(values, last_timestamp, "B")

class Analyst:
    def explain(
        self,
        ticker: str,
        short_forecast: pd.Series,
        long_forecast: Optional[pd.Series] = None,
        last_close: Optional[float] = None
    ) -> Dict[str, object]:
        if short_forecast is None or short_forecast.empty:
            return {
                "narrative": f"I couldn't generate a forecast narrative for {ticker} with the current data.",
                "highlights": [],
                "metrics": {},
                "recommendation": {}
            }

        long_forecast = long_forecast if long_forecast is not None and not long_forecast.empty else short_forecast

        def _fmt_index(value):
            if value is None or (isinstance(value, pd.Timestamp) and pd.isna(value)) or pd.isna(value):
                return "N/A"
            if hasattr(value, "strftime"):
                return value.strftime("%a, %b %d")
            try:
                ts = pd.to_datetime(value)
                if pd.isna(ts):
                    return "N/A"
                return ts.strftime("%a, %b %d")
            except Exception:
                return str(value)

        last_close = float(last_close) if last_close is not None else float(short_forecast.iloc[0])
        projected_end = float(short_forecast.iloc[-1])
        expected_change = projected_end - last_close
        expected_change_pct = (expected_change / last_close) * 100 if last_close else 0

        daily_changes = short_forecast.diff().dropna()
        avg_daily_change = daily_changes.mean() if not daily_changes.empty else 0
        avg_daily_change_pct = (avg_daily_change / last_close) * 100 if last_close else 0
        volatility_pct = (short_forecast.std() / last_close) * 100 if last_close else 0

        long_end = float(long_forecast.iloc[-1])
        long_change = long_end - last_close
        long_change_pct = (long_change / last_close) * 100 if last_close else 0

        trend_descriptor = "bullish" if expected_change_pct > 1.5 else "bearish" if expected_change_pct < -1.5 else "neutral"
        direction = "gain" if expected_change >= 0 else "lose"
        period = len(short_forecast)
        end_date = _fmt_index(short_forecast.index[-1])

        narrative = (
            f"My read on {ticker} over the next {period} sessions is {trend_descriptor}. "
            f"I expect the price to {direction} about {abs(expected_change_pct):.2f}% "
            f"from ${last_close:.2f} to roughly ${projected_end:.2f} by {end_date}. "
            f"Average daily drift is {avg_daily_change_pct:+.2f}% with an implied volatility near {volatility_pct:.2f}%. "
            f"The 8-month projection targets ${long_end:.2f}, a {long_change_pct:+.2f}% move from today."
        )

        peak_date = _fmt_index(short_forecast.idxmax())
        trough_date = _fmt_index(short_forecast.idxmin())
        peak_price = short_forecast.max()
        trough_price = short_forecast.min()

        if not daily_changes.empty:
            biggest_jump_date = _fmt_index(daily_changes.idxmax())
            biggest_jump_pct = (daily_changes.max() / last_close) * 100 if last_close else daily_changes.max()
            biggest_drop_date = _fmt_index(daily_changes.idxmin())
            biggest_drop_pct = (daily_changes.min() / last_close) * 100 if last_close else daily_changes.min()
        else:
            biggest_jump_date = biggest_drop_date = "N/A"
            biggest_jump_pct = biggest_drop_pct = 0

        highlights = [
            f"Peak forecast hits ${peak_price:.2f} on {peak_date}.",
            f"Trough forecast dips to ${trough_price:.2f} on {trough_date}.",
            f"Largest daily upswing of {biggest_jump_pct:+.2f}% expected on {biggest_jump_date}.",
            f"Largest daily pullback of {biggest_drop_pct:+.2f}% expected on {biggest_drop_date}."
        ]

        sentiment_score_raw = max(-1.0, min(1.0, expected_change_pct / 5))
        sentiment_score_pct = sentiment_score_raw * 100
        if sentiment_score_raw <= -0.25:
            sentiment_label = "Down Trend"
            sentiment_tone = "Negative Sentiment"
            sentiment_desc = "Short-term momentum is decisively lower and selling pressure dominates."
        elif sentiment_score_raw >= 0.25:
            sentiment_label = "Up Trend"
            sentiment_tone = "Positive Sentiment"
            sentiment_desc = "Short-term momentum is constructive with buying demand in control."
        else:
            sentiment_label = "Sideways"
            sentiment_tone = "Neutral Sentiment"
            sentiment_desc = "Short-term signals are range-bound without a defined direction."

        sentiment = {
            "label": sentiment_label,
            "tone": sentiment_tone,
            "score": f"{sentiment_score_pct:+.0f}%",
            "description": sentiment_desc
        }

        raw_buy_score = (0.6 * (long_change_pct / 10)) + (0.4 * (expected_change_pct / 5))
        buy_score = max(0.0, min(1.0, raw_buy_score / 2 + 0.5))  # normalize around neutral

        if buy_score >= 0.65:
            recommendation_label = "Likely Buy"
            rationale = "8-month momentum and near-term drift both point upward."
        elif buy_score >= 0.45:
            recommendation_label = "Neutral Hold"
            rationale = "Signals are mixed; waiting for confirmation may be prudent."
        else:
            recommendation_label = "High Risk Sell"
            rationale = "Projected path trends lower across most horizons."

        recommendation = {
            "label": recommendation_label,
            "score": f"{buy_score * 100:.0f}%",
            "rationale": rationale,
            "long_term_change_pct": f"{long_change_pct:+.2f}%"
        }

        metrics = {
            "Last Close": f"${last_close:.2f}",
            "Projected End": f"${projected_end:.2f}",
            "Δ Price": f"{expected_change:+.2f}",
            "Δ %": f"{expected_change_pct:+.2f}%",
            "Avg Daily %": f"{avg_daily_change_pct:+.2f}%",
            "Volatility %": f"{volatility_pct:.2f}%",
            "8M Target": f"${long_end:.2f}",
            "8M Δ %": f"{long_change_pct:+.2f}%"
        }

        student_notes = []
        if abs(expected_change_pct) >= 1:
            direction_text = "upside momentum" if expected_change_pct > 0 else "downside momentum"
            student_notes.append(f"Short-term model signals {direction_text} of {expected_change_pct:+.2f}%, useful for practicing momentum case studies.")
        else:
            student_notes.append("Short-term drift is muted; treat this as a consolidation example when studying range setups.")

        if volatility_pct >= 2:
            student_notes.append(f"Volatility sits near {volatility_pct:.2f}%, so risk management exercises should emphasize tighter position sizing.")
        else:
            student_notes.append(f"Volatility is calm ({volatility_pct:.2f}%), a good sandbox for experimenting with swing forecasts.")

        student_notes.append(f"Compare the 8-month target ${long_end:.2f} to the last close ${last_close:.2f} to illustrate compounding effects over multiple school terms.")
        student_notes.append("Record the peak/trough dates in a study journal to observe how forecasts align with real market catalysts.")

        return {
            "narrative": narrative,
            "highlights": highlights,
            "metrics": metrics,
            "recommendation": recommendation,
            "sentiment": sentiment,
            "student_notes": student_notes
        }
