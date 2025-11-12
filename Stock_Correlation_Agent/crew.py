from agents import DataFetcher, Forecaster, Analyst

class Crew:
    def __init__(self):
        self.fetcher = DataFetcher()
        self.forecaster = Forecaster()
        self.analyst = Analyst()

    def run(self, ticker: str):
        data = self.fetcher.fetch(ticker)
        forecasts = self.forecaster.forecast(data)
        short_forecast = forecasts.get("short")
        long_forecast = forecasts.get("long")
        last_close = None
        if not data.empty and 'Close' in data.columns:
            close_series = data['Close'].dropna()
            if not close_series.empty:
                last_close = float(close_series.iloc[-1])
        analysis = self.analyst.explain(ticker, short_forecast, long_forecast, last_close)
        return data, short_forecast, long_forecast, analysis
