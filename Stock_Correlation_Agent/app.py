import streamlit as st

try:
    from crew import Crew
except ModuleNotFoundError as e:
    st.error(f"Required module not found: {e}. Please ensure all dependencies are installed.")
    st.stop()

st.title("AI Agents for Stock Prediction")
st.write("Ask about a stock (e.g., TSLA) and see the forecast for next week plus the 8-month outlook.")

ticker = st.text_input("Enter stock ticker (e.g., TSLA):", "TSLA")
if st.button("Analyze"):
    try:
        crew = Crew()
        data, short_forecast, long_forecast, analysis = crew.run(ticker)
        if data.empty:
            st.error("No data found for this ticker. Please try another symbol.")
        else:
            st.subheader("Historical Snapshot (last 30 closes)")
            historical = data['Close'].dropna().tail(30)
            st.dataframe(historical, use_container_width=True)
            sentiment = analysis.get("sentiment", {})
            if short_forecast is not None and not short_forecast.empty:
                sentiment_label = sentiment.get("label", "Short-Term")
                sentiment_tone = sentiment.get("tone", "Sentiment")
                st.subheader(f"{sentiment_label} {sentiment_tone} Analysis Score")
                if sentiment:
                    st.metric("Sentiment Score", sentiment.get("score", "N/A"), sentiment.get("label", ""))
                    st.caption(sentiment.get("description", ""))
                st.dataframe(short_forecast.to_frame(name="Next Week Forecast"), use_container_width=True)
            else:
                st.warning("Short-term forecast could not be generated.")
            recommendation = analysis.get("recommendation", {})
            if recommendation:
                st.subheader("Likely to Buy?")
                st.metric("Signal", recommendation.get("label", "-"), recommendation.get("score", ""))
                st.caption(recommendation.get("rationale", ""))
                if recommendation.get("long_term_change_pct"):
                    st.caption(f"8M projected change: {recommendation['long_term_change_pct']}")
            student_notes = analysis.get("student_notes", [])
            if student_notes:
                st.subheader("Student Insights")
                for note in student_notes:
                    st.write(f"- {note}")
            st.subheader("LLM Summary")
            st.write(analysis.get("narrative", "No narrative generated."))
            highlights = analysis.get("highlights", [])
            if highlights:
                st.markdown("**Highlights**")
                for point in highlights:
                    st.write(f"- {point}")
            metrics = analysis.get("metrics", {})
            if metrics:
                st.markdown("**Key Metrics**")
                metric_items = list(metrics.items())
                cols = st.columns(min(3, len(metric_items)))
                for idx, (label, value) in enumerate(metric_items):
                    cols[idx % len(cols)].metric(label, value)
    except ModuleNotFoundError as e:
        st.error(f"Required module not found: {e}. Please ensure 'statsmodels' and other dependencies are installed.")
    except Exception as e:
        st.error(f"Error: {e}")
