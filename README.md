# AI-Powered Student Performance Analytics (PS2)

Interactive Python web dashboard built with **Streamlit**, **pandas**, **NumPy**, **Plotly**, and optional **LLM API** integration (Gemini / OpenAI) for Workshop Problem Statement **PS2**.

## Project Structure

- `app.py` — Main Streamlit website (KPIs, 5 tabs, interactive filters, CSV upload/download)
- `src/data_generator.py` — Generates synthetic student marks & attendance DataFrames and validates uploaded CSVs
- `src/analytics.py` — Mathematical engine: Mean, Variance, Pearson Correlation, Simple Linear Trend (OLS), and At-Risk Indicator rules
- `src/charts.py` — Plotly visualizations (subject-wise bar + box plots, correlation scatter & heatmap, trendlines, and risk quadrant)
- `src/ai_summary.py` — Structured JSON performance summaries (uses Gemini/OpenAI API if a key is provided, or the built-in structured engine offline)

## How to Run Locally

```powershell
.venv\Scripts\streamlit.exe run app.py
```

Then open the URL printed in the terminal (typically `http://localhost:8501`).
