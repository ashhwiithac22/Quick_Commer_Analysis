# Quick Commerce Analytics - LLM QA Tool

This repository contains the interactive LLM-backed QA tool built for brand managers using Streamlit.

## Setup
1. Open a terminal to this directory.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the Streamlit application:
   ```bash
   streamlit run app.py
   ```

## Usage
The dashboard allows users to pick pre-defined vital business queries (e.g., Stockouts, Recovery Stories, Pricing Opportunities). It automatically fetches real subset data metrics from `EQREV_ML_Round_Dataset_Cleaned.csv` and uses a generated LLM logic (mimicked for instant response without API costs) to respond concisely.
