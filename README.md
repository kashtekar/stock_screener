# Stock Screener

A Streamlit-based stock screening app for US and Indian markets.

## Overview

This project downloads historical stock data, applies technical indicators (Bollinger Bands and RSI), and ranks sectors based on the proportion of screened stocks that meet the configured criteria.

## Usage

1. Install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2. Run the Streamlit app:

```bash
streamlit run streamlit_screener.py
```

3. Open the local URL shown by Streamlit in your browser.

## Files

- `streamlit_screener.py` - main Streamlit app
- `requirements.txt` - Python dependencies
- `output/` - local output folder created by the app

## Notes

- The app supports both US and India markets.
- The sector ranking is based on the percentage of screened stocks passing the selected criteria.
- `output/` is used by the app and should not be committed.

## Author and Maintainer

- **Creator:** Kanhaiya Ashtekar
- **Maintainer:** Kanhaiya Ashtekar
