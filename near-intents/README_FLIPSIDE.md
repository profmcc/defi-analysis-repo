# Flipside Integration for NEAR Intents

This directory contains scripts and notebooks for directly querying Flipside Crypto to get ShapeShift NEAR Intents transaction data.

## Quick Start

### 1. Get Flipside API Key

1. Go to https://flipsidecrypto.xyz/
2. Create a free account
3. Generate an API key from your dashboard

### 2. Set Environment Variable

```bash
export FLIPSIDE_API_KEY="your_api_key_here"
```

### 3. Run the Export Script

```bash
cd near-intents/scripts
python3 shapeshift_export.py
```

The script will:
- Query Flipside for all ShapeShift NEAR Intents transactions
- Export to CSV with timestamped filename
- Print summary statistics

## Files

### `scripts/shapeshift_export.py`
Standalone Python script for automated data export.

**Usage:**
```bash
# Basic usage
export FLIPSIDE_API_KEY="your_key"
python3 scripts/shapeshift_export.py

# Custom output directory
export FLIPSIDE_API_KEY="your_key"
export OUTPUT_DIR="/path/to/output"
python3 scripts/shapeshift_export.py

# Last 30 days only
export FLIPSIDE_API_KEY="your_key"
export LOOKBACK_DAYS=30
python3 scripts/shapeshift_export.py

# JSON output
export FLIPSIDE_API_KEY="your_key"
export OUTPUT_FORMAT=json
python3 scripts/shapeshift_export.py
```

**Environment Variables:**
- `FLIPSIDE_API_KEY` (required) - Your Flipside API key
- `OUTPUT_DIR` (optional) - Output directory (default: current directory)
- `LOOKBACK_DAYS` (optional) - Days of history (default: 0 = all time)
- `OUTPUT_FORMAT` (optional) - csv or json (default: csv)

### `shapeshift_near_intents_query.ipynb`
Jupyter notebook with multiple query methods:
1. **Flipside SDK** (recommended) - Easy, pre-indexed data
2. **Flipside REST API** - No pip install needed
3. **Direct NEAR RPC** - Fully decentralized
4. **NEAR Lake S3** - Complete historical archive

## Automation

### Cron Job (Daily Export)

Add to crontab:
```bash
# Daily at midnight UTC
0 0 * * * cd /path/to/defi-analysis-repo/near-intents/scripts && export FLIPSIDE_API_KEY="your_key" && python3 shapeshift_export.py >> export.log 2>&1
```

### GitHub Actions

You can set up a GitHub Action to run this automatically:

```yaml
name: Export NEAR Intents Data

on:
  schedule:
    - cron: '0 0 * * *'  # Daily at midnight UTC
  workflow_dispatch:

jobs:
  export:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v2
      - uses: actions/setup-python@v2
        with:
          python-version: '3.9'
      - run: pip install flipside pandas
      - run: |
          cd near-intents/scripts
          export FLIPSIDE_API_KEY="${{ secrets.FLIPSIDE_API_KEY }}"
          export OUTPUT_DIR="${{ github.workspace }}/data"
          python3 shapeshift_export.py
      - uses: actions/upload-artifact@v2
        with:
          name: near-intents-data
          path: data/shapeshift_near_intents_*.csv
```

## Query Details

The script queries the `near.intents.ez_transactions` table with:
- `referral = '1click-shapeshift'` - Filters for ShapeShift transactions
- `receipt_succeeded = TRUE` - Only successful transactions

**Key Fields:**
- `BLOCK_TIMESTAMP` - Transaction timestamp
- `TX_HASH` - Transaction hash
- `SYMBOL` - Token symbol (BTC, USDC, etc.)
- `AMOUNT_ADJ` - Adjusted amount (human-readable)
- `AMOUNT_USD` - USD value
- `OLD_OWNER_ID` - Sender account
- `NEW_OWNER_ID` - Receiver account
- `FEE_AMOUNT_USD` - Fee in USD
- `REFERRAL` - Should be '1click-shapeshift'

## Integration with Combiner

The exported CSV files are automatically picked up by `combined_swappers_combiner.ipynb` when placed in:
- `~/Downloads/`
- `~/Documents/`
- `~/Desktop/`
- `./data/`
- `./near-intents/`

The combiner will:
1. Detect Flipside format (has `BLOCK_TIMESTAMP`, `SYMBOL`, `OLD_OWNER_ID`, `NEW_OWNER_ID`)
2. Group transactions by `TX_HASH`
3. Identify deposits (ShapeShift in `NEW_OWNER_ID`) and withdrawals (ShapeShift in `OLD_OWNER_ID`)
4. Standardize to match other platform data

## Dependencies

```bash
pip install flipside pandas
```

Or add to `requirements.txt`:
```
flipside>=2.0.0
pandas>=1.5.0
```

## Troubleshooting

### API Key Issues
- Make sure `FLIPSIDE_API_KEY` is set correctly
- Check that your API key is active at https://flipsidecrypto.xyz/
- Free tier includes 100K query credits/month

### Query Timeouts
- Large date ranges may timeout
- Use `LOOKBACK_DAYS` to limit the query window
- The script handles pagination automatically

### No Results
- Check that `referral = '1click-shapeshift'` is correct
- Verify date range if using `LOOKBACK_DAYS`
- Check Flipside dashboard for query status

## Next Steps

1. Set up automated daily export (cron or GitHub Actions)
2. The combiner notebook will automatically include new CSV files
3. Run the full pipeline to update master CSV with latest NEAR Intents data
