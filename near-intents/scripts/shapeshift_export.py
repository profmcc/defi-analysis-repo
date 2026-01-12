#!/usr/bin/env python3
"""
ShapeShift NEAR Intents Data Export

Automated script to fetch ShapeShift transaction data from Flipside.

Usage:
    export FLIPSIDE_API_KEY="your_key_here"
    python shapeshift_export.py

Options (via environment variables):
    FLIPSIDE_API_KEY  - Required. Get from https://flipsidecrypto.xyz/
    OUTPUT_DIR        - Output directory (default: current directory)
    LOOKBACK_DAYS     - Days of history to fetch (default: 0 = all time)
    OUTPUT_FORMAT     - csv or json (default: csv)

Cron example (daily at midnight UTC):
    0 0 * * * cd /path/to/script && python shapeshift_export.py >> export.log 2>&1
"""

import os
import sys
import json
from datetime import datetime, timedelta

try:
    from flipside import Flipside
    import pandas as pd
except ImportError:
    print("ERROR: Required packages not installed.")
    print("Run: pip install flipside pandas")
    sys.exit(1)


# ============================================================================
# Configuration
# ============================================================================

API_KEY = os.environ.get("FLIPSIDE_API_KEY")
OUTPUT_DIR = os.environ.get("OUTPUT_DIR", ".")
LOOKBACK_DAYS = int(os.environ.get("LOOKBACK_DAYS", 0))  # 0 = all time
OUTPUT_FORMAT = os.environ.get("OUTPUT_FORMAT", "csv").lower()

# ShapeShift identifiers
SHAPESHIFT_REFERRAL = "1click-shapeshift"
SHAPESHIFT_FEE_ACCOUNT = "f471d0b0f90593d85125f38aaf5458748d6f23fd5b437b844d293d8e87557070"


# ============================================================================
# Query Templates
# ============================================================================

FULL_EXPORT_QUERY = """
SELECT 
    BLOCK_TIMESTAMP,
    BLOCK_ID,
    TX_HASH,
    RECEIPT_ID,
    RECEIVER_ID,
    PREDECESSOR_ID,
    LOG_EVENT,
    TOKEN_ID,
    SYMBOL,
    AMOUNT_ADJ,
    AMOUNT_USD,
    OWNER_ID,
    OLD_OWNER_ID,
    NEW_OWNER_ID,
    AMOUNT_RAW,
    BLOCKCHAIN,
    CONTRACT_ADDRESS,
    IS_NATIVE,
    PRICE,
    DECIMALS,
    GAS_BURNT,
    MEMO,
    REFERRAL,
    FEE_TOKEN,
    FEE_AMOUNT_ADJ,
    FEE_AMOUNT_USD,
    DIP4_VERSION,
    LOG_INDEX,
    LOG_EVENT_INDEX,
    AMOUNT_INDEX,
    RECEIPT_SUCCEEDED,
    TOKEN_IS_VERIFIED
FROM near.intents.ez_transactions
WHERE referral = '1click-shapeshift'
  AND receipt_succeeded = TRUE
  {date_filter}
ORDER BY block_timestamp DESC
"""

SUMMARY_QUERY = """
SELECT 
    COUNT(*) as total_transactions,
    COUNT(DISTINCT tx_hash) as unique_tx_hashes,
    COUNT(DISTINCT new_owner_id) as unique_recipients,
    SUM(amount_usd) as total_volume_usd,
    AVG(amount_usd) as avg_tx_size_usd,
    SUM(fee_amount_usd) as total_fees_usd,
    MIN(block_timestamp) as first_transaction,
    MAX(block_timestamp) as last_transaction
FROM near.intents.ez_transactions
WHERE referral = '1click-shapeshift'
  AND receipt_succeeded = TRUE
  {date_filter}
"""

VOLUME_BY_TOKEN_QUERY = """
SELECT 
    symbol,
    COUNT(*) as transaction_count,
    SUM(amount_usd) as volume_usd,
    AVG(amount_usd) as avg_tx_size_usd,
    SUM(fee_amount_usd) as fees_usd
FROM near.intents.ez_transactions
WHERE referral = '1click-shapeshift'
  AND receipt_succeeded = TRUE
  {date_filter}
GROUP BY symbol
ORDER BY volume_usd DESC
"""


# ============================================================================
# Helper Functions
# ============================================================================

def get_date_filter(lookback_days: int) -> str:
    """Generate SQL date filter based on lookback period."""
    if lookback_days <= 0:
        return ""  # All time
    
    start_date = (datetime.utcnow() - timedelta(days=lookback_days)).strftime("%Y-%m-%d")
    return f"AND block_timestamp >= '{start_date}'"


def run_query(flipside: Flipside, query: str, max_retries: int = 3) -> pd.DataFrame:
    """Execute a Flipside query with retry logic."""
    for attempt in range(max_retries):
        try:
            result = flipside.query(query, page_size=10000)
            
            if result.error:
                raise Exception(f"Query error: {result.error}")
            
            # Get all records (handles pagination)
            all_records = list(result.records) if result.records else []
            
            return pd.DataFrame(all_records)
            
        except Exception as e:
            if attempt < max_retries - 1:
                print(f"  Attempt {attempt + 1} failed: {e}. Retrying...")
                continue
            raise


def print_summary(df: pd.DataFrame):
    """Print summary statistics."""
    print("\n" + "=" * 60)
    print("SHAPESHIFT NEAR INTENTS SUMMARY")
    print("=" * 60)
    print(f"Total records:      {len(df):,}")
    print(f"Total volume (USD): ${df['amount_usd'].sum():,.2f}")
    print(f"Total fees (USD):   ${df['fee_amount_usd'].sum():,.4f}")
    print(f"Unique tx hashes:   {df['tx_hash'].nunique():,}")
    print(f"Unique recipients:  {df['new_owner_id'].nunique():,}")
    
    if len(df) > 0:
        print(f"Date range:         {df['block_timestamp'].min()} to {df['block_timestamp'].max()}")
        
        print("\nTop tokens by volume:")
        token_volume = df.groupby('symbol')['amount_usd'].sum().sort_values(ascending=False).head(5)
        for symbol, volume in token_volume.items():
            print(f"  {symbol:10s} ${volume:,.2f}")
    
    print("=" * 60 + "\n")


# ============================================================================
# Main Function
# ============================================================================

def main():
    """Main execution function."""
    
    # Validate API key
    if not API_KEY:
        print("ERROR: FLIPSIDE_API_KEY environment variable not set")
        print("\nTo get a free API key:")
        print("  1. Go to https://flipsidecrypto.xyz/")
        print("  2. Create an account")
        print("  3. Generate an API key from your dashboard")
        print("\nThen run:")
        print("  export FLIPSIDE_API_KEY='your_key_here'")
        print("  python shapeshift_export.py")
        sys.exit(1)
    
    # Create output directory if needed
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Initialize Flipside client
    print(f"[{datetime.utcnow().isoformat()}] Starting ShapeShift NEAR Intents export...")
    print(f"  Lookback: {'All time' if LOOKBACK_DAYS <= 0 else f'{LOOKBACK_DAYS} days'}")
    print(f"  Output directory: {OUTPUT_DIR}")
    print(f"  Output format: {OUTPUT_FORMAT}")
    
    flipside = Flipside(API_KEY, "https://api-v2.flipsidecrypto.xyz")
    
    # Build date filter
    date_filter = get_date_filter(LOOKBACK_DAYS)
    
    # Execute main query
    print("\nFetching transactions...")
    query = FULL_EXPORT_QUERY.format(date_filter=date_filter)
    df = run_query(flipside, query)
    
    if len(df) == 0:
        print("WARNING: No records returned. Check your date range or API key.")
        sys.exit(0)
    
    # Print summary
    print_summary(df)
    
    # Generate output filename
    timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    
    if OUTPUT_FORMAT == "json":
        output_file = os.path.join(OUTPUT_DIR, f"shapeshift_near_intents_{timestamp}.json")
        df.to_json(output_file, orient="records", indent=2, date_format="iso")
    else:
        output_file = os.path.join(OUTPUT_DIR, f"shapeshift_near_intents_{timestamp}.csv")
        df.to_csv(output_file, index=False)
    
    print(f"Data exported to: {output_file}")
    print(f"File size: {os.path.getsize(output_file) / 1024:.1f} KB")
    print(f"\n[{datetime.utcnow().isoformat()}] Export complete.")
    
    return df


# ============================================================================
# Entry Point
# ============================================================================

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nExport cancelled by user.")
        sys.exit(1)
    except Exception as e:
        print(f"\nERROR: {e}")
        sys.exit(1)
