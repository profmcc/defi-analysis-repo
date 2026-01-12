# ShapeShift Transaction Identification - Quick Reference

## Summary

Created scripts to identify ShapeShift transactions on NEAR Intents by detecting deposits TO the ShapeShift account.

## Account Information

- **ShapeShift Account**: `f471d0b0f90593d85125f38aaf5458748d6f23fd5b437b844d293d8e87557070`
- **Contract**: `intents.near`
- **Network**: NEAR Mainnet

## Scripts

### 1. identify-shapeshift-transactions.js

Identifies ShapeShift transactions by querying deposits TO the account.

**Usage:**
```bash
npm run identify-shapeshift
# or
node scripts/identify-shapeshift-transactions.js [options]
```

**Options:**
- `--from-date YYYY-MM-DD` - Start date (default: 30 days ago)
- `--to-date YYYY-MM-DD` - End date (default: today)
- `--output [table|json|csv]` - Output format

**Example:**
```bash
node scripts/identify-shapeshift-transactions.js --from-date 2025-11-01 --output json
```

### 2. query-intents-events.js

Queries intents.near contract for executed intents.

**Usage:**
```bash
npm run query-intents
# or
node scripts/query-intents-events.js
```

### 3. export-shapeshift-csv.js

Exports ShapeShift transactions to CSV for integration with analysis pipeline.

**Usage:**
```bash
node scripts/export-shapeshift-csv.js [--from-date YYYY-MM-DD] [--to-date YYYY-MM-DD]
```

**Output:** `shapeshift_near_intents_YYYYMMDD_HHMMSS.csv`

## Current Status

✅ **Working:**
- Queries NEAR Blocks API successfully
- Identifies 11 transactions to ShapeShift account
- Extracts NEAR transfer amounts
- Exports to CSV format

⚠️ **Needs Improvement:**
- Token transfer detection (ft_transfer) - need to parse args properly
- Intent execution matching - need to link deposits with swaps
- From address extraction - some showing as UNKNOWN
- Token contract identification for fungible tokens

## Transaction Types Identified

1. **NEAR Transfers** (8 transactions)
   - Direct NEAR deposits to account
   - Amounts in yoctoNEAR (divide by 1e24 for NEAR)

2. **Direct Deposits** (3 transactions)
   - Account operations (ADD_KEY, etc.)
   - No token amounts

3. **Token Transfers** (0 found so far)
   - Need to identify ft_transfer calls
   - Parse receiver_id from args

4. **Intent Executions** (0 found so far)
   - Need to query transactions FROM account TO intents.near

## Next Steps

1. **Improve Token Detection:**
   - Parse ft_transfer args from base64
   - Identify token contracts from receiver_id
   - Map to token symbols

2. **Match Intent Executions:**
   - Query transactions from ShapeShift account
   - Find execute_intents calls
   - Link deposits with intent executions

3. **Integration:**
   - Add CSV loader to combined_swappers_combiner.ipynb
   - Standardize format to match other platforms
   - Include in trends dashboard

## Manual Verification

- **NEAR Explorer**: https://explorer.near.org/accounts/f471d0b0f90593d85125f38aaf5458748d6f23fd5b437b844d293d8e87557070
- **NEAR Blocks**: https://nearblocks.io/address/f471d0b0f90593d85125f38aaf5458748d6f23fd5b437b844d293d8e87557070
