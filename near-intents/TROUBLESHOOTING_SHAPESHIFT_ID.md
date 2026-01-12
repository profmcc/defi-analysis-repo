# Troubleshooting ShapeShift Transaction Identification

## Current Status

✅ **Scripts Created:**
- `identify-shapeshift-transactions.js` - Identifies ShapeShift transactions
- `query-intents-events.js` - Queries intents.near contract events
- `export-shapeshift-csv.js` - Exports transactions to CSV

✅ **Working:**
- Successfully queries NEAR Blocks API
- Identifies 11 transactions to the ShapeShift account
- Exports to CSV format

⚠️ **Needs Improvement:**
- Token amount extraction from TRANSFER actions
- Token contract identification for fungible token transfers
- Matching deposits with intent executions

## Transaction Identification Strategy

### Method 1: Deposits TO Account (Current Implementation)

**Pattern:** Transactions where tokens are deposited TO `f471d0b0f90593d85125f38aaf5458748d6f23fd5b437b844d293d8e87557070`

**How it works:**
1. Query NEAR Blocks API for account transactions
2. Filter transactions where `receiver_id === SHAPESHIFT_ACCOUNT`
3. Check actions for:
   - `TRANSFER` actions (NEAR native transfers)
   - `ft_transfer` / `ft_transfer_call` (fungible token transfers)
   - `execute_intents` (intent executions)

**Current Results:**
- Found 11 transactions
- Most are NEAR transfers (account funding)
- Need to identify token transfers specifically

### Method 2: Intent Executions (To Be Enhanced)

**Pattern:** Transactions FROM account TO `intents.near` with `execute_intents` method

**How it works:**
1. Query transactions from ShapeShift account
2. Filter for `receiver_id === 'intents.near'`
3. Check for `execute_intents` method calls
4. Parse intent payload to get swap details

**Status:** Script created but needs testing with real intent executions

## Transaction Structure Analysis

### NEAR Transfer (Account Funding)
```json
{
  "hash": "9tdGoemgVBGzbiZtncs6LgY7yciBSZ2Yqbgkrm2ihfdj",
  "signer_id": "user.near",
  "receiver_id": "f471d0b0f90593d85125f38aaf5458748d6f23fd5b437b844d293d8e87557070",
  "actions": [
    {
      "action": "TRANSFER",
      "deposit": 2.98289310425979e+22  // Amount in yoctoNEAR (divide by 1e24 for NEAR)
    }
  ]
}
```

### Token Transfer (Expected Pattern)
```json
{
  "signer_id": "user.near",
  "receiver_id": "btc.omft.near",  // Token contract
  "actions": [
    {
      "kind": "FunctionCall",
      "FunctionCall": {
        "method_name": "ft_transfer",
        "args": {
          "receiver_id": "f471d0b0f90593d85125f38aaf5458748d6f23fd5b437b844d293d8e87557070",
          "amount": "1000"  // Amount in token's smallest unit
        }
      }
    }
  ]
}
```

### Intent Execution (Expected Pattern)
```json
{
  "signer_id": "f471d0b0f90593d85125f38aaf5458748d6f23fd5b437b844d293d8e87557070",
  "receiver_id": "intents.near",
  "actions": [
    {
      "kind": "FunctionCall",
      "FunctionCall": {
        "method_name": "execute_intents",
        "args": {
          "payload": {
            "intents": [{
              "intent": "swap",
              "source_token": "nep141:btc.omft.near",
              "source_amount": "1000",
              "destination_chain": "ethereum",
              "destination_token": "0x2260FAC5E5542a773Aa44fBCfeDf7C193bc2C599",
              "destination_address": "0x..."
            }]
          }
        }
      }
    }
  ]
}
```

## Next Steps for Improvement

### 1. Enhanced Token Transfer Detection

**Problem:** Current script identifies deposits but doesn't extract token amounts properly.

**Solution:**
- Improve action parsing to handle different API response formats
- Extract deposit amounts from TRANSFER actions
- Parse ft_transfer args to get token amounts
- Identify token contracts from receiver_id

### 2. Intent Execution Matching

**Problem:** Need to match deposits with intent executions to get full swap details.

**Solution:**
- Query both deposits and intent executions
- Match by timestamp proximity or transaction sequence
- Combine deposit data with intent payload data

### 3. Token Contract Identification

**Problem:** Need to identify which token was transferred.

**Solution:**
- For ft_transfer: token contract is the receiver_id
- Map known token contracts to symbols (btc.omft.near → BTC)
- Query token metadata for unknown contracts

### 4. Integration with Analysis Pipeline

**Problem:** Need to standardize NEAR Intents data to match other platforms.

**Solution:**
- Create standardization function in `combined_swappers_combiner.ipynb`
- Map NEAR Intents fields to standard schema:
  - `tx_hash` → transaction hash
  - `platform` → "NEAR Intents"
  - `from_asset` → source token symbol
  - `to_asset` → destination token symbol (from intent)
  - `from_amount` → source amount
  - `from_amount_usd` → calculated from amount and price
  - `timestamp` → block timestamp
  - etc.

## Testing Commands

```bash
# Identify transactions
npm run identify-shapeshift

# Query intents
npm run query-intents

# Export to CSV
node scripts/export-shapeshift-csv.js

# With date range
node scripts/identify-shapeshift-transactions.js --from-date 2025-11-01 --to-date 2025-12-31 --output json
```

## Manual Verification

1. **NEAR Explorer:**
   https://explorer.near.org/accounts/f471d0b0f90593d85125f38aaf5458748d6f23fd5b437b844d293d8e87557070

2. **NEAR Blocks:**
   https://nearblocks.io/address/f471d0b0f90593d85125f38aaf5458748d6f23fd5b437b844d293d8e87557070

3. **Check Transaction Details:**
   - Click on any transaction hash
   - Review actions to see token transfers
   - Check intent executions

## Known Issues

1. **Token Amount Extraction:**
   - TRANSFER actions have deposit in yoctoNEAR (need to divide by 1e24)
   - Token transfers need to parse args from base64
   - Some transactions might not have amounts in expected format

2. **Token Contract Identification:**
   - Need to check receiver_id for token contracts
   - Map known contracts to symbols
   - Handle unknown token contracts

3. **Intent Matching:**
   - Deposits and intent executions are separate transactions
   - Need to match by user, timestamp, or amount
   - May require manual review for complex cases

## Recommendations

1. **Start with Manual Review:**
   - Review transactions on NEAR Explorer
   - Identify patterns in actual ShapeShift transactions
   - Document transaction structure

2. **Enhance Scripts:**
   - Improve token amount extraction
   - Add token contract identification
   - Create intent matching logic

3. **Test with Real Data:**
   - Run scripts on known ShapeShift transactions
   - Verify amounts and token symbols
   - Check intent execution matching

4. **Integrate with Pipeline:**
   - Once data extraction is reliable, add to combiner notebook
   - Standardize format to match other platforms
   - Include in trends dashboard
