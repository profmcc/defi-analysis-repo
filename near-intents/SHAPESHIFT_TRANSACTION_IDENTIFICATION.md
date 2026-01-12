# ShapeShift Transaction Identification on NEAR Intents

## Overview

This document explains how to identify ShapeShift transactions on the NEAR Intents protocol.

## Key Identifiers

### Account Information
- **ShapeShift Account ID**: `f471d0b0f90593d85125f38aaf5458748d6f23fd5b437b844d293d8e87557070`
- **Contract**: `intents.near`
- **Network**: NEAR Mainnet

### Transaction Patterns

ShapeShift transactions can be identified by:

1. **Token Deposits TO the Account**
   - Transactions where tokens are deposited TO `f471d0b0f90593d85125f38aaf5458748d6f23fd5b437b844d293d8e87557070`
   - These are incoming transfers from users
   - Token contracts: `btc.omft.near`, `usdc.omft.near`, `usdt.omft.near`, etc.

2. **Intent Executions**
   - Transactions FROM the account TO `intents.near` contract
   - Method: `execute_intents`
   - Contains swap intent payloads

3. **Transaction Types**
   - `ft_transfer` - Fungible token transfers
   - `ft_transfer_call` - Fungible token transfers with callback
   - `Transfer` - NEAR native token transfers
   - `execute_intents` - Intent execution on intents.near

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
- `--output [table|json|csv]` - Output format (default: table)

**Example:**
```bash
node scripts/identify-shapeshift-transactions.js --from-date 2025-12-01 --output json
```

### 2. query-intents-events.js

Queries the intents.near contract for executed intents from the ShapeShift account.

**Usage:**
```bash
npm run query-intents
# or
node scripts/query-intents-events.js
```

## Data Sources

### NEAR Blocks API
- **URL**: `https://api.nearblocks.io/v1/account/{account_id}/txns`
- **Documentation**: https://docs.nearblocks.io
- **Rate Limits**: Public API, reasonable limits

### NEAR Explorer
- **URL**: `https://explorer.near.org/accounts/{account_id}`
- **Features**: Visual transaction browser, detailed transaction views

### NEAR RPC
- **URL**: `https://rpc.mainnet.near.org`
- **Methods**: `query`, `tx`, `EXPERIMENTAL_tx_status`

## Transaction Structure

### Deposit Transaction (Incoming)
```json
{
  "hash": "transaction_hash",
  "signer_id": "user_account.near",
  "receiver_id": "token_contract.near",
  "actions": [
    {
      "kind": "FunctionCall",
      "FunctionCall": {
        "method_name": "ft_transfer",
        "args": {
          "receiver_id": "f471d0b0f90593d85125f38aaf5458748d6f23fd5b437b844d293d8e87557070",
          "amount": "1000"
        }
      }
    }
  ]
}
```

### Intent Execution Transaction (Outgoing)
```json
{
  "hash": "transaction_hash",
  "signer_id": "f471d0b0f90593d85125f38aaf5458748d6f23fd5b437b844d293d8e87557070",
  "receiver_id": "intents.near",
  "actions": [
    {
      "kind": "FunctionCall",
      "FunctionCall": {
        "method_name": "execute_intents",
        "args": {
          "payload": {
            "deadline": "2025-01-13T12:00:00Z",
            "intents": [{
              "intent": "swap",
              "source_token": "nep141:btc.omft.near",
              "source_amount": "1000",
              "destination_chain": "ethereum",
              "destination_token": "0x2260FAC5E5542a773Aa44fBCfeDf7C193bc2C599",
              "destination_address": "0x..."
            }],
            "signer_id": "f471d0b0f90593d85125f38aaf5458748d6f23fd5b437b844d293d8e87557070"
          },
          "signature": "..."
        }
      }
    }
  ]
}
```

## Troubleshooting

### No Transactions Found

If scripts return no transactions:

1. **Check Date Range**
   - Transactions might be outside the default 30-day window
   - Use `--from-date` to extend the range

2. **Verify Account**
   - Confirm the account ID is correct
   - Check NEAR Explorer: https://explorer.near.org/accounts/f471d0b0f90593d85125f38aaf5458748d6f23fd5b437b844d293d8e87557070

3. **API Limitations**
   - NEAR Blocks API might have rate limits
   - Try querying directly via NEAR Explorer

4. **Transaction Type**
   - Deposits might be via different token contracts
   - Check all token transfer events, not just common ones

### Alternative Approaches

1. **NEAR Indexer**
   - Set up a NEAR Indexer for comprehensive transaction history
   - Query contract events directly

2. **Contract Events**
   - Query `intents.near` contract for all executed intents
   - Filter by `signer_id` matching ShapeShift account

3. **Manual Review**
   - Use NEAR Explorer to manually review transactions
   - Export transaction data for analysis

## Integration with Analysis Pipeline

To integrate ShapeShift NEAR Intents transactions into the main analysis:

1. Run identification scripts to get transaction data
2. Export to CSV/JSON format
3. Standardize transaction format to match other platforms
4. Add to `combined_swappers_combiner.ipynb` as a new data source

## Next Steps

1. ✅ Created identification scripts
2. ⏳ Test with real transaction data
3. ⏳ Create data standardization function
4. ⏳ Integrate into main analysis pipeline
5. ⏳ Add to trends dashboard
