# Flipside MCP Query Prompt for Claude

Use this prompt with Claude that has Flipside MCP access:

---

## Prompt

I need to query NEAR blockchain data using Flipside to get ShapeShift transaction data from the NEAR Intents protocol. Here are the details:

**Account Information:**
- ShapeShift Account ID: `f471d0b0f90593d85125f38aaf5458748d6f23fd5b437b844d293d8e87557070`
- Contract: `intents.near`
- Network: NEAR Mainnet

**What I need:**

1. **All deposits TO the ShapeShift account** - This includes:
   - NEAR native transfers (action_kind = 'TRANSFER') where receiver_id = ShapeShift account
   - Fungible token transfers (action_method = 'ft_transfer' or 'ft_transfer_call') where the args contain receiver_id = ShapeShift account

2. **All intent executions FROM the ShapeShift account** - This includes:
   - Transactions where signer_id = ShapeShift account
   - receiver_id = 'intents.near'
   - action_method = 'execute_intents'
   - Need to extract the intent payload from action_args JSON

**Required Output Format (CSV):**

```
tx_hash,platform,timestamp,from_asset,to_asset,from_amount,to_amount,from_amount_usd,to_amount_usd,from_address,to_address,user_address,fee_usd,status
```

**Key Details:**
- Table: `near.core.fact_transactions`
- For deposits: Extract token amounts from `action_args` JSON (use JSON_EXTRACT_SCALAR)
- For intents: Parse `action_args.payload.intents` array to get swap details
- Token contracts: `btc.omft.near`, `usdc.omft.near`, `usdt.omft.near`, `eth.omft.near`
- Amount conversions:
  - NEAR: divide by 1e24 (yoctoNEAR)
  - BTC: divide by 1e8 (satoshis)
  - USDC/USDT: divide by 1e6
  - ETH: divide by 1e18 (wei)

**Date Range:** All available data (or from 2025-01-01 to current)

Please:
1. Create SQL queries to get deposits and intent executions
2. Standardize the output to match the CSV format above
3. Export results as CSV files
4. Provide one CSV for deposits and one for intent executions (or combine if possible)

---

## Alternative Shorter Prompt

Query NEAR blockchain on Flipside for:
- Account: `f471d0b0f90593d85125f38aaf5458748d6f23fd5b437b844d293d8e87557070`
- Contract: `intents.near`
- Get: (1) All deposits TO this account (NEAR + token transfers), (2) All intent executions FROM this account
- Export as CSV with columns: tx_hash, timestamp, from_address, to_address, from_asset, to_asset, from_amount, to_amount
- Table: `near.core.fact_transactions`
- Parse JSON in `action_args` field for token transfer amounts and intent payloads
