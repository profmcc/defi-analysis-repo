# Flipside MCP Query Guide - NEAR Intents ShapeShift Transactions

## Overview

This guide provides query details for using Flipside MCP to query NEAR blockchain data for ShapeShift transactions on NEAR Intents.

## Key Identifiers

### Account Information
- **ShapeShift Account ID**: `f471d0b0f90593d85125f38aaf5458748d6f23fd5b437b844d293d8e87557070`
- **Contract**: `intents.near`
- **Network**: NEAR Mainnet
- **Token Contracts**:
  - BTC: `btc.omft.near`
  - USDC: `usdc.omft.near`
  - USDT: `usdt.omft.near`
  - ETH: `eth.omft.near`

## Query 1: Deposits TO ShapeShift Account

### Purpose
Find all token deposits (NEAR native and fungible tokens) sent TO the ShapeShift account.

### SQL Query Template

```sql
-- Deposits TO ShapeShift Account
SELECT 
    tx_hash,
    block_timestamp,
    signer_id as from_address,
    receiver_id as to_address,
    action_kind,
    action_method,
    action_args,
    deposit_amount,
    CASE 
        WHEN action_method = 'ft_transfer' OR action_method = 'ft_transfer_call' THEN
            JSON_EXTRACT_SCALAR(action_args, '$.receiver_id')
        ELSE NULL
    END as token_receiver,
    CASE 
        WHEN action_method = 'ft_transfer' OR action_method = 'ft_transfer_call' THEN
            JSON_EXTRACT_SCALAR(action_args, '$.amount')
        ELSE NULL
    END as token_amount,
    CASE 
        WHEN action_method = 'ft_transfer' OR action_method = 'ft_transfer_call' THEN
            receiver_id  -- Token contract is the receiver_id
        ELSE 'NEAR'
    END as token_contract
FROM near.core.fact_transactions
WHERE 
    -- Direct NEAR transfers TO ShapeShift account
    (receiver_id = 'f471d0b0f90593d85125f38aaf5458748d6f23fd5b437b844d293d8e87557070'
     AND action_kind = 'TRANSFER'
     AND deposit_amount > 0)
    OR
    -- Token transfers where args contain ShapeShift account as receiver
    (action_method IN ('ft_transfer', 'ft_transfer_call')
     AND JSON_EXTRACT_SCALAR(action_args, '$.receiver_id') = 'f471d0b0f90593d85125f38aaf5458748d6f23fd5b437b844d293d8e87557070')
ORDER BY block_timestamp DESC
```

### Expected Output Columns
- `tx_hash`: Transaction hash
- `block_timestamp`: Block timestamp
- `from_address`: Sender account (signer_id)
- `to_address`: Receiver account (receiver_id)
- `action_kind`: Type of action (TRANSFER, FunctionCall)
- `action_method`: Method name (ft_transfer, ft_transfer_call, or NULL for TRANSFER)
- `action_args`: JSON args (for token transfers)
- `deposit_amount`: Amount in yoctoNEAR (for NEAR transfers)
- `token_receiver`: Extracted receiver from args (should match ShapeShift account)
- `token_amount`: Token amount (for fungible token transfers)
- `token_contract`: Token contract address or 'NEAR'

## Query 2: Intent Executions FROM ShapeShift Account

### Purpose
Find all intent executions where ShapeShift account called `execute_intents` on `intents.near`.

### SQL Query Template

```sql
-- Intent Executions FROM ShapeShift Account
SELECT 
    tx_hash,
    block_timestamp,
    signer_id as from_address,
    receiver_id as to_address,
    action_method,
    action_args,
    JSON_EXTRACT_SCALAR(action_args, '$.payload.deadline') as deadline,
    JSON_EXTRACT_SCALAR(action_args, '$.payload.signer_id') as intent_signer,
    JSON_EXTRACT(action_args, '$.payload.intents') as intents_array
FROM near.core.fact_transactions
WHERE 
    signer_id = 'f471d0b0f90593d85125f38aaf5458748d6f23fd5b437b844d293d8e87557070'
    AND receiver_id = 'intents.near'
    AND action_method = 'execute_intents'
ORDER BY block_timestamp DESC
```

### Expected Output Columns
- `tx_hash`: Transaction hash
- `block_timestamp`: Block timestamp
- `from_address`: ShapeShift account (signer_id)
- `to_address`: intents.near contract
- `action_method`: Should be 'execute_intents'
- `action_args`: Full JSON args containing payload
- `deadline`: Intent deadline timestamp
- `intent_signer`: Signer ID from payload
- `intents_array`: JSON array of intent objects

## Query 3: Intent Details (Parsed)

### Purpose
Extract detailed swap information from intent payloads.

### SQL Query Template

```sql
-- Parsed Intent Details
WITH intent_executions AS (
    SELECT 
        tx_hash,
        block_timestamp,
        signer_id as from_address,
        action_args
    FROM near.core.fact_transactions
    WHERE 
        signer_id = 'f471d0b0f90593d85125f38aaf5458748d6f23fd5b437b844d293d8e87557070'
        AND receiver_id = 'intents.near'
        AND action_method = 'execute_intents'
)
SELECT 
    tx_hash,
    block_timestamp,
    from_address,
    JSON_EXTRACT_SCALAR(intent, '$.intent') as intent_type,
    JSON_EXTRACT_SCALAR(intent, '$.source_token') as source_token,
    JSON_EXTRACT_SCALAR(intent, '$.source_amount') as source_amount,
    JSON_EXTRACT_SCALAR(intent, '$.destination_chain') as destination_chain,
    JSON_EXTRACT_SCALAR(intent, '$.destination_token') as destination_token,
    JSON_EXTRACT_SCALAR(intent, '$.destination_address') as destination_address,
    JSON_EXTRACT_SCALAR(intent, '$.min_destination_amount') as min_destination_amount
FROM intent_executions,
LATERAL FLATTEN(INPUT => JSON_EXTRACT(action_args, '$.payload.intents')) AS intents
WHERE JSON_EXTRACT_SCALAR(intent, '$.intent') = 'swap'
ORDER BY block_timestamp DESC
```

### Expected Output Columns
- `tx_hash`: Transaction hash
- `block_timestamp`: Block timestamp
- `from_address`: ShapeShift account
- `intent_type`: Should be 'swap'
- `source_token`: Source token (e.g., 'nep141:btc.omft.near')
- `source_amount`: Source amount in token's smallest unit
- `destination_chain`: Destination chain (e.g., 'ethereum')
- `destination_token`: Destination token contract address
- `destination_address`: Destination address on target chain
- `min_destination_amount`: Minimum destination amount

## Query 4: Token Transfers (Fungible Tokens)

### Purpose
Find all fungible token transfers TO the ShapeShift account.

### SQL Query Template

```sql
-- Fungible Token Transfers TO ShapeShift Account
SELECT 
    tx_hash,
    block_timestamp,
    signer_id as from_address,
    receiver_id as token_contract,
    action_method,
    JSON_EXTRACT_SCALAR(action_args, '$.receiver_id') as token_receiver,
    JSON_EXTRACT_SCALAR(action_args, '$.amount') as token_amount,
    JSON_EXTRACT_SCALAR(action_args, '$.memo') as memo
FROM near.core.fact_transactions
WHERE 
    action_method IN ('ft_transfer', 'ft_transfer_call')
    AND JSON_EXTRACT_SCALAR(action_args, '$.receiver_id') = 'f471d0b0f90593d85125f38aaf5458748d6f23fd5b437b844d293d8e87557070'
ORDER BY block_timestamp DESC
```

### Expected Output Columns
- `tx_hash`: Transaction hash
- `block_timestamp`: Block timestamp
- `from_address`: Sender account
- `token_contract`: Token contract address (receiver_id of transaction)
- `action_method`: 'ft_transfer' or 'ft_transfer_call'
- `token_receiver`: Should be ShapeShift account
- `token_amount`: Amount in token's smallest unit
- `memo`: Optional memo field

## Query 5: Combined Deposits and Intent Executions

### Purpose
Get both deposits and intent executions in a single query for easier matching.

### SQL Query Template

```sql
-- Combined: Deposits and Intent Executions
WITH deposits AS (
    SELECT 
        tx_hash,
        block_timestamp,
        signer_id as from_address,
        receiver_id as to_address,
        'deposit' as transaction_type,
        CASE 
            WHEN action_kind = 'TRANSFER' THEN 'NEAR'
            WHEN action_method IN ('ft_transfer', 'ft_transfer_call') THEN receiver_id
            ELSE NULL
        END as asset,
        CASE 
            WHEN action_kind = 'TRANSFER' THEN deposit_amount
            WHEN action_method IN ('ft_transfer', 'ft_transfer_call') THEN 
                CAST(JSON_EXTRACT_SCALAR(action_args, '$.amount') AS BIGINT)
            ELSE NULL
        END as amount
    FROM near.core.fact_transactions
    WHERE 
        (receiver_id = 'f471d0b0f90593d85125f38aaf5458748d6f23fd5b437b844d293d8e87557070'
         AND action_kind = 'TRANSFER'
         AND deposit_amount > 0)
        OR
        (action_method IN ('ft_transfer', 'ft_transfer_call')
         AND JSON_EXTRACT_SCALAR(action_args, '$.receiver_id') = 'f471d0b0f90593d85125f38aaf5458748d6f23fd5b437b844d293d8e87557070')
),
intents AS (
    SELECT 
        tx_hash,
        block_timestamp,
        signer_id as from_address,
        receiver_id as to_address,
        'intent_execution' as transaction_type,
        JSON_EXTRACT_SCALAR(action_args, '$.payload.intents[0].source_token') as asset,
        JSON_EXTRACT_SCALAR(action_args, '$.payload.intents[0].source_amount') as amount
    FROM near.core.fact_transactions
    WHERE 
        signer_id = 'f471d0b0f90593d85125f38aaf5458748d6f23fd5b437b844d293d8e87557070'
        AND receiver_id = 'intents.near'
        AND action_method = 'execute_intents'
)
SELECT * FROM deposits
UNION ALL
SELECT * FROM intents
ORDER BY block_timestamp DESC
```

## Standardization Requirements

### For CSV Export

The CSV should include these columns (matching our standardization format):

```csv
tx_hash,platform,timestamp,from_asset,to_asset,from_amount,to_amount,from_amount_usd,to_amount_usd,from_address,to_address,user_address,fee_usd,status
```

### Column Mapping

| Standard Column | Source | Notes |
|----------------|--------|-------|
| `tx_hash` | `tx_hash` | Transaction hash |
| `platform` | Constant: `'NEAR Intents'` | Platform identifier |
| `timestamp` | `block_timestamp` | Convert to ISO format |
| `from_asset` | Token contract or 'NEAR' | Map token contracts to symbols |
| `to_asset` | From intent payload | Destination token symbol |
| `from_amount` | `deposit_amount` or `token_amount` | Convert from yoctoNEAR/token units |
| `to_amount` | From intent payload | Destination amount |
| `from_amount_usd` | Calculate | Use price data or estimate |
| `to_amount_usd` | Calculate | Use price data or estimate |
| `from_address` | `signer_id` | Sender account |
| `to_address` | `receiver_id` or ShapeShift account | Receiver account |
| `user_address` | `signer_id` | User who initiated transaction |
| `fee_usd` | Calculate | Transaction fee in USD |
| `status` | Constant: `'Success'` | Transaction status |

## Token Contract to Symbol Mapping

```sql
-- Token Contract Mapping
CASE 
    WHEN token_contract = 'btc.omft.near' THEN 'BTC'
    WHEN token_contract = 'usdc.omft.near' THEN 'USDC'
    WHEN token_contract = 'usdt.omft.near' THEN 'USDT'
    WHEN token_contract = 'eth.omft.near' THEN 'ETH'
    WHEN token_contract = 'NEAR' THEN 'NEAR'
    ELSE token_contract
END as token_symbol
```

## Amount Conversions

### NEAR (Native)
- **Unit**: yoctoNEAR (1 NEAR = 1e24 yoctoNEAR)
- **Conversion**: `amount / 1e24`

### BTC (btc.omft.near)
- **Unit**: Satoshis (1 BTC = 1e8 satoshis)
- **Conversion**: `amount / 1e8`

### USDC/USDT
- **Unit**: Micro-units (1 token = 1e6 units)
- **Conversion**: `amount / 1e6`

### ETH
- **Unit**: Wei (1 ETH = 1e18 wei)
- **Conversion**: `amount / 1e18`

## Date Range Recommendations

For comprehensive analysis, query:
- **Start Date**: 2025-01-01 (or account creation date)
- **End Date**: Current date
- **Time Range**: All available data

## Query Optimization Tips

1. **Use Date Filters**: Add `WHERE block_timestamp >= '2025-01-01'` to limit results
2. **Limit Results**: Add `LIMIT 10000` for testing
3. **Index on Account IDs**: Queries filter on `signer_id` and `receiver_id`
4. **JSON Extraction**: Use `JSON_EXTRACT_SCALAR` for single values, `JSON_EXTRACT` for objects

## Example Complete Query with Standardization

```sql
-- Complete Standardized Query
SELECT 
    tx_hash,
    'NEAR Intents' as platform,
    block_timestamp as timestamp,
    CASE 
        WHEN token_contract = 'btc.omft.near' THEN 'BTC'
        WHEN token_contract = 'usdc.omft.near' THEN 'USDC'
        WHEN token_contract = 'usdt.omft.near' THEN 'USDT'
        WHEN token_contract = 'eth.omft.near' THEN 'ETH'
        WHEN token_contract = 'NEAR' THEN 'NEAR'
        ELSE token_contract
    END as from_asset,
    'UNKNOWN' as to_asset,  -- Would need intent matching
    CASE 
        WHEN token_contract = 'NEAR' THEN deposit_amount / 1e24
        WHEN token_contract = 'btc.omft.near' THEN token_amount / 1e8
        WHEN token_contract IN ('usdc.omft.near', 'usdt.omft.near') THEN token_amount / 1e6
        WHEN token_contract = 'eth.omft.near' THEN token_amount / 1e18
        ELSE token_amount
    END as from_amount,
    0 as to_amount,
    0 as from_amount_usd,  -- Would need price data
    0 as to_amount_usd,
    signer_id as from_address,
    'f471d0b0f90593d85125f38aaf5458748d6f23fd5b437b844d293d8e87557070' as to_address,
    signer_id as user_address,
    0 as fee_usd,
    'Success' as status
FROM (
    -- Your deposit query here
) deposits
ORDER BY block_timestamp DESC
```

## Next Steps

1. **Run Query 1** to get all deposits
2. **Run Query 2** to get all intent executions
3. **Match them** using timestamp proximity and amount matching
4. **Export to CSV** with standardized format
5. **Load into combiner notebook** for analysis

## Notes for Claude with Flipside MCP

- Use the account ID: `f471d0b0f90593d85125f38aaf5458748d6f23fd5b437b844d293d8e87557070`
- Contract: `intents.near`
- Table: `near.core.fact_transactions`
- Key fields: `signer_id`, `receiver_id`, `action_method`, `action_args`, `block_timestamp`
- JSON extraction needed for `action_args` field
- Export format: CSV with standardized columns
