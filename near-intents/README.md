# NEAR Intents Ledger Integration

This directory contains scripts and tools to interact with the NEAR Intents protocol using a Ledger hardware wallet.

## ⚠️ Important Note

**Ledger operations via Node.js scripts have known compatibility issues.** For best results, use **NEAR CLI RS** for Ledger operations (see Working Solutions below).

## Quick Start

### 1. Install Dependencies
```bash
npm install
```

### 2. Check Balance (No Ledger Required)
```bash
npm run check-balance
```

### 3. Generate Swap Intent (No Ledger Required)
```bash
npm run generate-swap 0xYOUR_ETH_ADDRESS
```

## Working Solutions

### ✅ What Works

1. **Balance Check** - `npm run check-balance`
2. **Generate Swap Intent** - `npm run generate-swap ADDRESS`
3. **NEAR CLI RS** - All Ledger operations work perfectly

### ❌ What Doesn't Work (Use Alternatives)

1. **verify-ledger.js** - Use NEAR CLI instead
2. **swap.js** - Use generated intent + web interface
3. **transfer.js** - Use NEAR CLI or web interface
4. **withdraw.js** - Use NEAR CLI instead

## Recommended Workflow

### For Swaps

1. Generate intent payload:
   ```bash
   npm run generate-swap 0x90A48D5CF7343B08dA12E067680B4C6dbfE551Be
   ```

2. Copy the JSON payload

3. Use NEAR Intents web interface:
   - Connect Ledger
   - Paste payload
   - Sign and submit

### For Withdrawals

Use NEAR CLI RS:
```bash
source $HOME/.cargo/env
near contract call-function as-transaction \
  intents.near ft_withdraw \
  json-args '{"token": "btc.omft.near", "receiver_id": "RECEIVER.near", "amount": "1000"}' \
  prepaid-gas '100.0 Tgas' \
  attached-deposit '1 yoctoNEAR' \
  sign-with-ledger \
  --seed-phrase-hd-path "m/44'/397'/0'/0'/1'" \
  network-config mainnet \
  sign-as "f471d0b0f90593d85125f38aaf5458748d6f23fd5b437b844d293d8e87557070"
```

### For Ledger Verification

Use NEAR CLI RS:
```bash
source $HOME/.cargo/env
near account get-public-key from-ledger --seed-phrase-hd-path "m/44'/397'/0'/0'/1'"
```

## Account Details

- **Account ID:** `f471d0b0f90593d85125f38aaf5458748d6f23fd5b437b844d293d8e87557070`
- **Contract:** `intents.near`
- **Token ID:** `nep141:btc.omft.near`
- **Network:** Mainnet
- **HD Path:** `m/44'/397'/0'/0'/1'` ✅ Verified

## Available Scripts

- `npm run check-balance` - Check BTC balance (works)
- `npm run generate-swap ADDRESS` - Generate swap intent payload (works)
- `npm run verify-ledger` - Verify Ledger (broken - use NEAR CLI)
- `npm run swap` - Execute swap (broken - use web interface)
- `npm run transfer` - Transfer within Intents (broken - use NEAR CLI)
- `npm run withdraw` - Withdraw BTC (broken - use NEAR CLI)

## Documentation

- `QUICK_SWAP.md` - Quick swap guide
- `SWAP_GUIDE.md` - Detailed swap instructions
- `TROUBLESHOOTING.md` - Troubleshooting guide
- `LEDGER_VERIFIED.md` - Ledger verification details

## Known Issues

See `TROUBLESHOOTING.md` for details on:
- Ledger transport compatibility issues
- Workarounds and alternatives
- Recommended approaches

## Safety Features

The `generate-swap-intent.js` script includes:
- ✅ Hardcoded test amount (1000 satoshis = 0.00001 BTC)
- ✅ Multiple safety checks
- ✅ Amount verification
- ✅ Address validation

## Links

- [NEAR Intents Docs](https://docs.near-intents.org)
- [NEAR CLI RS Guide](https://github.com/near/near-cli-rs)
- [NEAR Explorer](https://explorer.near.org)
