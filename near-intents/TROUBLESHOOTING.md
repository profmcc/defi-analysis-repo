# Troubleshooting Guide

## Known Issues

### Ledger Transport Error: "Cannot read properties of undefined (reading 'apply')"

**Status**: Known compatibility issue with `@ledgerhq/hw-app-near` and `@ledgerhq/hw-transport-node-hid` in ES module context.

**Workaround**: Use NEAR CLI RS directly instead of Node.js scripts for Ledger operations.

### Working Solutions

#### 1. Verify Ledger Connection (NEAR CLI)
```bash
source $HOME/.cargo/env
near account get-public-key from-ledger --seed-phrase-hd-path "m/44'/397'/0'/0'/1'"
```

#### 2. Check Balance (Node.js - Works)
```bash
npm run check-balance
```

#### 3. Generate Swap Intent (Node.js - Works)
```bash
npm run generate-swap 0xYOUR_ETH_ADDRESS
```

#### 4. Withdraw (NEAR CLI)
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

## Script Status

| Script | Status | Notes |
|--------|--------|-------|
| `check-balance.js` | ✅ Working | No Ledger needed |
| `generate-swap-intent.js` | ✅ Working | No Ledger needed |
| `verify-ledger.js` | ❌ Broken | Use NEAR CLI instead |
| `swap.js` | ❌ Broken | Use web interface + generated intent |
| `transfer.js` | ❌ Broken | Use NEAR CLI or web interface |
| `withdraw.js` | ❌ Broken | Use NEAR CLI instead |

## Recommended Workflow

1. **Check Balance**: `npm run check-balance`
2. **Generate Swap Intent**: `npm run generate-swap YOUR_ETH_ADDRESS`
3. **Sign & Submit**: Use NEAR Intents web interface with Ledger
4. **Verify Ledger**: Use NEAR CLI (see above)

## Technical Details

The issue appears to be related to:
- ES module compatibility with CommonJS Ledger libraries
- Transport initialization in async context
- Possible Node.js version compatibility (v23.11.0)

## Alternative Solutions

1. **Use NEAR CLI RS**: All Ledger operations work perfectly via CLI
2. **Use Web Interface**: For swaps, use the generated intent payload with a web UI
3. **Convert to CommonJS**: Could convert scripts to CommonJS, but CLI is simpler

## Getting Help

- NEAR CLI RS Docs: https://github.com/near/near-cli-rs
- NEAR Intents Docs: https://docs.near-intents.org
- Ledger Support: Check Ledger Live for NEAR app updates

