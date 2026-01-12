# NEAR Intents Ledger Quick Start

## ✅ Completed Steps

### 1. NEAR CLI RS Installation ✓
- Installed via curl installer
- Version: `near-cli-rs 0.23.3`
- Location: `~/.cargo/bin/near`

### 2. Balance Check ✓
- **Your BTC Balance:** `35058909` satoshis = **0.35058909 BTC**
- Token ID: `nep141:btc.omft.near`
- Also found: `12.22 NEAR` in wrapped NEAR

## 🔧 Next Steps

### Step 3: Verify Ledger Connection

**Option A: Using NEAR CLI (Recommended)**
```bash
source $HOME/.cargo/env
near account get-public-key from-ledger --seed-phrase-hd-path "m/44'/397'/0'/0'/1'"
```

**Option B: Using Node.js Script**
```bash
cd near-intents
npm run verify-ledger
```

The public key should match your account ID: `f471d0b0f90593d85125f38aaf5458748d6f23fd5b437b844d293d8e87557070`

If it doesn't match, try different HD paths:
- `m/44'/397'/0'/0'/0'`
- `m/44'/397'/0'/0'/2'`
- `m/44'/397'/0'/0'/3'`

### Step 4: Test Operations

#### Check Balance (No Ledger Required)
```bash
cd near-intents
npm run check-balance
```

Or using NEAR CLI:
```bash
source $HOME/.cargo/env
near contract call-function as-read-only \
  intents.near mt_batch_balance_of \
  json-args '{"account_id": "f471d0b0f90593d85125f38aaf5458748d6f23fd5b437b844d293d8e87557070", "token_ids": ["nep141:btc.omft.near"]}' \
  network-config mainnet now
```

#### Withdraw BTC (Requires Ledger)
**Using NEAR CLI:**
```bash
source $HOME/.cargo/env
near contract call-function as-transaction \
  intents.near ft_withdraw \
  json-args '{"token": "btc.omft.near", "receiver_id": "YOUR_NEAR_ACCOUNT.near", "amount": "1000"}' \
  prepaid-gas '100.0 Tgas' \
  attached-deposit '1 yoctoNEAR' \
  sign-with-ledger \
  --seed-phrase-hd-path "m/44'/397'/0'/0'/1'" \
  network-config mainnet \
  sign-as "f471d0b0f90593d85125f38aaf5458748d6f23fd5b437b844d293d8e87557070"
```

**Using Shell Script:**
```bash
cd near-intents/scripts
chmod +x withdraw-cli.sh
./withdraw-cli.sh YOUR_NEAR_ACCOUNT.near 1000
```

**Using Node.js Script:**
```bash
cd near-intents
npm run withdraw YOUR_NEAR_ACCOUNT.near 1000
```

#### Transfer Within Intents (Requires Ledger)
```bash
cd near-intents
npm run transfer RECEIVER_ACCOUNT.near 1000
```

## 📋 Account Information

- **Implicit Account:** `f471d0b0f90593d85125f38aaf5458748d6f23fd5b437b844d293d8e87557070`
- **Contract:** `intents.near`
- **BTC Token:** `nep141:btc.omft.near`
- **BTC Contract:** `btc.omft.near`
- **Network:** Mainnet
- **Current Balance:** 0.35058909 BTC

## 🔐 Ledger Setup Checklist

- [ ] Ledger device connected and unlocked
- [ ] NEAR app installed on Ledger (via Ledger Live)
- [ ] NEAR app opened on Ledger device
- [ ] HD path verified (default: `m/44'/397'/0'/0'/1'`)

## ⚠️ Important Notes

1. **Amounts are in satoshis**: 1000 satoshis = 0.00001 BTC
2. **Always verify on Ledger**: Check the transaction details on your Ledger screen before confirming
3. **Test with small amounts first**: Start with 1000 satoshis (0.00001 BTC) for testing
4. **Gas fees**: Transactions require NEAR for gas. You have 12.22 NEAR available.

## 🐛 Troubleshooting

### "No device found"
- Ensure Ledger is connected via USB
- Unlock your Ledger device

### "Please open the NEAR app"
- Open the NEAR application on your Ledger device
- Keep it open during the transaction

### Account ID mismatch
- Try different HD paths (see Step 3)
- Verify you're using the correct Ledger device

### Transaction fails
- Ensure you have enough NEAR for gas fees
- Check that the receiver account exists
- Verify the token contract address is correct

## 📚 Reference Links

- [NEAR Intents Documentation](https://docs.near-intents.org/near-intents)
- [NEAR CLI RS Guide](https://github.com/near/near-cli-rs/blob/main/docs/GUIDE.en.md)
- [Intents SDK](https://www.npmjs.com/package/@defuse-protocol/intents-sdk)

