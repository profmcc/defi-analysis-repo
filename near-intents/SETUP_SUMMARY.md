# NEAR Intents Ledger Setup - Summary

## ✅ Installation Complete

### NEAR CLI RS
- **Status:** ✅ Installed
- **Version:** `near-cli-rs 0.23.3`
- **Location:** `~/.cargo/bin/near`
- **Path:** Added to `$HOME/.cargo/env` (source before use)

### Node.js Scripts
- **Status:** ✅ Installed
- **Location:** `near-intents/` directory
- **Dependencies:** All packages installed successfully

## 📊 Current Account Status

### Balances Verified
- **BTC (nep141:btc.omft.near):** `35058909` satoshis = **0.35058909 BTC** ✅
- **Wrapped NEAR:** `12.22 NEAR` ✅

### Account Details
- **Implicit Account ID:** `f471d0b0f90593d85125f38aaf5458748d6f23fd5b437b844d293d8e87557070`
- **Contract:** `intents.near`
- **Network:** Mainnet

## 🛠️ Available Tools

### 1. NEAR CLI RS Commands
Located in: `~/.cargo/bin/near`

**Check Balance:**
```bash
source $HOME/.cargo/env
near contract call-function as-read-only \
  intents.near mt_batch_balance_of \
  json-args '{"account_id": "f471d0b0f90593d85125f38aaf5458748d6f23fd5b437b844d293d8e87557070", "token_ids": ["nep141:btc.omft.near"]}' \
  network-config mainnet now
```

**Verify Ledger:**
```bash
source $HOME/.cargo/env
near account get-public-key from-ledger \
  --seed-phrase-hd-path "m/44'/397'/0'/0'/1'"
```

**Withdraw (with Ledger):**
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

### 2. Node.js Scripts
Located in: `near-intents/scripts/`

**Check Balance:**
```bash
cd near-intents
npm run check-balance
```

**Verify Ledger:**
```bash
cd near-intents
npm run verify-ledger [hd-path]
```

**Transfer (within Intents):**
```bash
cd near-intents
npm run transfer RECEIVER.near 1000 [hd-path]
```

**Withdraw:**
```bash
cd near-intents
npm run withdraw RECEIVER.near 1000 [hd-path]
```

### 3. Shell Scripts
Located in: `near-intents/scripts/`

**Withdraw (CLI-based):**
```bash
cd near-intents/scripts
./withdraw-cli.sh RECEIVER.near 1000 [hd-path]
```

## 🔐 Ledger Configuration

### Default HD Path
- **Path:** `m/44'/397'/0'/0'/1'`
- **Status:** ⚠️ Needs verification

### Verification Steps
1. Connect Ledger device
2. Open NEAR app on Ledger
3. Run verification command (see above)
4. Compare public key with account ID
5. If mismatch, try alternative HD paths:
   - `m/44'/397'/0'/0'/0'`
   - `m/44'/397'/0'/0'/2'`
   - `m/44'/397'/0'/0'/3'`

## 📝 Next Actions Required

### Immediate
1. **Verify Ledger HD Path** - Run verification to confirm correct path
2. **Test Small Withdrawal** - Start with 1000 satoshis (0.00001 BTC)

### Optional
1. **Test Transfer** - Transfer within Intents system
2. **Monitor Transactions** - Check on NEAR Explorer

## ⚠️ Important Notes

1. **Amount Format:** All amounts in satoshis (8 decimals)
   - 1000 satoshis = 0.00001 BTC
   - 100000000 satoshis = 1 BTC

2. **Gas Requirements:** 
   - Transactions require NEAR for gas
   - Current balance: 12.22 NEAR (sufficient)

3. **Ledger Requirements:**
   - Must be connected via USB
   - NEAR app must be open during signing
   - Always verify transaction details on Ledger screen

4. **Token Formats:**
   - Intents format: `nep141:btc.omft.near`
   - Direct contract: `btc.omft.near`
   - Use correct format for each operation

## 📚 Documentation Files

- `README.md` - Full documentation
- `QUICK_START.md` - Quick reference guide
- `SETUP_SUMMARY.md` - This file

## 🔗 External Resources

- [NEAR Intents Docs](https://docs.near-intents.org/near-intents)
- [NEAR CLI RS Guide](https://github.com/near/near-cli-rs/blob/main/docs/GUIDE.en.md)
- [Intents SDK](https://www.npmjs.com/package/@defuse-protocol/intents-sdk)
- [NEAR Explorer](https://explorer.near.org)

## 🐛 Troubleshooting

### Common Issues

**"near: command not found"**
```bash
source $HOME/.cargo/env
```

**"No Ledger device found"**
- Check USB connection
- Unlock Ledger device
- Ensure Ledger Live is not using the device

**"Please open the NEAR app"**
- Open NEAR app on Ledger
- Keep it open during transaction

**Account ID mismatch**
- Try different HD paths
- Verify correct Ledger device

**Transaction fails**
- Check NEAR balance for gas
- Verify receiver account exists
- Check token contract address

---

**Setup Date:** 2026-01-01
**Status:** ✅ Ready for Ledger verification and testing

