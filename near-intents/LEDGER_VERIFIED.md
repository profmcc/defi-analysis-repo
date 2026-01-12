# ✅ Ledger Verification Complete

## Verification Results

**Date:** 2026-01-01  
**Status:** ✅ **VERIFIED AND WORKING**

### Public Key Verification
- **HD Path:** `m/44'/397'/0'/0'/1'`
- **Public Key from Ledger:** `ed25519:HTD8wrAPqDXLy1vhfgrNC5TReANyCi7YCXXLvAW66HFD`
- **Account ID from Public Key:** `f471d0b0f90593d85125f38aaf5458748d6f23fd5b437b844d293d8e87557070`
- **Expected Account ID:** `f471d0b0f90593d85125f38aaf5458748d6f23fd5b437b844d293d8e87557070`
- **Result:** ✅ **MATCH!**

## Working Commands

### 1. Get Public Key from Ledger
```bash
source $HOME/.cargo/env
near account get-public-key from-ledger --seed-phrase-hd-path "m/44'/397'/0'/0'/1'"
```

**Output:**
```
ed25519:HTD8wrAPqDXLy1vhfgrNC5TReANyCi7YCXXLvAW66HFD
```

### 2. Check Balance (No Ledger Required)
```bash
source $HOME/.cargo/env
near contract call-function as-read-only \
  intents.near mt_batch_balance_of \
  json-args '{"account_id": "f471d0b0f90593d85125f38aaf5458748d6f23fd5b437b844d293d8e87557070", "token_ids": ["nep141:btc.omft.near"]}' \
  network-config mainnet now
```

**Current Balance:** 0.35058909 BTC (35,058,909 satoshis)

### 3. Withdraw BTC (Requires Ledger)

**Before running:**
- Connect your Ledger device
- Unlock your Ledger
- Open the NEAR app on your Ledger

**Command:**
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

**Example (withdraw 1000 satoshis = 0.00001 BTC):**
```bash
source $HOME/.cargo/env
near contract call-function as-transaction \
  intents.near ft_withdraw \
  json-args '{"token": "btc.omft.near", "receiver_id": "alice.near", "amount": "1000"}' \
  prepaid-gas '100.0 Tgas' \
  attached-deposit '1 yoctoNEAR' \
  sign-with-ledger \
  --seed-phrase-hd-path "m/44'/397'/0'/0'/1'" \
  network-config mainnet \
  sign-as "f471d0b0f90593d85125f38aaf5458748d6f23fd5b437b844d293d8e87557070"
```

## Quick Reference

### Account Details
- **Account ID:** `f471d0b0f90593d85125f38aaf5458748d6f23fd5b437b844d293d8e87557070`
- **HD Path:** `m/44'/397'/0'/0'/1'` ✅ Verified
- **Public Key:** `ed25519:HTD8wrAPqDXLy1vhfgrNC5TReANyCi7YCXXLvAW66HFD`

### Contract Details
- **Intents Contract:** `intents.near`
- **BTC Token (Intents):** `nep141:btc.omft.near`
- **BTC Token (Direct):** `btc.omft.near`
- **Network:** Mainnet

### Amount Conversion
- **1 BTC** = 100,000,000 satoshis
- **0.00001 BTC** = 1,000 satoshis
- **0.0001 BTC** = 10,000 satoshis
- **0.001 BTC** = 100,000 satoshis

## Next Steps

1. **Test Small Withdrawal:**
   - Start with 1000 satoshis (0.00001 BTC)
   - Verify transaction on NEAR Explorer
   - Confirm receipt in destination account

2. **Monitor Transactions:**
   - View on [NEAR Explorer](https://explorer.near.org)
   - Search by account ID or transaction hash

3. **Transfer Within Intents:**
   - For transfers within the Intents system, use the `execute_intents` method
   - Requires NEP-413 signing (more complex, see transfer.js script)

## Troubleshooting

### "No device found"
- Ensure Ledger is connected via USB
- Unlock your Ledger device
- Close Ledger Live if it's using the device

### "Please open the NEAR app"
- Open the NEAR application on your Ledger device
- Keep it open during the transaction signing

### Transaction fails
- Check you have enough NEAR for gas (you have 12.22 NEAR)
- Verify the receiver account exists
- Double-check the token contract address

---

**✅ Your Ledger is fully configured and ready to use!**



