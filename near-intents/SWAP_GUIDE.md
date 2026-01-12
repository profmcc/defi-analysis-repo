# 🔒 Safe Swap Guide - BTC to wBTC on Ethereum

## ⚠️ SAFETY FIRST

This script is **HARDCODED** to use **ONLY 1000 satoshis** (0.00001 BTC) - a tiny test amount worth ~$0.50.

**You CANNOT accidentally swap more** - the amount is fixed in the code.

## 🚀 Quick Start (3 Steps)

### Step 1: Generate the Intent Payload

```bash
cd near-intents
npm run generate-swap 0x90A48D5CF7343B08dA12E067680B4C6dbfE551Be
```

Replace `0x90A48D5CF7343B08dA12E067680B4C6dbfE551Be` with your Ethereum address if different.

### Step 2: Copy the Intent Payload

The script will output a JSON payload. **Copy the entire JSON object** (everything between the `{` and `}`).

### Step 3: Submit via Web Interface

1. Go to a NEAR Intents web interface (check https://docs.near-intents.org for official links)
2. Connect your Ledger wallet
3. Paste the intent payload
4. Sign with your Ledger
5. Submit

## ✅ Safety Checks Built In

The script includes:
- ✅ **Hardcoded amount**: 1000 satoshis (0.00001 BTC) - cannot be changed
- ✅ **Triple verification**: Shows amount in satoshis, BTC, and USD equivalent
- ✅ **Address validation**: Checks Ethereum address format
- ✅ **Clear warnings**: Multiple confirmations that this is a tiny test amount

## 📊 Amount Breakdown

- **Satoshis**: 1,000
- **BTC**: 0.00001000
- **Percentage of 1 BTC**: 0.001%
- **USD equivalent**: ~$0.50 (at ~$50k BTC price)

## 🔍 Verify Before You Sign

When you see the intent on the web interface, **double-check**:
1. Amount shows as **1000 satoshis** or **0.00001 BTC**
2. Destination address matches your Ethereum address
3. Source token is `nep141:btc.omft.near`
4. Destination token is wBTC on Ethereum

## 📝 Example Output

```
======================================================================
📦 INTENT PAYLOAD (Copy this):
======================================================================
{
  "deadline": "2026-01-02T15:39:41.045Z",
  "intents": [
    {
      "intent": "swap",
      "source_token": "nep141:btc.omft.near",
      "source_amount": "1000",
      "destination_chain": "ethereum",
      "destination_token": "0x2260FAC5E5542a773Aa44fBCfeDf7C193bc2C599",
      "destination_address": "0x90A48D5CF7343B08dA12E067680B4C6dbfE551Be",
      "min_destination_amount": "0"
    }
  ],
  "signer_id": "f471d0b0f90593d85125f38aaf5458748d6f23fd5b437b844d293d8e87557070"
}
======================================================================
```

## 🐛 Troubleshooting

**"Invalid Ethereum address"**
- Make sure it starts with `0x`
- Must be exactly 42 characters
- Example: `0x90A48D5CF7343B08dA12E067680B4C6dbfE551Be`

**"Cannot find web interface"**
- Check https://docs.near-intents.org for official links
- Look for "NEAR Intents UI" or similar

**"Ledger not connecting"**
- Make sure Ledger is unlocked
- Open the NEAR app on your Ledger
- Try refreshing the web page

## ⚠️ Important Notes

1. **Amount is FIXED**: The script uses 1000 satoshis (0.00001 BTC) - you cannot change it
2. **Test only**: This is a tiny amount for testing - don't use for large swaps
3. **Processing time**: Swaps are processed by market makers and may take time
4. **Gas fees**: You need NEAR for gas (you have 12.22 NEAR available)

## 🔗 Useful Links

- NEAR Intents Docs: https://docs.near-intents.org
- NEAR Explorer: https://explorer.near.org
- Etherscan: https://etherscan.io (to check wBTC arrival)

---

**Remember**: This script is designed to be **idiot-proof** - the amount is hardcoded to 1000 satoshis (0.00001 BTC) and cannot be accidentally changed to a larger amount.



