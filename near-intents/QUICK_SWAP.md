# 🚀 Quick Swap - One Command

## Super Simple (Copy & Paste)

```bash
cd near-intents && npm run generate-swap 0x90A48D5CF7343B08dA12E067680B4C6dbfE551Be
```

That's it! The script will:
1. ✅ Show you the amount (1000 satoshis = 0.00001 BTC)
2. ✅ Triple-check it's a tiny test amount
3. ✅ Generate the intent payload
4. ✅ Give you instructions on what to do next

## Safety Guarantees

- ✅ **Amount is HARDCODED**: 1000 satoshis (0.00001 BTC)
- ✅ **Cannot be changed**: The amount is locked in the code
- ✅ **Safety checks**: Script verifies amount multiple times
- ✅ **Maximum limit**: Script will error if amount exceeds 0.0001 BTC

## What You Get

The script outputs a JSON payload that you can:
1. Copy
2. Paste into a NEAR Intents web interface
3. Sign with your Ledger
4. Submit

## Amount Breakdown

- **1000 satoshis** = **0.00001 BTC** = **~$0.50 USD**

This is a **tiny test amount** - you cannot accidentally swap more.

---

**That's it!** Run the command, copy the payload, submit via web interface.

For detailed instructions, see `SWAP_GUIDE.md`.



