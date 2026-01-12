# Quick Guide: Meteor Wallet for NEAR Intents

## ⚠️ Important Limitation

**Meteor Wallet's built-in swap is for regular DEX swaps, NOT NEAR Intents.**

NEAR Intents requires **NEP-413 message signing**, which needs special support.

## Two Options

### Option 1: Use NEAR Intents Web Interface (Recommended)

1. **Find a NEAR Intents Web Interface**
   - Check: https://docs.near-intents.org
   - Look for official Intents UI or dApp

2. **Connect Meteor Wallet**
   - Install Meteor Wallet extension
   - Go to the Intents web interface
   - Click "Connect Wallet" → Select "Meteor Wallet"

3. **Submit Your Intent**
   - Generate intent: `npm run generate-swap 0x90A48D5CF7343B08dA12E067680B4C6dbfE551Be`
   - Copy the JSON payload
   - Paste into the web interface
   - Sign with Meteor Wallet
   - Submit

### Option 2: Use NEAR CLI RS (If Web Interface Unavailable)

If no web interface supports Meteor Wallet for intents:

1. **Use NEAR CLI RS with Ledger** (as documented)
2. **Or use a different wallet** that supports NEP-413 signing

## Your Intent Payload

```bash
cd near-intents
npm run generate-swap 0x90A48D5CF7343B08dA12E067680B4C6dbfE551Be
```

This generates a JSON payload you can use with any NEAR Intents-compatible interface.

## What Meteor Wallet CAN Do

✅ Regular NEAR token swaps (via built-in DEX aggregator)  
✅ Send/receive NEAR and tokens  
✅ Sign regular transactions  
✅ Connect to dApps  

## What Meteor Wallet CANNOT Do (Yet)

❌ NEP-413 message signing (required for NEAR Intents)  
❌ Direct NEAR Intents support  

## Recommendation

**Best approach**: Find a NEAR Intents web interface that supports Meteor Wallet, or use NEAR CLI RS with Ledger for direct contract calls.

## Links

- Meteor Wallet: https://meteorwallet.app
- NEAR Intents Docs: https://docs.near-intents.org
- NEAR CLI RS: Use `near` command with Ledger

