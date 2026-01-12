# Using Meteor Wallet for NEAR Intents Swap

## Prerequisites

1. **Install Meteor Wallet Extension**
   - Chrome: https://chrome.google.com/webstore (search "Meteor Wallet")
   - Firefox: https://addons.mozilla.org (search "Meteor Wallet")
   - Or visit: https://meteorwallet.app

2. **Set Up Your Account**
   - Import your account using your Ledger (if supported) OR
   - Import using your account ID and sign with Ledger when needed

## Important Note

⚠️ **Meteor Wallet's built-in swap feature is for regular NEAR DEX swaps, NOT for NEAR Intents.**

NEAR Intents requires **NEP-413 message signing**, which is different from regular transaction signing. You'll need to use a web interface that supports NEAR Intents, or use NEAR CLI.

## Step-by-Step Guide

### Step 1: Install Meteor Wallet

1. **Install the Extension**
   - Chrome: https://chrome.google.com/webstore/detail/meteor-wallet
   - Firefox: https://addons.mozilla.org (search "Meteor Wallet")
   - Or visit: https://meteorwallet.app

2. **Set Up Your Account**
   - Create a new account OR
   - Import your existing account (if you have the seed phrase)
   - Make sure you're on **Mainnet**

### Step 2: Get Your Intent Payload

Run the generator script:
```bash
cd near-intents
npm run generate-swap 0x90A48D5CF7343B08dA12E067680B4C6dbfE551Be
```

Copy the entire JSON payload from the output.

### Step 3: Find a NEAR Intents Web Interface

**Option A: Official NEAR Intents Interface**
1. Check https://docs.near-intents.org for official web interfaces
2. Look for "Intents UI" or dApp links
3. Connect Meteor Wallet when prompted
4. Paste your intent payload
5. Sign and submit

**Option B: Use NEAR CLI (Recommended if web interface unavailable)**

If Meteor Wallet doesn't support NEP-413 signing directly, use NEAR CLI RS with your Ledger (as documented in other guides).

### Step 4: Prepare the Transaction

You'll need to:
1. Sign the intent payload with NEP-413 format
2. Call `execute_intents` on `intents.near`

## Using Meteor Wallet's Transaction Builder

### Method 1: Via NEAR Intents Web Interface

1. **Find the NEAR Intents Interface**
   - Check: https://docs.near-intents.org for official links
   - Look for "Intents UI" or similar

2. **Connect Meteor Wallet**
   - Click "Connect Wallet"
   - Select "Meteor Wallet"
   - Approve the connection

3. **Submit Intent**
   - Paste your intent payload
   - Review the details
   - Sign with Meteor Wallet
   - Submit

### Method 2: Direct Contract Call (Advanced)

If you need to call the contract directly:

1. **Open Meteor Wallet**
2. **Navigate to Contract Interaction**
   - Look for "Contract" or "Call Contract" option
3. **Enter Details:**
   - Contract: `intents.near`
   - Method: `execute_intents`
   - Arguments: See below

### Step 5: Sign the Intent (NEP-413)

Meteor Wallet should handle NEP-413 signing automatically when you:
- Connect to a NEAR Intents interface, OR
- Use a dApp that supports intents

## Alternative: Using NEAR CLI with Meteor Wallet

If Meteor Wallet doesn't directly support intents, you can:

1. **Generate the intent payload** (already done)
2. **Use NEAR CLI to sign and submit** (if you have CLI access)
3. **Or use a web interface** that supports Meteor Wallet

## Quick Reference

### Your Intent Payload
```json
{
  "deadline": "2026-01-09T16:40:31.265Z",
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
```

### Contract Details
- **Contract**: `intents.near`
- **Method**: `execute_intents`
- **Network**: Mainnet
- **Your Account**: `f471d0b0f90593d85125f38aaf5458748d6f23fd5b437b844d293d8e87557070`

## Troubleshooting

### Meteor Wallet Not Connecting
- Make sure you're on Mainnet
- Check that the extension is unlocked
- Try refreshing the page

### Intent Not Signing
- Meteor Wallet may need to support NEP-413 signing
- Check if the web interface supports Meteor Wallet
- Consider using a different wallet that supports intents

### Transaction Fails
- Ensure you have enough NEAR for gas (you have 12.22 NEAR)
- Check the deadline hasn't expired
- Verify the intent payload is correct

## Recommended Approach

**Best Option**: Use a NEAR Intents web interface that supports Meteor Wallet:
1. Find the official NEAR Intents UI
2. Connect Meteor Wallet
3. Paste your intent payload
4. Sign and submit

**Alternative**: If no web interface is available, you may need to:
- Use NEAR CLI RS with Ledger (as documented)
- Or wait for Meteor Wallet to add full intents support

## Links

- Meteor Wallet: https://meteorwallet.app
- NEAR Intents Docs: https://docs.near-intents.org
- NEAR Explorer: https://explorer.near.org

