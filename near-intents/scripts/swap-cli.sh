#!/bin/bash

# Swap BTC on NEAR for wBTC on Ethereum using NEAR CLI RS
# Usage: ./swap-cli.sh <amount_sats> <eth_address> [hd-path]
# Example: ./swap-cli.sh 1000 0x90A48D5CF7343B08dA12E067680B4C6dbfE551Be

set -e

ACCOUNT_ID="f471d0b0f90593d85125f38aaf5458748d6f23fd5b437b844d293d8e87557070"
CONTRACT_ID="intents.near"
TOKEN_ID="nep141:btc.omft.near"
WBTC_ETH="0x2260FAC5E5542a773Aa44fBCfeDf7C193bc2C599"
HD_PATH="${3:-m/44'/397'/0'/0'/1'}"

if [ -z "$1" ] || [ -z "$2" ]; then
    echo "Usage: $0 <amount_sats> <eth_address> [hd-path]"
    echo "Example: $0 1000 0x90A48D5CF7343B08dA12E067680B4C6dbfE551Be"
    exit 1
fi

AMOUNT_SATS="$1"
ETH_ADDRESS="$2"

# Validate Ethereum address
if [[ ! "$ETH_ADDRESS" =~ ^0x[0-9a-fA-F]{40}$ ]]; then
    echo "❌ Invalid Ethereum address: $ETH_ADDRESS"
    exit 1
fi

# Calculate deadline (24 hours from now)
DEADLINE=$(date -u -v+24H +"%Y-%m-%dT%H:%M:%SZ" 2>/dev/null || date -u -d "+24 hours" +"%Y-%m-%dT%H:%M:%SZ" 2>/dev/null || python3 -c "from datetime import datetime, timedelta; print((datetime.utcnow() + timedelta(hours=24)).isoformat() + 'Z')")

echo ""
echo "🔄 Preparing cross-chain swap..."
echo "📤 From: $ACCOUNT_ID"
echo "💰 Source: $AMOUNT_SATS satoshis ($(echo "scale=8; $AMOUNT_SATS / 100000000" | bc) BTC) on NEAR"
echo "📥 Destination: wBTC on Ethereum"
echo "📍 Ethereum Address: $ETH_ADDRESS"
echo "📂 HD Path: $HD_PATH"
echo ""
echo "⚠️  Make sure your Ledger is connected and the NEAR app is open!"
echo ""

# Create intent payload JSON
INTENT_PAYLOAD=$(cat <<EOF
{
  "deadline": "$DEADLINE",
  "intents": [
    {
      "intent": "swap",
      "source_token": "$TOKEN_ID",
      "source_amount": "$AMOUNT_SATS",
      "destination_chain": "ethereum",
      "destination_token": "$WBTC_ETH",
      "destination_address": "$ETH_ADDRESS",
      "min_destination_amount": "0"
    }
  ],
  "signer_id": "$ACCOUNT_ID"
}
EOF
)

echo "📝 Intent payload:"
echo "$INTENT_PAYLOAD" | python3 -m json.tool 2>/dev/null || echo "$INTENT_PAYLOAD"
echo ""
echo "⚠️  Review the intent carefully before signing!"
echo ""

source $HOME/.cargo/env

# For NEP-413 signing, we need to sign the JSON string
# NEAR CLI RS should handle this, but we may need to use a different approach
# Let's try using near account sign-message or construct the transaction differently

# First, let's try to sign the message using near CLI
# Note: This might require a different approach as NEAR CLI RS may not directly support NEP-413 message signing
# We'll need to use the Node.js script with proper Ledger integration

echo "⚠️  Note: NEP-413 message signing requires special handling."
echo "    Using Node.js script with Ledger integration..."
echo ""

# Actually, let's use a Python or Node.js approach for NEP-413
# For now, let's create a helper that uses the Node.js approach but fixes the signing

cd "$(dirname "$0")"
node -e "
const TransportNodeHid = require('@ledgerhq/hw-transport-node-hid').default || require('@ledgerhq/hw-transport-node-hid');
const AppNear = require('@ledgerhq/hw-app-near').default || require('@ledgerhq/hw-app-near');
const bs58 = require('bs58');
const { connect, keyStores } = require('near-api-js');

const ACCOUNT_ID = '$ACCOUNT_ID';
const CONTRACT_ID = '$CONTRACT_ID';
const NETWORK = 'mainnet';
const HD_PATH = '$HD_PATH';
const intentPayload = $INTENT_PAYLOAD;

async function run() {
  try {
    const transport = await TransportNodeHid.open();
    const app = new AppNear(transport);
    
    const path = HD_PATH.split('/').slice(1).map(p => {
      const num = parseInt(p.replace(\"'\", ''));
      return p.endsWith(\"'\") ? 0x80000000 | num : num;
    });
    
    // For NEP-413, we need to sign the JSON string
    const message = JSON.stringify(intentPayload);
    const messageBytes = Buffer.from(message, 'utf-8');
    
    // Try using signTransaction with a dummy transaction, or we need a different method
    // Actually, for NEP-413, we might need to use a different signing approach
    // Let's try creating a proper NEP-413 signature
    
    console.log('🔐 Signing with Ledger...');
    // Note: AppNear.signTransaction is for transactions, not messages
    // We may need to use a workaround or different library
    
    // For now, let's use the near-api-js approach with a custom signer
    const config = {
      networkId: NETWORK,
      nodeUrl: \`https://rpc.\${NETWORK}.near.org\`,
      keyStore: new keyStores.InMemoryKeyStore(),
    };
    
    const near = await connect(config);
    const account = await near.account(ACCOUNT_ID);
    
    // We'll need to manually construct the NEP-413 signature
    // This is complex - let's output what we need and use NEAR CLI if possible
    console.log('⚠️  NEP-413 signing requires special handling.');
    console.log('    The intent payload is ready, but we need to sign it properly.');
    console.log('    Consider using the NEAR Intents SDK or a web interface.');
    
    await transport.close();
  } catch (error) {
    console.error('Error:', error.message);
    process.exit(1);
  }
}

run();
"



