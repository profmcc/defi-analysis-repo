#!/bin/bash

# Withdraw BTC from NEAR Intents using NEAR CLI RS
# Usage: ./withdraw-cli.sh <receiver_id> <amount_sats> [hd-path]
# Example: ./withdraw-cli.sh alice.near 1000

set -e

ACCOUNT_ID="f471d0b0f90593d85125f38aaf5458748d6f23fd5b437b844d293d8e87557070"
CONTRACT_ID="intents.near"
TOKEN_CONTRACT="btc.omft.near"
HD_PATH="${3:-m/44'/397'/0'/0'/1'}"

if [ -z "$1" ] || [ -z "$2" ]; then
    echo "Usage: $0 <receiver_id> <amount_sats> [hd-path]"
    echo "Example: $0 alice.near 1000"
    exit 1
fi

RECEIVER_ID="$1"
AMOUNT_SATS="$2"

echo ""
echo "💸 Withdrawing BTC from NEAR Intents..."
echo "📤 From: $ACCOUNT_ID"
echo "📥 To: $RECEIVER_ID"
echo "💰 Amount: $AMOUNT_SATS satoshis ($(echo "scale=8; $AMOUNT_SATS / 100000000" | bc) BTC)"
echo "📂 HD Path: $HD_PATH"
echo ""
echo "⚠️  Make sure your Ledger is connected and the NEAR app is open!"
echo ""

source $HOME/.cargo/env

near contract call-function as-transaction \
  "$CONTRACT_ID" ft_withdraw \
  json-args "{\"token\": \"$TOKEN_CONTRACT\", \"receiver_id\": \"$RECEIVER_ID\", \"amount\": \"$AMOUNT_SATS\"}" \
  prepaid-gas '100.0 Tgas' \
  attached-deposit '1 yoctoNEAR' \
  sign-with-ledger \
  --seed-phrase-hd-path "$HD_PATH" \
  network-config mainnet \
  sign-as "$ACCOUNT_ID"

echo ""
echo "✅ Withdrawal transaction sent!"
echo ""

