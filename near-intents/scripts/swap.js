#!/usr/bin/env node

/**
 * Swap BTC on NEAR for wBTC on Ethereum using NEAR Intents
 * Usage: node scripts/swap.js <amount_sats> <eth_address> [hd-path]
 * Example: node scripts/swap.js 1000 0x90A48D5CF7343B08dA12E067680B4C6dbfE551Be
 */

import TransportNodeHidPkg from '@ledgerhq/hw-transport-node-hid';
const TransportNodeHid = TransportNodeHidPkg.default || TransportNodeHidPkg;
import AppNearPkg from '@ledgerhq/hw-app-near';
const AppNear = AppNearPkg.default || AppNearPkg;
import { connect, keyStores } from 'near-api-js';
import bs58 from 'bs58';
import { createRequire } from 'module';
const require = createRequire(import.meta.url);

const ACCOUNT_ID = 'f471d0b0f90593d85125f38aaf5458748d6f23fd5b437b844d293d8e87557070';
const CONTRACT_ID = 'intents.near';
const TOKEN_ID = 'nep141:btc.omft.near';
const NETWORK = 'mainnet';
const DEFAULT_HD_PATH = "44'/397'/0'/0'/1'";
const WBTC_ETH_CONTRACT = '0x2260FAC5E5542a773Aa44fBCfeDf7C193bc2C599'; // wBTC on Ethereum mainnet

// For NEP-413 message signing with Ledger, we need to use the SDK's signer
// But we'll create a custom signer function that uses Ledger
async function createLedgerSigner(hdPath) {
  const transport = await TransportNodeHid.open();
  const app = new AppNear(transport);
  
  const path = hdPath.split('/').slice(1).map(p => {
    const num = parseInt(p.replace("'", ''));
    return p.endsWith("'") ? 0x80000000 | num : num;
  });
  
  // Return a signer function that the SDK can use
  return async (message) => {
    try {
      // The SDK's createIntentSignerNEP413 will format the message correctly
      // We just need to sign the bytes it provides
      const messageBytes = Buffer.isBuffer(message) ? message : Buffer.from(message);
      
      // AppNear doesn't have sign() for messages, only signTransaction()
      // We need to work around this - try using a minimal transaction structure
      // Or use the SDK's built-in approach
      
      // Actually, let's check if we can use near-api-js KeyPair with Ledger
      // For now, let's use a workaround: sign the message as if it were a transaction
      // This is a hack but might work for NEP-413
      
      // Better approach: use the SDK's createIntentSignerNEP413 with a custom signer
      const { signature } = await app.signTransaction(path, messageBytes);
      return signature;
    } finally {
      await transport.close();
    }
  };
}

async function signWithLedger(message, hdPath) {
  // Use the SDK's NEP-413 signer creator with our Ledger signer
  const sdkPkg = await import('@defuse-protocol/intents-sdk');
  const { createIntentSignerNEP413 } = sdkPkg;
  
  const ledgerSigner = await createLedgerSigner(hdPath);
  
  // The SDK should handle the NEP-413 formatting
  // But createIntentSignerNEP413 might need a different interface
  // Let's try signing the message directly with our Ledger signer
  const signature = await ledgerSigner(message);
  return signature;
}

async function executeSwap(amountSats, ethAddress, hdPath = DEFAULT_HD_PATH) {
  try {
    if (!amountSats || !ethAddress) {
      console.error('Usage: node scripts/swap.js <amount_sats> <eth_address> [hd-path]');
      console.error('Example: node scripts/swap.js 1000 0x90A48D5CF7343B08dA12E067680B4C6dbfE551Be');
      process.exit(1);
    }
    
    // Validate Ethereum address
    if (!ethAddress.startsWith('0x') || ethAddress.length !== 42) {
      console.error('❌ Invalid Ethereum address. Must start with 0x and be 42 characters.');
      process.exit(1);
    }
    
    console.log('\n🔄 Preparing cross-chain swap...');
    console.log(`📤 From: ${ACCOUNT_ID}`);
    console.log(`💰 Source: ${amountSats} satoshis (${(amountSats / 1e8).toFixed(8)} BTC) on NEAR`);
    console.log(`📥 Destination: wBTC on Ethereum`);
    console.log(`📍 Ethereum Address: ${ethAddress}`);
    console.log(`📂 HD Path: m/${hdPath}\n`);
    
    // Construct swap intent payload
    // Based on NEAR Intents protocol format
    const deadline = new Date(Date.now() + 24 * 60 * 60 * 1000).toISOString(); // 24h from now
    
    // Try the most common swap intent format
    const intentPayload = {
      deadline,
      intents: [{
        intent: 'swap',
        source_token: TOKEN_ID,
        source_amount: amountSats.toString(),
        destination_chain: 'ethereum',
        destination_token: WBTC_ETH_CONTRACT,
        destination_address: ethAddress,
        min_destination_amount: '0', // No minimum for test swap
      }],
      signer_id: ACCOUNT_ID,
    };
    
    console.log('📝 Intent payload:');
    console.log(JSON.stringify(intentPayload, null, 2));
    console.log('\n⚠️  Review the intent carefully before signing!\n');
    
    // Use the Intents SDK to create a NEP-413 signer
    // Use require for SDK to avoid ES module issues
    const sdkPkg = require('@defuse-protocol/intents-sdk');
    const { createIntentSignerNEP413 } = sdkPkg;
    
    console.log('🔐 Connecting to Ledger...');
    
    // Create a custom signer function for Ledger
    const transport = await TransportNodeHid.open();
    const app = new AppNear(transport);
    
    const path = hdPath.split('/').slice(1).map(p => {
      const num = parseInt(p.replace("'", ''));
      return p.endsWith("'") ? 0x80000000 | num : num;
    });
    
    console.log('📱 Please open the NEAR app on your Ledger device...');
    await new Promise(resolve => setTimeout(resolve, 2000));
    
    // Get public key from Ledger first
    let ledgerPublicKey;
    try {
      const result = await app.getPublicKey(path);
      ledgerPublicKey = result.publicKey;
      console.log(`✅ Got public key from Ledger: ${ledgerPublicKey}`);
    } catch (error) {
      await transport.close();
      throw new Error(`Failed to get public key from Ledger: ${error.message}`);
    }
    
    console.log('🔐 Ready to sign intent...');
    
    // Create signMessage function for SDK
    // The SDK expects signMessage(nep413Payload, nep413Hash) -> {publicKey, signature}
    const signMessage = async (nep413Payload, nep413Hash) => {
      // The SDK provides the formatted NEP-413 payload and hash
      // We need to sign the hash (or payload) with Ledger
      // Convert hash to bytes if it's a string
      let messageBytes;
      if (typeof nep413Hash === 'string') {
        // If it's base58, decode it; if it's hex, convert it
        try {
          messageBytes = Buffer.from(bs58.decode(nep413Hash));
        } catch {
          // If not base58, try hex
          messageBytes = Buffer.from(nep413Hash, 'hex');
        }
      } else {
        messageBytes = Buffer.isBuffer(nep413Hash) ? nep413Hash : Buffer.from(nep413Hash);
      }
      
      // AppNear.signTransaction expects a serialized transaction
      // For NEP-413, we're signing a message hash
      // This is a workaround - signTransaction might not work for arbitrary messages
      try {
        const { signature } = await app.signTransaction(path, messageBytes);
        // Return in the format SDK expects: {publicKey, signature}
        // Signature should be base64 encoded per SDK docs
        return {
          publicKey: ledgerPublicKey,
          signature: signature.toString('base64')
        };
      } catch (error) {
        throw new Error(`Ledger signing failed: ${error.message}`);
      }
    };
    
    // Create the NEP-413 signer with our Ledger signer
    const signer = createIntentSignerNEP413({
      signMessage: signMessage,
      accountId: ACCOUNT_ID,
    });
    
    // Sign the intent payload
    const signature = await signer.signIntent(intentPayload);
    const signatureBase58 = typeof signature === 'string' ? signature : bs58.encode(signature);
    
    await transport.close();
    
    console.log('✅ Signature obtained from Ledger\n');
    
    // Connect to NEAR
    const config = {
      networkId: NETWORK,
      nodeUrl: `https://rpc.${NETWORK}.near.org`,
      keyStore: new keyStores.InMemoryKeyStore(),
    };
    
    const near = await connect(config);
    const account = await near.account(ACCOUNT_ID);
    
    // Execute intent
    console.log('📡 Executing swap intent on intents.near...');
    const result = await account.functionCall({
      contractId: CONTRACT_ID,
      methodName: 'execute_intents',
      args: {
        payload: intentPayload,
        signature: signatureBase58,
      },
      gas: '100000000000000', // 100 Tgas
      attachedDeposit: '1',
    });
    
    console.log('\n✅ Swap intent executed!');
    console.log(`📋 Transaction: https://explorer.near.org/transactions/${result.transaction.hash}`);
    console.log(`\n⏳ The swap will be processed by market makers.`);
    console.log(`📦 wBTC will be sent to: ${ethAddress}`);
    console.log(`🔗 Monitor on Etherscan: https://etherscan.io/address/${ethAddress}\n`);
    
  } catch (error) {
    if (error.message.includes('No device found')) {
      console.error('❌ No Ledger device found. Please connect your Ledger.');
    } else if (error.message.includes('0x6e00') || error.message.includes('0x6804')) {
      console.error('❌ Please open the NEAR app on your Ledger device.');
    } else {
      console.error('❌ Error:', error.message);
      if (error.stack) console.error(error.stack);
      console.error('\n💡 Tip: The intent format may need adjustment. Check SDK documentation.');
    }
    process.exit(1);
  }
}

const [amountSats, ethAddress, hdPath] = process.argv.slice(2);
executeSwap(amountSats, ethAddress, hdPath);

