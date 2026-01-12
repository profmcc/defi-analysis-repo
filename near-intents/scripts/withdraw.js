#!/usr/bin/env node

/**
 * Withdraw BTC from NEAR Intents to a named NEAR account
 * Usage: node scripts/withdraw.js <receiver_id> <amount_sats> [hd-path]
 * Example: node scripts/withdraw.js alice.near 1000
 */

import TransportNodeHidPkg from '@ledgerhq/hw-transport-node-hid';
const TransportNodeHid = TransportNodeHidPkg.default || TransportNodeHidPkg;
import AppNearPkg from '@ledgerhq/hw-app-near';
const AppNear = AppNearPkg.default || AppNearPkg;
import { connect, transactions, utils, keyStores } from 'near-api-js';

const ACCOUNT_ID = 'f471d0b0f90593d85125f38aaf5458748d6f23fd5b437b844d293d8e87557070';
const CONTRACT_ID = 'intents.near';
const TOKEN_CONTRACT = 'btc.omft.near';
const NETWORK = 'mainnet';
const DEFAULT_HD_PATH = "44'/397'/0'/0'/1'";

async function getPublicKeyFromLedger(hdPath) {
  const transport = await TransportNodeHid.open();
  const app = new AppNear(transport);
  
  const path = hdPath.split('/').slice(1).map(p => {
    const num = parseInt(p.replace("'", ''));
    return p.endsWith("'") ? 0x80000000 | num : num;
  });
  
  const { publicKey } = await app.getPublicKey(path);
  await transport.close();
  
  return publicKey;
}

async function signTransactionWithLedger(transaction, hdPath) {
  const transport = await TransportNodeHid.open();
  const app = new AppNear(transport);
  
  const path = hdPath.split('/').slice(1).map(p => {
    const num = parseInt(p.replace("'", ''));
    return p.endsWith("'") ? 0x80000000 | num : num;
  });
  
  // Serialize transaction
  const serializedTx = transaction.encode();
  const { signature } = await app.signTransaction(path, serializedTx);
  
  await transport.close();
  return signature;
}

async function withdraw(receiverId, amountSats, hdPath = DEFAULT_HD_PATH) {
  try {
    if (!receiverId || !amountSats) {
      console.error('Usage: node scripts/withdraw.js <receiver_id> <amount_sats> [hd-path]');
      process.exit(1);
    }
    
    console.log('\n💸 Preparing withdrawal...');
    console.log(`📤 From: ${ACCOUNT_ID}`);
    console.log(`📥 To: ${receiverId}`);
    console.log(`💰 Amount: ${amountSats} satoshis (${(amountSats / 1e8).toFixed(8)} BTC)`);
    console.log(`📂 HD Path: m/${hdPath}\n`);
    
    // Connect to NEAR
    const config = {
      networkId: NETWORK,
      nodeUrl: `https://rpc.${NETWORK}.near.org`,
      keyStore: new keyStores.InMemoryKeyStore(),
    };
    
    const near = await connect(config);
    const account = await near.account(ACCOUNT_ID);
    
    // Get public key from Ledger
    console.log('🔐 Getting public key from Ledger...');
    const publicKeyHex = await getPublicKeyFromLedger(hdPath);
    const publicKey = utils.PublicKey.fromString(`ed25519:${publicKeyHex}`);
    
    // Get account state
    const accessKey = await account.findAccessKey();
    const block = await account.connection.provider.block({ finality: 'final' });
    
    // Create transaction
    const transaction = transactions.createTransaction(
      ACCOUNT_ID,
      publicKey,
      CONTRACT_ID,
      accessKey.nonce + 1,
      [
        transactions.functionCall(
          'ft_withdraw',
          {
            token: TOKEN_CONTRACT,
            receiver_id: receiverId,
            amount: amountSats.toString(),
          },
          100000000000000, // 100 Tgas
          utils.format.parseNearAmount('0.000000000000000000000001'), // 1 yoctoNEAR
        ),
      ],
      utils.serialize.base_decode(block.header.hash),
    );
    
    // Sign with Ledger
    console.log('🔐 Please confirm transaction on your Ledger device...');
    const signature = await signTransactionWithLedger(transaction, hdPath);
    
    // Add signature to transaction
    transaction.signature = signature;
    
    // Send transaction
    console.log('📡 Sending transaction...');
    const result = await account.connection.provider.sendTransaction(transaction);
    
    console.log('\n✅ Withdrawal executed!');
    console.log(`📋 Transaction: https://explorer.near.org/transactions/${result.transaction.hash}\n`);
    
  } catch (error) {
    if (error.message.includes('No device found')) {
      console.error('❌ No Ledger device found. Please connect your Ledger.');
    } else if (error.message.includes('0x6e00') || error.message.includes('0x6804')) {
      console.error('❌ Please open the NEAR app on your Ledger device.');
    } else {
      console.error('❌ Error:', error.message);
      if (error.stack) console.error(error.stack);
    }
    process.exit(1);
  }
}

const [receiverId, amountSats, hdPath] = process.argv.slice(2);
withdraw(receiverId, amountSats, hdPath);

