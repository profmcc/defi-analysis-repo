#!/usr/bin/env node

/**
 * Transfer BTC within NEAR Intents using NEP-413 signing
 * Usage: node scripts/transfer.js <receiver_id> <amount_sats> [hd-path]
 * Example: node scripts/transfer.js alice.near 1000
 */

import TransportNodeHidPkg from '@ledgerhq/hw-transport-node-hid';
const TransportNodeHid = TransportNodeHidPkg.default || TransportNodeHidPkg;
import AppNearPkg from '@ledgerhq/hw-app-near';
const AppNear = AppNearPkg.default || AppNearPkg;
import { connect, keyStores } from 'near-api-js';
import { serialize } from 'borsh';
import bs58 from 'bs58';

const ACCOUNT_ID = 'f471d0b0f90593d85125f38aaf5458748d6f23fd5b437b844d293d8e87557070';
const CONTRACT_ID = 'intents.near';
const TOKEN_ID = 'nep141:btc.omft.near';
const NETWORK = 'mainnet';
const DEFAULT_HD_PATH = "44'/397'/0'/0'/1'";

// NEP-413 message structure
class NEP413Message {
  constructor(message) {
    this.message = message;
  }
}

const NEP413MessageSchema = new Map([
  [NEP413Message, {
    kind: 'struct',
    fields: [
      ['message', 'string'],
    ],
  }],
]);

function hexToAccountId(hexKey) {
  const keyHex = hexKey.replace(/^ed25519:/, '');
  return Buffer.from(keyHex, 'hex').toString('hex');
}

async function signWithLedger(message, hdPath) {
  const transport = await TransportNodeHid.open();
  const app = new AppNear(transport);
  
  const path = hdPath.split('/').slice(1).map(p => {
    const num = parseInt(p.replace("'", ''));
    return p.endsWith("'") ? 0x80000000 | num : num;
  });
  
  const messageBytes = Buffer.from(message, 'utf-8');
  const { signature } = await app.sign(path, messageBytes);
  
  await transport.close();
  return signature;
}

async function executeTransfer(receiverId, amountSats, hdPath = DEFAULT_HD_PATH) {
  try {
    if (!receiverId || !amountSats) {
      console.error('Usage: node scripts/transfer.js <receiver_id> <amount_sats> [hd-path]');
      process.exit(1);
    }
    
    console.log('\n🔄 Preparing transfer...');
    console.log(`📤 From: ${ACCOUNT_ID}`);
    console.log(`📥 To: ${receiverId}`);
    console.log(`💰 Amount: ${amountSats} satoshis (${(amountSats / 1e8).toFixed(8)} BTC)`);
    console.log(`📂 HD Path: m/${hdPath}\n`);
    
    // Construct intent payload
    const deadline = new Date(Date.now() + 24 * 60 * 60 * 1000).toISOString(); // 24h from now
    const intentPayload = {
      deadline,
      intents: [{
        intent: 'transfer',
        receiver_id: receiverId,
        tokens: {
          [TOKEN_ID]: amountSats.toString(),
        },
      }],
      signer_id: ACCOUNT_ID,
    };
    
    // Create NEP-413 message
    const message = JSON.stringify(intentPayload);
    console.log('📝 Intent payload:');
    console.log(JSON.stringify(intentPayload, null, 2));
    console.log('\n');
    
    // Sign with Ledger
    console.log('🔐 Please confirm on your Ledger device...');
    const signature = await signWithLedger(message, hdPath);
    const signatureBase58 = bs58.encode(signature);
    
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
    console.log('📡 Executing intent on intents.near...');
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
    
    console.log('\n✅ Transfer executed!');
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
executeTransfer(receiverId, amountSats, hdPath);

