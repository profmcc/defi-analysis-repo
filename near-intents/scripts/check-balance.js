#!/usr/bin/env node

/**
 * Check BTC balance on NEAR Intents protocol
 * Usage: node scripts/check-balance.js
 */

import { connect, Contract, keyStores } from 'near-api-js';

const ACCOUNT_ID = 'f471d0b0f90593d85125f38aaf5458748d6f23fd5b437b844d293d8e87557070';
const CONTRACT_ID = 'intents.near';
const TOKEN_ID = 'nep141:btc.omft.near';
const NETWORK = 'mainnet';

async function checkBalance() {
  try {
    const config = {
      networkId: NETWORK,
      nodeUrl: `https://rpc.${NETWORK}.near.org`,
      keyStore: new keyStores.InMemoryKeyStore(),
    };
    
    const near = await connect(config);
    const account = await near.account(ACCOUNT_ID);
    
    const contract = new Contract(account, CONTRACT_ID, {
      viewMethods: ['mt_batch_balance_of'],
      changeMethods: [],
    });
    
    console.log(`\n🔍 Checking balance for account: ${ACCOUNT_ID}`);
    console.log(`📦 Token: ${TOKEN_ID}\n`);
    
    const result = await contract.mt_batch_balance_of({
      account_id: ACCOUNT_ID,
      token_ids: [TOKEN_ID],
    });
    
    if (result && result.length > 0) {
      const balance = result[0];
      const balanceBtc = (BigInt(balance) / BigInt(10 ** 8)).toString();
      const balanceSats = (BigInt(balance) % BigInt(10 ** 8)).toString();
      
      console.log(`✅ Balance: ${balance} satoshis`);
      console.log(`   = ${balanceBtc}.${balanceSats.padStart(8, '0')} BTC\n`);
    } else {
      console.log('❌ No balance found\n');
    }
  } catch (error) {
    console.error('❌ Error checking balance:', error.message);
    process.exit(1);
  }
}

checkBalance();

