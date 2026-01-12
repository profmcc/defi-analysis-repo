#!/usr/bin/env node

/**
 * Verify Ledger connection and get public key
 * Usage: node scripts/verify-ledger.js [hd-path]
 * Default HD path: m/44'/397'/0'/0'/1'
 */

import { createRequire } from 'module';
const require = createRequire(import.meta.url);

// Use require for CommonJS packages - handle both default and named exports
const TransportNodeHidModule = require('@ledgerhq/hw-transport-node-hid');
const AppNearModule = require('@ledgerhq/hw-app-near');
const bs58 = require('bs58');

// Get the default export (which is the class/function)
const TransportNodeHid = TransportNodeHidModule.default || TransportNodeHidModule;
const AppNear = AppNearModule.default || AppNearModule;

const ACCOUNT_ID = 'f471d0b0f90593d85125f38aaf5458748d6f23fd5b437b844d293d8e87557070';
const DEFAULT_HD_PATH = "44'/397'/0'/0'/1'";

function publicKeyToAccountId(publicKey) {
  // Remove 'ed25519:' prefix if present
  const keyBase58 = publicKey.replace(/^ed25519:/, '');
  // Decode base58 to get the raw public key bytes
  const decoded = bs58.decode(keyBase58);
  // Convert to hex (this is the account ID for implicit accounts)
  return Buffer.from(decoded).toString('hex');
}

async function verifyLedger(hdPath = DEFAULT_HD_PATH) {
  try {
    console.log('\n🔐 Connecting to Ledger...');
    console.log(`📂 HD Path: m/${hdPath}\n`);
    
    // TransportNodeHid.open() is a static method
    let transport;
    try {
      console.log('   Opening transport...');
      transport = await TransportNodeHid.open();
      console.log('   ✅ Transport opened');
    } catch (error) {
      console.error('❌ Failed to open Ledger transport:', error.message);
      console.error('   Make sure your Ledger is connected and unlocked.');
      throw error;
    }
    
    console.log('   Creating AppNear instance...');
    const app = new AppNear(transport);
    console.log('   ✅ AppNear created');
    
    console.log('✅ Ledger connected!');
    console.log('📱 Please open the NEAR app on your Ledger device...\n');
    
    // Wait a moment for user to open the app
    await new Promise(resolve => setTimeout(resolve, 2000));
    
    const path = hdPath.split('/').slice(1).map(p => {
      const num = parseInt(p.replace("'", ''));
      return p.endsWith("'") ? 0x80000000 | num : num;
    });
    
    console.log('   Getting public key from Ledger...');
    console.log('   Path:', path);
    let publicKey;
    try {
      const result = await app.getPublicKey(path);
      publicKey = result.publicKey;
      console.log('   ✅ Got public key');
    } catch (error) {
      console.error('   ❌ Error getting public key:', error.message);
      await transport.close();
      throw error;
    }
    
    console.log(`🔑 Public Key: ${publicKey}`);
    
    // Convert public key to account ID format
    const accountIdFromKey = publicKeyToAccountId(publicKey);
    console.log(`🆔 Account ID from key: ${accountIdFromKey}`);
    console.log(`🎯 Expected Account ID: ${ACCOUNT_ID}`);
    
    if (accountIdFromKey.toLowerCase() === ACCOUNT_ID.toLowerCase()) {
      console.log('\n✅ MATCH! This HD path corresponds to your account.\n');
    } else {
      console.log('\n❌ MISMATCH! Try a different HD path:');
      console.log('   m/44\'/397\'/0\'/0\'/0\'');
      console.log('   m/44\'/397\'/0\'/0\'/2\'');
      console.log('   m/44\'/397\'/0\'/0\'/3\'\n');
    }
    
    await transport.close();
  } catch (error) {
    if (error.message.includes('No device found')) {
      console.error('❌ No Ledger device found. Please connect your Ledger.');
    } else if (error.message.includes('0x6e00') || error.message.includes('0x6804')) {
      console.error('❌ Please open the NEAR app on your Ledger device.');
    } else {
      console.error('❌ Error:', error.message);
    }
    process.exit(1);
  }
}

const hdPath = process.argv[2] || DEFAULT_HD_PATH;
verifyLedger(hdPath);

