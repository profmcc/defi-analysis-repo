#!/usr/bin/env node

/**
 * Generate swap intent payload for manual submission
 * SAFETY: This script uses a TINY test amount (1000 satoshis = 0.00001 BTC)
 * Usage: node scripts/generate-swap-intent.js <eth_address>
 */

const ACCOUNT_ID = 'f471d0b0f90593d85125f38aaf5458748d6f23fd5b437b844d293d8e87557070';
const TOKEN_ID = 'nep141:btc.omft.near';
const WBTC_ETH_CONTRACT = '0x2260FAC5E5542a773Aa44fBCfeDf7C193bc2C599';

// ============================================================================
// SAFETY: VERY SMALL TEST AMOUNT - HARDCODED TO PREVENT ACCIDENTS
// ============================================================================
// DO NOT MODIFY THIS AMOUNT - IT IS SET TO A TINY TEST VALUE
// Amount: 1000 satoshis = 0.00001 BTC = ~$0.50 USD
// ============================================================================
const TEST_AMOUNT_SATS = 1000; // DO NOT CHANGE - SAFETY LOCK
const MAX_SAFE_AMOUNT_SATS = 10000; // Maximum allowed: 0.0001 BTC
const BTC_DECIMALS = 8;
const TEST_AMOUNT_BTC = TEST_AMOUNT_SATS / Math.pow(10, BTC_DECIMALS);

// Safety check: Ensure amount hasn't been accidentally modified
if (TEST_AMOUNT_SATS > MAX_SAFE_AMOUNT_SATS) {
  console.error('\n❌ SAFETY ERROR: Amount exceeds safe limit!');
  console.error(`   Current: ${TEST_AMOUNT_SATS} satoshis`);
  console.error(`   Maximum: ${MAX_SAFE_AMOUNT_SATS} satoshis`);
  console.error('   This script is locked to small test amounts only.\n');
  process.exit(1);
}

function validateEthereumAddress(address) {
  if (!address) return false;
  if (!address.startsWith('0x')) return false;
  if (address.length !== 42) return false;
  if (!/^0x[0-9a-fA-F]{40}$/.test(address)) return false;
  return true;
}

function main() {
  const ethAddress = process.argv[2];
  
  console.log('\n' + '='.repeat(70));
  console.log('🔒 NEAR INTENTS SWAP - INTENT PAYLOAD GENERATOR');
  console.log('='.repeat(70));
  console.log('\n⚠️  SAFETY CHECKS:');
  console.log(`   ✅ Amount: ${TEST_AMOUNT_SATS} satoshis`);
  console.log(`   ✅ Amount: ${TEST_AMOUNT_BTC.toFixed(8)} BTC`);
  console.log(`   ✅ This is a TINY test amount (0.00001 BTC)`);
  console.log(`   ✅ Equivalent to ~$0.50 USD at current prices`);
  console.log('\n');
  
  // Validate input
  if (!ethAddress) {
    console.error('❌ ERROR: Ethereum address required');
    console.error('\nUsage: node scripts/generate-swap-intent.js <eth_address>');
    console.error('Example: node scripts/generate-swap-intent.js 0x90A48D5CF7343B08dA12E067680B4C6dbfE551Be\n');
    process.exit(1);
  }
  
  if (!validateEthereumAddress(ethAddress)) {
    console.error('❌ ERROR: Invalid Ethereum address');
    console.error(`   Received: ${ethAddress}`);
    console.error('   Must start with 0x and be 42 characters long\n');
    process.exit(1);
  }
  
  // Triple check the amount
  console.log('🔍 TRIPLE-CHECKING AMOUNT:');
  console.log(`   1. Satoshis: ${TEST_AMOUNT_SATS}`);
  console.log(`   2. BTC: ${TEST_AMOUNT_BTC.toFixed(8)}`);
  console.log(`   3. USD equivalent: ~$${(TEST_AMOUNT_BTC * 50000).toFixed(2)} (approx)`);
  console.log(`   ✅ Amount confirmed: ${TEST_AMOUNT_SATS} satoshis = ${TEST_AMOUNT_BTC.toFixed(8)} BTC\n`);
  
  // Calculate deadline (24 hours from now)
  const deadline = new Date(Date.now() + 24 * 60 * 60 * 1000).toISOString();
  
  // Construct intent payload
  const intentPayload = {
    deadline: deadline,
    intents: [{
      intent: 'swap',
      source_token: TOKEN_ID,
      source_amount: TEST_AMOUNT_SATS.toString(),
      destination_chain: 'ethereum',
      destination_token: WBTC_ETH_CONTRACT,
      destination_address: ethAddress,
      min_destination_amount: '0',
    }],
    signer_id: ACCOUNT_ID,
  };
  
  console.log('📋 SWAP DETAILS:');
  console.log(`   From Account: ${ACCOUNT_ID}`);
  console.log(`   Source Token: ${TOKEN_ID}`);
  console.log(`   Source Amount: ${TEST_AMOUNT_SATS} satoshis (${TEST_AMOUNT_BTC.toFixed(8)} BTC)`);
  console.log(`   Destination Chain: Ethereum`);
  console.log(`   Destination Token: wBTC (${WBTC_ETH_CONTRACT})`);
  console.log(`   Destination Address: ${ethAddress}`);
  console.log(`   Deadline: ${deadline}`);
  console.log('\n');
  
  // Final safety warning
  console.log('⚠️  FINAL SAFETY CHECK:');
  console.log(`   Amount: ${TEST_AMOUNT_SATS} satoshis = ${TEST_AMOUNT_BTC.toFixed(8)} BTC`);
  console.log(`   This is ${TEST_AMOUNT_BTC * 100000000} satoshis`);
  console.log(`   This is ${(TEST_AMOUNT_BTC * 100).toFixed(6)}% of 1 BTC`);
  console.log(`   ✅ CONFIRMED: This is a tiny test amount\n`);
  
  // Output the payload
  console.log('='.repeat(70));
  console.log('📦 INTENT PAYLOAD (Copy this):');
  console.log('='.repeat(70));
  console.log(JSON.stringify(intentPayload, null, 2));
  console.log('='.repeat(70));
  console.log('\n');
  
  // Instructions
  console.log('📝 NEXT STEPS:');
  console.log('   1. Copy the intent payload above');
  console.log('   2. Go to a NEAR Intents web interface (e.g., https://intents.near.org)');
  console.log('   3. Connect your Ledger wallet');
  console.log('   4. Paste the intent payload and sign with your Ledger');
  console.log('   5. Submit the signed intent');
  console.log('\n');
  console.log('🔗 Useful Links:');
  console.log('   - NEAR Intents Docs: https://docs.near-intents.org');
  console.log('   - NEAR Explorer: https://explorer.near.org');
  console.log('   - Etherscan (to check wBTC arrival): https://etherscan.io/address/' + ethAddress);
  console.log('\n');
  console.log('✅ Intent payload generated successfully!');
  console.log(`   Amount: ${TEST_AMOUNT_SATS} satoshis (${TEST_AMOUNT_BTC.toFixed(8)} BTC)\n`);
}

main();

