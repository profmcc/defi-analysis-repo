#!/usr/bin/env node

/**
 * Query intents.near contract events to identify ShapeShift transactions
 * 
 * This script queries the intents.near contract for executed intents
 * and matches them with deposits to the ShapeShift account.
 * 
 * Usage: node scripts/query-intents-events.js [options]
 */

import { connect, keyStores } from 'near-api-js';

const SHAPESHIFT_ACCOUNT = 'f471d0b0f90593d85125f38aaf5458748d6f23fd5b437b844d293d8e87557070';
const CONTRACT_ID = 'intents.near';
const NETWORK = 'mainnet';
const NEAR_RPC_URL = `https://rpc.${NETWORK}.near.org`;

/**
 * Query contract state for executed intents
 */
async function queryExecutedIntents() {
  console.log(`\n🔍 Querying intents.near contract for executed intents...`);
  console.log(`   Contract: ${CONTRACT_ID}`);
  console.log(`   Signer: ${SHAPESHIFT_ACCOUNT}\n`);

  try {
    const config = {
      networkId: NETWORK,
      nodeUrl: NEAR_RPC_URL,
      keyStore: new keyStores.InMemoryKeyStore(),
    };

    const near = await connect(config);
    const contract = await near.account(CONTRACT_ID);

    // Try to query for intents executed by our account
    // Note: This depends on the contract's view methods
    // Common methods: get_executed_intents, get_intent_history, etc.

    console.log('📡 Attempting to query contract state...\n');

    // Method 1: Try to get intent history
    try {
      const result = await contract.viewFunction({
        contractId: CONTRACT_ID,
        methodName: 'get_intent_history',
        args: {
          account_id: SHAPESHIFT_ACCOUNT,
        },
      });
      console.log('✅ Found intent history via get_intent_history');
      return result;
    } catch (e) {
      console.log('   ⚠️  get_intent_history not available');
    }

    // Method 2: Try to get executed intents
    try {
      const result = await contract.viewFunction({
        contractId: CONTRACT_ID,
        methodName: 'get_executed_intents',
        args: {
          signer_id: SHAPESHIFT_ACCOUNT,
        },
      });
      console.log('✅ Found executed intents via get_executed_intents');
      return result;
    } catch (e) {
      console.log('   ⚠️  get_executed_intents not available');
    }

    // Method 3: Query recent transactions that called execute_intents
    console.log('   📡 Querying recent transactions to intents.near...');
    return await queryRecentIntentsTransactions();

  } catch (error) {
    console.error(`❌ Error querying contract: ${error.message}`);
    throw error;
  }
}

/**
 * Query recent transactions to intents.near contract
 */
async function queryRecentIntentsTransactions() {
  try {
    // Use NEAR Blocks API to get transactions
    const url = `https://api.nearblocks.io/v1/account/${CONTRACT_ID}/txns?page=1&per_page=100`;
    
    const response = await fetch(url, {
      headers: { 'Accept': 'application/json' },
    });

    if (!response.ok) {
      throw new Error(`HTTP ${response.status}`);
    }

    const data = await response.json();
    const transactions = data.txns || [];

    // Filter for transactions from ShapeShift account
    const shapeshiftIntents = transactions.filter(tx => {
      return tx.signer_id === SHAPESHIFT_ACCOUNT &&
             tx.actions?.some(action => {
               if (action.kind === 'FunctionCall') {
                 return action.FunctionCall?.method_name === 'execute_intents';
               }
               return false;
             });
    });

    console.log(`✅ Found ${shapeshiftIntents.length} intent executions from ShapeShift account\n`);
    return shapeshiftIntents;

  } catch (error) {
    console.error(`❌ Error querying transactions: ${error.message}`);
    return [];
  }
}

/**
 * Parse intent payload from transaction
 */
function parseIntentPayload(tx) {
  const intentActions = tx.actions?.filter(action => 
    action.kind === 'FunctionCall' && 
    action.FunctionCall?.method_name === 'execute_intents'
  );

  if (intentActions.length === 0) return null;

  const action = intentActions[0];
  const args = action.FunctionCall?.args;

  if (!args) return null;

  try {
    // Args might be base64 encoded JSON
    const decoded = Buffer.from(args, 'base64').toString('utf-8');
    const payload = JSON.parse(decoded);
    return payload;
  } catch (e) {
    // Try direct JSON parse
    try {
      return JSON.parse(args);
    } catch (e2) {
      return { raw_args: args };
    }
  }
}

/**
 * Main execution
 */
async function main() {
  console.log('='.repeat(70));
  console.log('🔍 SHAPESHIFT INTENTS QUERY - NEAR INTENTS');
  console.log('='.repeat(70));
  console.log(`\nTarget Account: ${SHAPESHIFT_ACCOUNT}`);
  console.log(`Contract: ${CONTRACT_ID}`);
  console.log(`Network: ${NETWORK}\n`);

  try {
    const intents = await queryExecutedIntents();

    if (!intents || intents.length === 0) {
      console.log('\n⚠️  No intents found.');
      console.log('\n💡 Alternative approaches:');
      console.log('   1. Check NEAR Explorer for transactions:');
      console.log(`      https://explorer.near.org/accounts/${SHAPESHIFT_ACCOUNT}`);
      console.log('   2. Query contract events using NEAR Indexer');
      console.log('   3. Check transaction receipts for intent execution logs');
      return;
    }

    console.log(`\n✅ Found ${intents.length} ShapeShift intent transactions\n`);
    console.log('='.repeat(70));
    console.log('INTENT TRANSACTIONS');
    console.log('='.repeat(70));

    for (const intent of intents) {
      const payload = parseIntentPayload(intent);
      const hash = intent.hash || intent.transaction_hash;
      const timestamp = intent.block_timestamp 
        ? new Date(parseInt(intent.block_timestamp) / 1e6).toISOString()
        : 'N/A';

      console.log(`\n📋 Transaction: ${hash}`);
      console.log(`   Timestamp: ${timestamp}`);
      console.log(`   Status: ${intent.status || 'N/A'}`);

      if (payload) {
        console.log(`   Intent Payload:`);
        if (payload.intents) {
          for (const intentItem of payload.intents) {
            console.log(`     - Intent: ${intentItem.intent}`);
            if (intentItem.source_token) {
              console.log(`       Source: ${intentItem.source_amount} ${intentItem.source_token}`);
            }
            if (intentItem.destination_chain) {
              console.log(`       Destination: ${intentItem.destination_chain}`);
              if (intentItem.destination_address) {
                console.log(`       Address: ${intentItem.destination_address}`);
              }
            }
          }
        }
      }

      console.log(`   🔗 Explorer: https://explorer.near.org/transactions/${hash}`);
    }

    console.log('\n' + '='.repeat(70));
    console.log(`\n📊 Summary: ${intents.length} ShapeShift intent transactions found`);

  } catch (error) {
    console.error('\n❌ Error:', error.message);
    if (error.stack) console.error(error.stack);
    process.exit(1);
  }
}

main();
