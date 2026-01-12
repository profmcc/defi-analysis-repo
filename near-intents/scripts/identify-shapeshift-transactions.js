#!/usr/bin/env node

/**
 * Identify ShapeShift transactions on NEAR Intents
 * 
 * ShapeShift transactions are identified by:
 * 1. Token deposits TO the ShapeShift account: f471d0b0f90593d85125f38aaf5458748d6f23fd5b437b844d293d8e87557070
 * 2. Transactions that interact with intents.near contract
 * 3. Swap intents that were executed
 * 
 * Usage: node scripts/identify-shapeshift-transactions.js [options]
 * Options:
 *   --from-date YYYY-MM-DD    Start date (default: 30 days ago)
 *   --to-date YYYY-MM-DD      End date (default: today)
 *   --output csv              Output format (csv, json, table)
 */

import { connect, keyStores } from 'near-api-js';
import fs from 'fs';
import path from 'path';

const SHAPESHIFT_ACCOUNT = 'f471d0b0f90593d85125f38aaf5458748d6f23fd5b437b844d293d8e87557070';
const CONTRACT_ID = 'intents.near';
const NETWORK = 'mainnet';
const NEAR_RPC_URL = `https://rpc.${NETWORK}.near.org`;

// Common token contracts on NEAR
const KNOWN_TOKENS = {
  'btc.omft.near': 'BTC',
  'usdc.omft.near': 'USDC',
  'usdt.omft.near': 'USDT',
  'eth.omft.near': 'ETH',
};

/**
 * Query NEAR RPC for account transactions
 */
async function queryAccountTransactions(accountId, fromDate, toDate) {
  console.log(`\n🔍 Querying NEAR blockchain for transactions...`);
  console.log(`   Account: ${accountId}`);
  console.log(`   Date range: ${fromDate} to ${toDate}`);
  console.log(`   RPC: ${NEAR_RPC_URL}\n`);

  try {
    // Query recent transactions using NEAR RPC
    // Note: NEAR RPC doesn't have direct date filtering, so we'll get recent transactions
    const response = await fetch(`${NEAR_RPC_URL}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        jsonrpc: '2.0',
        id: 'dontcare',
        method: 'query',
        params: {
          request_type: 'view_account',
          finality: 'final',
          account_id: accountId,
        },
      }),
    });

    const accountData = await response.json();
    
    if (accountData.error) {
      throw new Error(accountData.error.message);
    }

    console.log(`✅ Account found: ${accountId}`);
    console.log(`   Balance: ${(parseInt(accountData.result.amount) / 1e24).toFixed(4)} NEAR`);
    
    // Now query transaction history
    // NEAR Explorer API or Indexer would be better, but we'll use RPC
    return await queryTransactionHistory(accountId);
    
  } catch (error) {
    console.error(`❌ Error querying account: ${error.message}`);
    throw error;
  }
}

/**
 * Query transaction history using NEAR RPC
 * Note: This is a simplified version - for production, use NEAR Indexer or Explorer API
 */
async function queryTransactionHistory(accountId) {
  console.log(`\n📡 Querying transaction history...`);
  
  // NEAR RPC doesn't have a direct "get all transactions" endpoint
  // We need to use NEAR Explorer API or Indexer
  // For now, let's try the experimental tx_history RPC method
  
  try {
    // Try using NEAR Explorer API (public, no auth required)
    const explorerUrl = `https://api.nearblocks.io/v1/account/${accountId}/txns`;
    
    console.log(`   Using NEAR Blocks API: ${explorerUrl}`);
    
    const response = await fetch(explorerUrl, {
      headers: {
        'Accept': 'application/json',
      },
    });

    if (!response.ok) {
      throw new Error(`HTTP ${response.status}: ${response.statusText}`);
    }

    const data = await response.json();
    
    if (data.error) {
      throw new Error(data.error);
    }

    console.log(`✅ Retrieved ${data.txns?.length || 0} transactions`);
    return data.txns || [];
    
  } catch (error) {
    console.warn(`⚠️  NEAR Blocks API failed: ${error.message}`);
    console.log(`   Falling back to manual transaction lookup...`);
    
    // Fallback: return empty array and suggest manual lookup
    return [];
  }
}

/**
 * Filter transactions to identify ShapeShift deposits
 * ShapeShift transactions are deposits TO the account (incoming transfers)
 */
function identifyShapeShiftTransactions(transactions) {
  console.log(`\n🔎 Analyzing transactions for ShapeShift deposits...\n`);
  console.log(`   Looking for deposits TO: ${SHAPESHIFT_ACCOUNT}`);
  console.log(`   Total transactions to analyze: ${transactions.length}\n`);
  
  const shapeshiftTxs = [];
  
  for (const tx of transactions) {
    // For deposits TO our account, we need to check:
    // 1. Token transfers where receiver_id is our account
    // 2. Transactions where the account receives tokens (even if contract is receiver_id)
    
    const receiverId = tx.receiver_id || tx.receiver_account_id || tx.receiver;
    // NEAR Blocks API uses predecessor_account_id for the sender
    const signerId = tx.signer_id || tx.signer_account_id || tx.signer || 
                    tx.predecessor_account_id || tx.sender_id || tx.sender_account_id;
    
    // Check if this is a deposit TO our account
    // Deposits can come in two forms:
    // 1. Direct transfer: receiver_id = SHAPESHIFT_ACCOUNT
    // 2. Token transfer via contract: receiver_id = token contract, but args contain our account
    
    let isDepositToShapeShift = false;
    let depositDetails = null;
    
    // Check actions for token transfers
    if (tx.actions) {
      for (const action of tx.actions) {
        // FunctionCall actions (token transfers)
        // NEAR Blocks API uses action.method for method name
        const methodName = action.method || action.FunctionCall?.method_name || 
                          (action.kind === 'FunctionCall' ? action.method_name : null);
        
        // Token transfer methods
        if (methodName === 'ft_transfer' || methodName === 'ft_transfer_call') {
          // Parse args to find receiver
          // Args can be in different formats: base64 string, JSON string, or object
          let args = null;
          
          // Try to get args from different possible locations
          const argsSource = action.args || action.FunctionCall?.args || 
                            (action.kind === 'FunctionCall' ? action.args : null);
          
          if (argsSource) {
            try {
              if (typeof argsSource === 'string') {
                // Try base64 decode first (most common)
                try {
                  const decoded = Buffer.from(argsSource, 'base64').toString('utf-8');
                  args = JSON.parse(decoded);
                } catch (e1) {
                  // If base64 fails, try direct JSON parse
                  try {
                    args = JSON.parse(argsSource);
                  } catch (e2) {
                    // If both fail, args might be a plain string (unlikely but handle it)
                    console.warn(`Could not parse args for ${methodName}: ${e2.message}`);
                  }
                }
              } else if (typeof argsSource === 'object') {
                // Args might already be an object
                args = argsSource;
              }
              
              // Check if receiver_id in args matches our account
              if (args && args.receiver_id === SHAPESHIFT_ACCOUNT) {
                isDepositToShapeShift = true;
                depositDetails = {
                  type: 'token_transfer',
                  method: methodName,
                  token_contract: receiverId, // The contract that received the call (token contract)
                  amount: args.amount || args.amount_str || '0',
                  from: signerId,
                  to: SHAPESHIFT_ACCOUNT,
                };
                break;
              }
            } catch (e) {
              // Args parsing failed - log for debugging but continue
              console.warn(`Error parsing args for ${methodName}: ${e.message}`);
            }
          }
        }
        
        // Transfer actions (NEAR transfers)
        if (action.kind === 'Transfer' || action.Transfer) {
          const transfer = action.Transfer || action;
          // If receiver is our account, it's a deposit
          if (receiverId === SHAPESHIFT_ACCOUNT) {
            isDepositToShapeShift = true;
            depositDetails = {
              type: 'near_transfer',
              amount: transfer.deposit || transfer.amount,
              from: signerId,
              to: SHAPESHIFT_ACCOUNT,
            };
            break;
          }
        }
      }
    }
    
    // Also check if receiver_id directly matches our account
    // Look for TRANSFER actions with deposit amounts (check again with different format)
    if (receiverId === SHAPESHIFT_ACCOUNT && !isDepositToShapeShift) {
      // Check actions for TRANSFER with deposit
      for (const action of tx.actions || []) {
        if (action.action === 'TRANSFER' || action.kind === 'Transfer') {
          let deposit = action.deposit || action.Transfer?.deposit || action.amount;
          
          // Handle scientific notation
          if (typeof deposit === 'string' && deposit.includes('e')) {
            deposit = parseFloat(deposit).toString();
          } else if (typeof deposit === 'number') {
            deposit = deposit.toString();
          }
          
          if (deposit && parseFloat(deposit) > 0) {
            isDepositToShapeShift = true;
            depositDetails = {
              type: 'near_transfer',
              amount: deposit,
              from: signerId,
              to: SHAPESHIFT_ACCOUNT,
            };
            break;
          }
        }
      }
      
      // If still no deposit found, mark as direct_deposit (might be account creation, etc.)
      if (!isDepositToShapeShift) {
        isDepositToShapeShift = true;
        depositDetails = {
          type: 'direct_deposit',
          from: signerId,
          to: SHAPESHIFT_ACCOUNT,
        };
      }
    }
    
    // Check if transaction involves intents.near contract (intent execution)
    const involvesIntents = receiverId === CONTRACT_ID || 
                          tx.actions?.some(action => {
                            const fc = action.FunctionCall || action;
                            return fc?.method_name === 'execute_intents';
                          });
    
    if (isDepositToShapeShift || (involvesIntents && signerId === SHAPESHIFT_ACCOUNT)) {
      shapeshiftTxs.push({
        hash: tx.hash || tx.transaction_hash || tx.txhash,
        timestamp: tx.block_timestamp 
          ? new Date(parseInt(tx.block_timestamp) / 1e6).toISOString() 
          : (tx.block?.timestamp ? new Date(parseInt(tx.block.timestamp) / 1e6).toISOString() : null),
        from: signerId || tx.predecessor_account_id || 'UNKNOWN',
        to: receiverId || tx.receiver_account_id || SHAPESHIFT_ACCOUNT,
        actions: tx.actions || [],
        status: tx.status || tx.status_value || 'Success',
        block_height: tx.block_height || tx.block?.height,
        involves_intents: involvesIntents,
        is_deposit: isDepositToShapeShift,
        deposit_details: depositDetails,
      });
    }
  }
  
  console.log(`   Found ${shapeshiftTxs.length} potential ShapeShift transactions\n`);
  return shapeshiftTxs;
}

/**
 * Extract token transfer details from transaction
 */
function extractTokenDetails(tx) {
  const details = {
    token: null,
    amount: null,
    from_address: null,
    to_address: null,
    method: null,
  };
  
  // Use deposit_details if available (from improved identification)
  if (tx.deposit_details) {
    details.token = tx.deposit_details.token_contract || 
                   (tx.deposit_details.type === 'near_transfer' ? 'NEAR' : tx.deposit_details.type);
    details.amount = tx.deposit_details.amount;
    details.from_address = tx.deposit_details.from;
    details.to_address = tx.deposit_details.to;
    details.method = tx.deposit_details.method || tx.deposit_details.type;
    
    // If amount is missing but we have actions, try to extract from actions
    if (!details.amount && tx.actions) {
      for (const action of tx.actions) {
        if (action.action === 'TRANSFER' || action.kind === 'Transfer') {
          const deposit = action.deposit || action.Transfer?.deposit;
          if (deposit) {
            details.amount = deposit.toString();
            break;
          }
        }
      }
    }
    
    return details;
  }
  
  // Otherwise, parse from actions
  for (const action of tx.actions || []) {
    // Handle different action formats
    const actionKind = action.kind || action.type;
    const fc = action.FunctionCall || action.function_call || action;
    
    if (actionKind === 'FunctionCall' || fc.method_name) {
      const methodName = fc.method_name || action.method_name;
      details.method = methodName;
      
      // Parse args if available
      let args = null;
      if (fc.args) {
        try {
          // Try base64 decode first
          if (typeof fc.args === 'string') {
            try {
              args = JSON.parse(Buffer.from(fc.args, 'base64').toString('utf-8'));
            } catch (e1) {
              // Try direct JSON parse
              try {
                args = JSON.parse(fc.args);
              } catch (e2) {
                // Args might be already an object
                args = fc.args;
              }
            }
          } else {
            args = fc.args;
          }
        } catch (e) {
          // Args parsing failed
        }
      }
      
      if (methodName === 'ft_transfer' || methodName === 'ft_transfer_call') {
        if (args) {
          details.amount = args.amount || args.amount_str;
          details.to_address = args.receiver_id || args.receiver_account_id;
          details.from_address = tx.from || tx.signer_id || tx.signer_account_id;
          
          // Token contract is the receiver_id of the transaction (the contract that received the call)
          details.token = tx.to || tx.receiver_id || tx.receiver_account_id;
        }
      } else if (methodName === 'execute_intents') {
        // This is an intent execution
        if (args && args.payload) {
          const payload = args.payload;
          if (payload.intents && payload.intents.length > 0) {
            const intent = payload.intents[0];
            details.token = intent.source_token || intent.destination_token;
            details.amount = intent.source_amount || intent.destination_amount;
            details.method = `execute_intents:${intent.intent}`;
          }
        }
      }
    } else if (actionKind === 'Transfer' || action.Transfer || action.action === 'TRANSFER') {
      const transfer = action.Transfer || action;
      const deposit = transfer.deposit || action.deposit || transfer.amount;
      details.amount = deposit ? deposit.toString() : null;
      details.token = 'NEAR';
      details.from_address = tx.from || tx.signer_id || tx.signer_account_id;
      details.to_address = tx.to || tx.receiver_id || tx.receiver_account_id;
      details.method = 'Transfer';
    }
  }
  
  return details;
}

/**
 * Main execution
 */
async function main() {
  const args = process.argv.slice(2);
  
  // Parse arguments
  let fromDate = new Date();
  fromDate.setDate(fromDate.getDate() - 30); // Default: 30 days ago
  let toDate = new Date();
  let outputFormat = 'table';
  
  for (let i = 0; i < args.length; i++) {
    if (args[i] === '--from-date' && args[i + 1]) {
      fromDate = new Date(args[i + 1]);
      i++;
    } else if (args[i] === '--to-date' && args[i + 1]) {
      toDate = new Date(args[i + 1]);
      i++;
    } else if (args[i] === '--output' && args[i + 1]) {
      outputFormat = args[i + 1];
      i++;
    }
  }
  
  console.log('='.repeat(70));
  console.log('🔍 SHAPESHIFT TRANSACTION IDENTIFIER - NEAR INTENTS');
  console.log('='.repeat(70));
  console.log(`\nTarget Account: ${SHAPESHIFT_ACCOUNT}`);
  console.log(`Contract: ${CONTRACT_ID}`);
  console.log(`Network: ${NETWORK}`);
  
  try {
    // Query transactions
    const transactions = await queryAccountTransactions(
      SHAPESHIFT_ACCOUNT,
      fromDate.toISOString().split('T')[0],
      toDate.toISOString().split('T')[0]
    );
    
    if (transactions.length === 0) {
      console.log('\n⚠️  No transactions found via API.');
      console.log('\n💡 Alternative approaches:');
      console.log('   1. Use NEAR Explorer: https://explorer.near.org/accounts/' + SHAPESHIFT_ACCOUNT);
      console.log('   2. Use NEAR Indexer for comprehensive transaction history');
      console.log('   3. Query intents.near contract events directly');
      console.log('   4. Check NEAR Blocks: https://nearblocks.io/address/' + SHAPESHIFT_ACCOUNT);
      return;
    }
    
    // Identify ShapeShift transactions
    const shapeshiftTxs = identifyShapeShiftTransactions(transactions);
    
    console.log(`\n✅ Found ${shapeshiftTxs.length} potential ShapeShift transactions\n`);
    
    if (shapeshiftTxs.length === 0) {
      console.log('⚠️  No ShapeShift transactions identified.');
      console.log('\n💡 This could mean:');
      console.log('   - No deposits to the account in the queried period');
      console.log('   - Transactions are on a different time range');
      console.log('   - Need to query intents.near contract events directly');
      return;
    }
    
    // Process and display results
    const processedTxs = shapeshiftTxs.map(tx => {
      const tokenDetails = extractTokenDetails(tx);
      return {
        ...tx,
        ...tokenDetails,
        token_symbol: KNOWN_TOKENS[tokenDetails.token] || tokenDetails.token,
      };
    });
    
    // Output results
    if (outputFormat === 'json') {
      const output = {
        account: SHAPESHIFT_ACCOUNT,
        contract: CONTRACT_ID,
        total_transactions: processedTxs.length,
        transactions: processedTxs,
      };
      console.log(JSON.stringify(output, null, 2));
    } else if (outputFormat === 'csv') {
      // CSV output
      const headers = ['hash', 'timestamp', 'from', 'to', 'token', 'token_symbol', 'amount', 'method', 'status'];
      console.log(headers.join(','));
      for (const tx of processedTxs) {
        const row = headers.map(h => {
          const val = tx[h] || '';
          return typeof val === 'string' && val.includes(',') ? `"${val}"` : val;
        });
        console.log(row.join(','));
      }
    } else {
      // Table output
      console.log('='.repeat(100));
      console.log('SHAPESHIFT TRANSACTIONS');
      console.log('='.repeat(100));
      console.log(`\n${'Hash'.padEnd(20)} ${'Timestamp'.padEnd(25)} ${'From'.padEnd(30)} ${'Token'.padEnd(15)} ${'Amount'.padEnd(20)} ${'Status'.padEnd(10)}`);
      console.log('-'.repeat(100));
      
      for (const tx of processedTxs) {
        const hash = (tx.hash || '').substring(0, 18) + '...';
        const timestamp = tx.timestamp ? new Date(tx.timestamp).toLocaleString() : 'N/A';
        const from = (tx.from || tx.from_address || '').substring(0, 28) + '...';
        const token = tx.token_symbol || tx.token || 'N/A';
        const amount = tx.amount ? (parseInt(tx.amount) / 1e8).toFixed(8) : 'N/A';
        const status = tx.status || 'N/A';
        
        console.log(`${hash.padEnd(20)} ${timestamp.padEnd(25)} ${from.padEnd(30)} ${token.padEnd(15)} ${amount.padEnd(20)} ${status.padEnd(10)}`);
      }
      
      console.log('\n' + '='.repeat(100));
      console.log(`\n📊 Summary: ${processedTxs.length} ShapeShift transactions identified`);
      console.log(`\n🔗 View on NEAR Explorer: https://explorer.near.org/accounts/${SHAPESHIFT_ACCOUNT}`);
    }
    
  } catch (error) {
    console.error('\n❌ Error:', error.message);
    if (error.stack) console.error(error.stack);
    process.exit(1);
  }
}

main();
