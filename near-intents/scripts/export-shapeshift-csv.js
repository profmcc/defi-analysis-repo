#!/usr/bin/env node

/**
 * Export ShapeShift transactions to CSV for integration with analysis pipeline
 * 
 * Usage: node scripts/export-shapeshift-csv.js [options]
 * Output: shapeshift_near_intents_YYYYMMDD_HHMMSS.csv
 */

import { writeFileSync } from 'fs';
import { execSync } from 'child_process';
import path from 'path';

const SHAPESHIFT_ACCOUNT = 'f471d0b0f90593d85125f38aaf5458748d6f23fd5b437b844d293d8e87557070';

/**
 * Run the identification script and get JSON output
 */
function getShapeShiftTransactions(fromDate, toDate) {
  try {
    const cmd = `node scripts/identify-shapeshift-transactions.js --from-date ${fromDate} --to-date ${toDate} --output json`;
    const output = execSync(cmd, { encoding: 'utf-8', cwd: process.cwd() });
    
    // Find JSON in output (it might have console.log before it)
    const jsonMatch = output.match(/\{[\s\S]*\}/);
    if (jsonMatch) {
      return JSON.parse(jsonMatch[0]);
    }
    
    return null;
  } catch (error) {
    console.error(`❌ Error running identification script: ${error.message}`);
    return null;
  }
}

/**
 * Convert ShapeShift transaction to standardized format
 */
function standardizeTransaction(tx) {
  // Extract token details
  const token = tx.token || tx.deposit_details?.token_contract || 'UNKNOWN';
  let amount = tx.amount || tx.deposit_details?.amount || '0';
  
  // Handle scientific notation in amount strings
  if (typeof amount === 'string' && amount.includes('e')) {
    amount = parseFloat(amount).toString();
  }
  
  const from = tx.from || tx.from_address || tx.signer_id || tx.signer_account_id || 'UNKNOWN';
  const to = tx.to || tx.to_address || SHAPESHIFT_ACCOUNT;
  
  // Determine token symbol
  const tokenSymbol = token.includes('btc') ? 'BTC' :
                     token.includes('usdc') ? 'USDC' :
                     token.includes('usdt') ? 'USDT' :
                     token.includes('eth') ? 'ETH' :
                     token === 'NEAR' ? 'NEAR' : token;
  
  // Convert amount based on token type
  let amountNum = 0;
  let amountUsd = 0;
  try {
    const amountBig = BigInt(amount || '0');
    
    if (tokenSymbol === 'NEAR') {
      // NEAR uses 24 decimals (yoctoNEAR)
      amountNum = Number(amountBig) / 1e24;
      amountUsd = amountNum * 3; // Approximate NEAR price
    } else if (tokenSymbol === 'BTC') {
      // BTC uses 8 decimals (satoshis)
      amountNum = Number(amountBig) / 1e8;
      amountUsd = amountNum * 50000; // Approximate BTC price
    } else if (tokenSymbol === 'USDC' || tokenSymbol === 'USDT') {
      // USDC/USDT use 6 decimals
      amountNum = Number(amountBig) / 1e6;
      amountUsd = amountNum;
    } else if (tokenSymbol === 'ETH') {
      // ETH uses 18 decimals
      amountNum = Number(amountBig) / 1e18;
      amountUsd = amountNum * 3000; // Approximate ETH price
    } else {
      // Default: try 8 decimals (common for many tokens)
      amountNum = Number(amountBig) / 1e8;
    }
  } catch (e) {
    // Amount parsing failed
    console.warn(`Warning: Could not parse amount ${amount} for token ${tokenSymbol}`);
  }
  
  // Extract from address properly - check all possible fields
  // NEAR Blocks API uses predecessor_account_id
  const fromAddress = tx.from || tx.from_address || tx.signer_id || tx.signer_account_id || 
                     tx.signer || tx.predecessor_account_id || tx.sender_id || tx.sender_account_id || 'UNKNOWN';
  
  return {
    tx_hash: tx.hash || 'UNKNOWN',
    platform: 'NEAR Intents',
    timestamp: tx.timestamp || '',
    from_asset: tokenSymbol,
    to_asset: 'UNKNOWN', // Would need intent payload to determine
    from_amount: amountNum > 0 ? amountNum.toFixed(8) : '0',
    to_amount: '0',
    from_amount_usd: amountUsd > 0 ? amountUsd.toFixed(2) : '0',
    to_amount_usd: '0',
    from_address: fromAddress,
    to_address: to,
    user_address: fromAddress,
    fee_usd: '0', // Would need to calculate from intent execution
    status: tx.status || 'Success',
    type: tx.deposit_details?.type || 'deposit',
    involves_intents: tx.involves_intents ? 'true' : 'false',
    block_height: tx.block_height || '',
  };
}

/**
 * Main execution
 */
function main() {
  const args = process.argv.slice(2);
  
  // Parse date arguments
  let fromDate = new Date();
  fromDate.setDate(fromDate.getDate() - 90); // Default: 90 days
  let toDate = new Date();
  
  for (let i = 0; i < args.length; i++) {
    if (args[i] === '--from-date' && args[i + 1]) {
      fromDate = new Date(args[i + 1]);
      i++;
    } else if (args[i] === '--to-date' && args[i + 1]) {
      toDate = new Date(args[i + 1]);
      i++;
    }
  }
  
  console.log('='.repeat(70));
  console.log('📤 EXPORT SHAPESHIFT TRANSACTIONS TO CSV');
  console.log('='.repeat(70));
  console.log(`\nAccount: ${SHAPESHIFT_ACCOUNT}`);
  console.log(`Date range: ${fromDate.toISOString().split('T')[0]} to ${toDate.toISOString().split('T')[0]}\n`);
  
  // Get transactions
  const data = getShapeShiftTransactions(
    fromDate.toISOString().split('T')[0],
    toDate.toISOString().split('T')[0]
  );
  
  if (!data || !data.transactions || data.transactions.length === 0) {
    console.log('⚠️  No transactions found to export');
    return;
  }
  
  // Standardize transactions
  const standardized = data.transactions.map(standardizeTransaction);
  
  // Create CSV
  const headers = Object.keys(standardized[0]);
  const csvRows = [
    headers.join(','),
    ...standardized.map(tx => 
      headers.map(h => {
        const val = tx[h] || '';
        // Escape commas and quotes
        if (typeof val === 'string' && (val.includes(',') || val.includes('"'))) {
          return `"${val.replace(/"/g, '""')}"`;
        }
        return val;
      }).join(',')
    ),
  ];
  
  const csv = csvRows.join('\n');
  
  // Generate filename
  const timestamp = new Date().toISOString().replace(/[:.]/g, '-').split('.')[0];
  const filename = `shapeshift_near_intents_${timestamp.replace(/T/, '_').replace(/:/g, '')}.csv`;
  const filepath = path.join(process.cwd(), filename);
  
  // Write file
  writeFileSync(filepath, csv, 'utf-8');
  
  console.log(`✅ Exported ${standardized.length} transactions to CSV`);
  console.log(`   File: ${filename}`);
  console.log(`   Path: ${filepath}\n`);
  
  console.log('📊 Summary:');
  console.log(`   Total transactions: ${standardized.length}`);
  const byType = standardized.reduce((acc, tx) => {
    acc[tx.type] = (acc[tx.type] || 0) + 1;
    return acc;
  }, {});
  for (const [type, count] of Object.entries(byType)) {
    console.log(`   ${type}: ${count}`);
  }
  
  console.log('\n💡 Next steps:');
  console.log('   1. Review the CSV file');
  console.log('   2. Add to combined_swappers_combiner.ipynb as a new data source');
  console.log('   3. Standardize with other platform data\n');
}

main();
