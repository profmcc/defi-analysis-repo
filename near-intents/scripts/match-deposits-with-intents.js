#!/usr/bin/env node

/**
 * Match deposits with intent executions to create complete swap records
 * 
 * This script:
 * 1. Queries deposits TO the ShapeShift account
 * 2. Queries intent executions FROM the ShapeShift account
 * 3. Matches them by timestamp proximity, user, or amount
 * 4. Outputs complete swap records with both deposit and intent data
 * 
 * Usage: node scripts/match-deposits-with-intents.js [options]
 */

import { execSync } from 'child_process';
import { writeFileSync } from 'fs';
import path from 'path';

const SHAPESHIFT_ACCOUNT = 'f471d0b0f90593d85125f38aaf5458748d6f23fd5b437b844d293d8e87557070';
const CONTRACT_ID = 'intents.near';

/**
 * Get deposits using the identification script
 */
function getDeposits(fromDate, toDate) {
  try {
    const cmd = `node scripts/identify-shapeshift-transactions.js --from-date ${fromDate} --to-date ${toDate} --output json`;
    const output = execSync(cmd, { encoding: 'utf-8', cwd: process.cwd() });
    
    const jsonMatch = output.match(/\{[\s\S]*\}/);
    if (jsonMatch) {
      const data = JSON.parse(jsonMatch[0]);
      return data.transactions || [];
    }
    return [];
  } catch (error) {
    console.error(`❌ Error getting deposits: ${error.message}`);
    return [];
  }
}

/**
 * Get intent executions from ShapeShift account
 */
async function getIntentExecutions(fromDate, toDate) {
  try {
    // Query transactions FROM ShapeShift account TO intents.near
    const url = `https://api.nearblocks.io/v1/account/${SHAPESHIFT_ACCOUNT}/txns?page=1&per_page=100`;
    
    const response = await fetch(url, {
      headers: { 'Accept': 'application/json' },
    });

    if (!response.ok) {
      throw new Error(`HTTP ${response.status}`);
    }

    const data = await response.json();
    const transactions = data.txns || [];

    // Filter for transactions TO intents.near with execute_intents
    const intentExecutions = transactions.filter(tx => {
      const receiverId = tx.receiver_account_id || tx.receiver_id;
      return receiverId === CONTRACT_ID &&
             tx.actions?.some(action => {
               const method = action.method || action.FunctionCall?.method_name;
               return method === 'execute_intents';
             });
    });

    console.log(`✅ Found ${intentExecutions.length} intent executions`);
    return intentExecutions;

  } catch (error) {
    console.error(`❌ Error getting intent executions: ${error.message}`);
    return [];
  }
}

/**
 * Parse intent payload from transaction
 */
function parseIntentPayload(tx) {
  const intentAction = tx.actions?.find(action => {
    const method = action.method || action.FunctionCall?.method_name;
    return method === 'execute_intents';
  });

  if (!intentAction) return null;

  const args = intentAction.args || intentAction.FunctionCall?.args;

  if (!args) return null;

  try {
    let parsed;
    if (typeof args === 'string') {
      // Try base64 decode first
      try {
        const decoded = Buffer.from(args, 'base64').toString('utf-8');
        parsed = JSON.parse(decoded);
      } catch (e1) {
        // Try direct JSON parse
        parsed = JSON.parse(args);
      }
    } else {
      parsed = args;
    }

    // Extract payload (might be nested)
    const payload = parsed.payload || parsed;
    return payload;

  } catch (e) {
    console.warn(`Could not parse intent payload: ${e.message}`);
    return null;
  }
}

/**
 * Match deposits with intent executions
 */
function matchDepositsWithIntents(deposits, intents) {
  console.log(`\n🔗 Matching ${deposits.length} deposits with ${intents.length} intent executions...\n`);

  const matches = [];
  const unmatchedDeposits = [];
  const unmatchedIntents = [];

  // Parse intent payloads
  const parsedIntents = intents.map(tx => {
    const payload = parseIntentPayload(tx);
    return {
      tx,
      payload,
      timestamp: tx.block_timestamp ? new Date(parseInt(tx.block_timestamp) / 1e6) : null,
      hash: tx.transaction_hash || tx.hash,
    };
  }).filter(i => i.payload !== null);

  // Try to match each deposit with an intent
  for (const deposit of deposits) {
    const depositTime = deposit.timestamp ? new Date(deposit.timestamp) : null;
    const depositAmount = deposit.deposit_details?.amount || deposit.amount || '0';
    const depositFrom = deposit.from || deposit.from_address;

    let bestMatch = null;
    let bestScore = 0;

    // Score potential matches
    for (const intent of parsedIntents) {
      let score = 0;

      // Time proximity (within 1 hour = 100 points, within 24 hours = 50 points)
      if (depositTime && intent.timestamp) {
        const timeDiff = Math.abs(depositTime - intent.timestamp);
        const hoursDiff = timeDiff / (1000 * 60 * 60);
        if (hoursDiff < 1) {
          score += 100;
        } else if (hoursDiff < 24) {
          score += 50;
        } else if (hoursDiff < 168) { // 1 week
          score += 10;
        }
      }

      // Amount matching (if we can extract amount from intent)
      if (intent.payload && intent.payload.intents) {
        for (const intentItem of intent.payload.intents) {
          if (intentItem.source_amount) {
            // Try to match amounts (within 10% = 50 points)
            const intentAmount = BigInt(intentItem.source_amount || '0');
            const depositAmountBig = BigInt(depositAmount || '0');
            if (intentAmount > 0 && depositAmountBig > 0) {
              const diff = intentAmount > depositAmountBig 
                ? intentAmount - depositAmountBig 
                : depositAmountBig - intentAmount;
              const pctDiff = Number(diff * BigInt(100) / intentAmount);
              if (pctDiff < 10) {
                score += 50;
              }
            }
          }
        }
      }

      if (score > bestScore) {
        bestScore = score;
        bestMatch = intent;
      }
    }

    // If we found a good match (score > 50), create a combined record
    if (bestMatch && bestScore > 50) {
      const intentItem = bestMatch.payload.intents?.[0] || {};
      matches.push({
        deposit_hash: deposit.hash,
        intent_hash: bestMatch.hash,
        timestamp: deposit.timestamp || bestMatch.timestamp?.toISOString(),
        from_address: depositFrom,
        from_asset: deposit.deposit_details?.token_contract || deposit.token || 'UNKNOWN',
        to_asset: intentItem.destination_token || 'UNKNOWN',
        from_amount: depositAmount,
        to_amount: intentItem.destination_amount || '0',
        destination_chain: intentItem.destination_chain || 'UNKNOWN',
        destination_address: intentItem.destination_address || 'UNKNOWN',
        match_score: bestScore,
        match_method: bestScore >= 100 ? 'time_proximity' : 'time_and_amount',
      });
    } else {
      unmatchedDeposits.push(deposit);
    }
  }

  // Find unmatched intents
  const matchedIntentHashes = new Set(matches.map(m => m.intent_hash));
  for (const intent of parsedIntents) {
    if (!matchedIntentHashes.has(intent.hash)) {
      unmatchedIntents.push(intent);
    }
  }

  console.log(`✅ Matched: ${matches.length}`);
  console.log(`⚠️  Unmatched deposits: ${unmatchedDeposits.length}`);
  console.log(`⚠️  Unmatched intents: ${unmatchedIntents.length}\n`);

  return {
    matches,
    unmatchedDeposits,
    unmatchedIntents,
  };
}

/**
 * Main execution
 */
async function main() {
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
  console.log('🔗 MATCH DEPOSITS WITH INTENT EXECUTIONS');
  console.log('='.repeat(70));
  console.log(`\nAccount: ${SHAPESHIFT_ACCOUNT}`);
  console.log(`Date range: ${fromDate.toISOString().split('T')[0]} to ${toDate.toISOString().split('T')[0]}\n`);

  // Get deposits
  console.log('📥 Getting deposits...');
  const deposits = getDeposits(
    fromDate.toISOString().split('T')[0],
    toDate.toISOString().split('T')[0]
  );
  console.log(`   Found ${deposits.length} deposits\n`);

  // Get intent executions
  console.log('📤 Getting intent executions...');
  const intents = await getIntentExecutions(
    fromDate.toISOString().split('T')[0],
    toDate.toISOString().split('T')[0]
  );
  console.log(`   Found ${intents.length} intent executions\n`);

  // Match them
  const result = matchDepositsWithIntents(deposits, intents);

  // Export matches to CSV
  if (result.matches.length > 0) {
    const headers = Object.keys(result.matches[0]);
    const csvRows = [
      headers.join(','),
      ...result.matches.map(match => 
        headers.map(h => {
          const val = match[h] || '';
          if (typeof val === 'string' && (val.includes(',') || val.includes('"'))) {
            return `"${val.replace(/"/g, '""')}"`;
          }
          return val;
        }).join(',')
      ),
    ];
    
    const csv = csvRows.join('\n');
    const timestamp = new Date().toISOString().replace(/[:.]/g, '-').split('.')[0];
    const filename = `shapeshift_near_intents_matched_${timestamp.replace(/T/, '_').replace(/:/g, '')}.csv`;
    const filepath = path.join(process.cwd(), filename);
    
    writeFileSync(filepath, csv, 'utf-8');
    
    console.log(`✅ Exported ${result.matches.length} matched swaps to CSV`);
    console.log(`   File: ${filename}`);
    console.log(`   Path: ${filepath}\n`);
  } else {
    console.log('⚠️  No matches found. This could mean:');
    console.log('   - Deposits and intents are on different time ranges');
    console.log('   - Matching criteria too strict');
    console.log('   - No intent executions found\n');
  }

  // Summary
  console.log('📊 Summary:');
  console.log(`   Total deposits: ${deposits.length}`);
  console.log(`   Total intent executions: ${intents.length}`);
  console.log(`   Matched swaps: ${result.matches.length}`);
  console.log(`   Unmatched deposits: ${result.unmatchedDeposits.length}`);
  console.log(`   Unmatched intents: ${result.unmatchedIntents.length}\n`);
}

main();
