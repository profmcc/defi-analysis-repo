# Column-by-Column Standardization Analysis

## Summary of Issues Found

### ✅ Working Correctly
- `tx_hash`: Preserved for both platforms
- `from_asset`, `to_asset`: Preserved for both platforms
- `to_amount`: Preserved for both platforms
- `from_address`, `to_address`: Preserved for both platforms
- `user_address`: Created from `from_address` for THORChain (good fallback)

### ⚠️ Issues Found

1. **`from_amount`**: 
   - **Source**: Exists in both Chainflip and THORChain (100% coverage)
   - **Master CSV**: **MISSING** - This column is being dropped!
   - **Impact**: Loss of native asset amounts

2. **`timestamp`**:
   - **Chainflip**: 100% preserved (2741/2742)
   - **THORChain**: Only 72.7% preserved (2377/3271) - **894 rows lost!**
   - **Issue**: Timezone conversion is causing some THORChain timestamps to become NaT

3. **`from_amount_usd`**:
   - **Chainflip**: 100% preserved
   - **THORChain**: Created from `swap_size` (good), but standardization logic creates it correctly
   - **Master**: 99.1% coverage (good)

4. **`to_amount_usd`**:
   - **Chainflip**: 100% preserved
   - **THORChain**: Missing in source, but created in standardization (good)
   - **Master**: 99.1% coverage (good)

5. **`fee_usd`**:
   - **Chainflip**: 100% preserved
   - **THORChain**: Created from `from_amount_usd * 0.0055` (good)
   - **Master**: 82.9% coverage - some platforms missing fees

## Detailed Column Analysis

### 1. `tx_hash` ✅
**Standardization Logic:**
- **Chainflip**: Already has `tx_hash` → Passed through
- **THORChain**: Already has `tx_hash` → Passed through (mapping exists but not needed)
- **ButterSwap**: Maps `order_id` → `tx_hash`
- **Result**: ✅ Working correctly

### 2. `platform` ✅
**Standardization Logic:**
- Added if missing: `df['platform'] = platform_name`
- **Result**: ✅ Working correctly (100% coverage in master)

### 3. `timestamp` ⚠️
**Standardization Logic:**
```python
if 'timestamp' in df.columns:
    df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce', utc=True)
    if df['timestamp'].dt.tz is not None:
        df['timestamp'] = df['timestamp'].dt.tz_localize(None)
```

**Issues:**
- **THORChain**: 894 timestamps becoming NaT (27.3% loss)
- **Root Cause**: Some THORChain timestamps may be in formats that `pd.to_datetime` can't parse
- **Fix Needed**: Add better error handling or format detection

### 4. `from_asset` ✅
**Standardization Logic:**
- **Chainflip**: Already has `from_asset` → Passed through
- **THORChain**: Already has `from_asset` → Passed through
- **ButterSwap**: Maps `source_token` → `from_asset`
- **Result**: ✅ Working correctly

### 5. `to_asset` ✅
**Standardization Logic:**
- **Chainflip**: Already has `to_asset` → Passed through
- **THORChain**: Already has `to_asset` → Passed through
- **ButterSwap**: Maps `receive_token` → `to_asset`
- **Result**: ✅ Working correctly

### 6. `from_amount` ❌ **CRITICAL ISSUE**
**Standardization Logic:**
- **Chainflip**: Has `from_amount` (100% coverage)
- **THORChain**: Has `from_amount` (100% coverage)
- **Master CSV**: **COLUMN IS MISSING!**

**Root Cause:**
- The `essential_columns` list in the cleaning step does NOT include `from_amount`
- Only `from_amount_usd` is kept
- **Impact**: Native asset amounts are lost!

**Fix Needed:**
- Add `from_amount` to `essential_columns` list

### 7. `to_amount` ✅
**Standardization Logic:**
- **Chainflip**: Already has `to_amount` → Passed through
- **THORChain**: Already has `to_amount` → Passed through
- **ButterSwap**: Maps `receive_amount` → `to_amount`
- **Result**: ✅ Working correctly (in essential_columns)

### 8. `from_amount_usd` ✅
**Standardization Logic:**
- **Chainflip**: Already has `from_amount_usd` → Passed through
- **THORChain**: Created from `swap_size` if available, else from `from_amount`
- **ButterSwap**: Created from `volume` column
- **Result**: ✅ Working correctly

### 9. `to_amount_usd` ✅
**Standardization Logic:**
- **Chainflip**: Already has `to_amount_usd` → Passed through
- **THORChain**: Created from `to_amount` (fallback logic)
- **ButterSwap**: Created from `volume` column
- **Result**: ✅ Working correctly

### 10. `from_address` ✅
**Standardization Logic:**
- **Chainflip**: Has `from_address`, also fills from `sender_address` if empty
- **THORChain**: Already has `from_address` → Passed through
- **ButterSwap**: Maps `source_address` → `from_address`
- **Result**: ✅ Working correctly

### 11. `to_address` ✅
**Standardization Logic:**
- **Chainflip**: Has `to_address`, also fills from `receiver_address` if empty
- **THORChain**: Already has `to_address` → Passed through
- **ButterSwap**: Not mapped (may be missing)
- **Result**: ✅ Working correctly

### 12. `user_address` ✅
**Standardization Logic:**
```python
if 'user_address' not in df.columns:
    if 'from_address' in df.columns:
        df['user_address'] = df['from_address']
    else:
        df['user_address'] = None
```
- **Chainflip**: Already has `user_address` → Passed through
- **THORChain**: Created from `from_address` (good fallback)
- **Result**: ✅ Working correctly

### 13. `fee_usd` ⚠️
**Standardization Logic:**
- **Chainflip**: Already has `fee_usd` → Passed through
- **THORChain**: Calculated as `from_amount_usd * 0.0055`
- **ButterSwap**: Calculated as `from_amount_usd * 0.0055`
- **Result**: ⚠️ Some platforms missing (Portals, CowSwap may not have fees calculated)

## Recommendations

### Critical Fixes:
1. **Add `from_amount` to `essential_columns`** - Native asset amounts are being lost
2. **Fix THORChain timestamp parsing** - 894 timestamps are being lost (27.3%)

### Improvements:
1. Add better timestamp format detection for THORChain
2. Ensure fee calculation for all platforms (Portals, CowSwap)
3. Add validation to ensure critical columns aren't accidentally dropped
