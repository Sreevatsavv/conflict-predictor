"""
Phase 1 Pipeline - 100% ROBUST version
Fixes string/int mixing in issue columns
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import warnings
warnings.filterwarnings('ignore')

def safe_numeric_sum(df_subset):
    """Convert all values to numeric before summing (handles str/int mix)"""
    numeric_df = pd.DataFrame()
    for col in df_subset.columns:
        numeric_df[col] = pd.to_numeric(df_subset[col], errors='coerce').fillna(0)
    return numeric_df.sum(axis=1)

def main():
    print("📥 Loading datasets...")
    
    df_ucdp = pd.read_excel('ucdp_issues_dataset_dyadyear_232.xlsx')
    df_cow = pd.read_csv('Non-StateWarData_v4.0.csv')
    
    print(f"✅ UCDP: {df_ucdp.shape} | COW: {df_cow.shape}")
    
    df = df_ucdp.copy()
    
    # Fix core columns
    df['year'] = pd.to_numeric(df['year'], errors='coerce').fillna(0)
    df['dyad_id'] = pd.to_numeric(df['dyad_id'], errors='coerce').fillna(0)
    
    if 'active_year' in df.columns:
        df['active_year'] = pd.to_numeric(df['active_year'], errors='coerce').fillna(0)
    else:
        df['active_year'] = 0
    
    # Find issue columns SAFELY
    prefixes = ['ethnicity_', 'geography_', 'ideology_', 'religion_']
    issue_cols = []
    for col in df.columns:
        col_lower = str(col).lower()
        if any(col_lower.startswith(prefix) for prefix in prefixes):
            issue_cols.append(col)
    
    print(f"🔍 Found {len(issue_cols)} issue columns")
    
    # SAFE SUMMING - Convert everything to numeric first
    issue_df = df[issue_cols].copy()
    df['total_issues'] = safe_numeric_sum(issue_df)
    
    # Target
    df['conflict_binary'] = ((df['active_year'] == 1) | (df['total_issues'] > 0)).astype(int)
    
    # Grouped features (SAFE numeric conversion)
    df['ethnic_disputes'] = safe_numeric_sum(df.filter(like='ethnicity_', axis=1))
    df['geo_disputes'] = safe_numeric_sum(df.filter(like='geography_', axis=1))
    df['ideology_disputes'] = safe_numeric_sum(df.filter(like='ideology_', axis=1))
    df['religion_disputes'] = safe_numeric_sum(df.filter(like='religion_', axis=1))
    
    # COW overlap
    if 'year' in df_cow.columns:
        cow_years = set(df_cow['year'].dropna().astype(int).unique())
        df['has_cow_war_year'] = df['year'].apply(lambda x: 1 if pd.notna(x) and int(x) in cow_years else 0)
    else:
        df['has_cow_war_year'] = 0
    
    # Rolling history
    df_sorted = df.sort_values(['dyad_id', 'year']).reset_index(drop=True)
    df_sorted['conflict_history_5y'] = (
        df_sorted.groupby('dyad_id')['conflict_binary']
        .transform(lambda x: x.rolling(5, min_periods=1).sum().shift(1).fillna(0))
    )
    df['conflict_history_5y'] = df_sorted['conflict_history_5y']
    
    # ML Features
    num_features = [
        'total_issues', 'ethnic_disputes', 'geo_disputes', 
        'ideology_disputes', 'religion_disputes', 
        'has_cow_war_year', 'conflict_history_5y'
    ]
    
    # Ensure all features exist and are numeric
    for feature in num_features:
        if feature not in df.columns:
            df[feature] = 0
        df[feature] = pd.to_numeric(df[feature], errors='coerce').fillna(0)
    
    X = df[num_features]
    y = df['conflict_binary']
    
    # Pipeline
    preprocessor = ColumnTransformer([
        ('num', Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ]), num_features)
    ])
    
    X_processed = preprocessor.fit_transform(X)
    
    # SAVE
    df.to_csv('processed_data.csv', index=False)
    np.save('X_processed.npy', X_processed)
    np.save('y.npy', y.values)
    
    print(f"\n🎉 PIPELINE 100% SUCCESS!")
    print(f"📊 X.shape: {X_processed.shape}")
    print(f"⚖️  y balance: {np.bincount(y)} ({np.mean(y):.1%} positive)")
    print(f"📈 Feature stats:")
    for f in num_features:
        print(f"  {f}: {df[f].describe()[['mean', 'std']].round(2)}")
    print("\n💾 Saved files: processed_data.csv, X_processed.npy, y.npy")
    print("✅ READY FOR PHASE 2 - Model Training!")
    
    return df, X_processed, y

if __name__ == "__main__":
    df, X, y = main()