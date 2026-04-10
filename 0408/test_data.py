"""
Test 데이터 전처리 코드
final_predict.py와 동일한 전처리 (ltv 피처 없이)
→ test_task1_final.csv, test_task2_final.csv 생성
"""

import pandas as pd
import numpy as np
from pathlib import Path

# ──────────────────────────────────────────────
# 0. 경로 설정 (수정 필요)
# ──────────────────────────────────────────────
OUT_DIR  = Path(".")

SNAPSHOT_DATE = pd.Timestamp("2024-01-01")

# ──────────────────────────────────────────────
# 1. 데이터 로드
# ──────────────────────────────────────────────
print("▶ 데이터 로드 중...")
customer    = pd.read_csv("/home/gyoseok/문서/contest/제2회 데이터 분석 경진대회/데이터/test/test_customer_info.csv", parse_dates=["join_date"])
finance     = pd.read_csv("/home/gyoseok/문서/contest/제2회 데이터 분석 경진대회/데이터/test/test_finance_profile.csv")
transaction = pd.read_csv("/home/gyoseok/문서/contest/제2회 데이터 분석 경진대회/데이터/test/test_transaction_history.csv", parse_dates=["trans_date"])
print(f"  customer:    {customer.shape}")
print(f"  finance:     {finance.shape}")
print(f"  transaction: {transaction.shape}")


# ──────────────────────────────────────────────
# 2. customer 피처 (final_predict.py와 동일)
# ──────────────────────────────────────────────
def build_customer_features(df):
    df = df.copy()
    df["tenure_days"] = (SNAPSHOT_DATE - df["join_date"]).dt.days
    df["gender_enc"]  = (df["gender"] == "M").astype(int)
    df["region_num"]  = df["region_code"].str.extract(r"(\d+)").astype(int)
    df["income_num"]  = df["income_group"].str.extract(r"(\d+)").astype(int)
    df["age_group"]   = (df["age"] // 10) * 10
    df = pd.get_dummies(df, columns=["prefer_category"], prefix="pref")
    pref_cols = [c for c in df.columns if c.startswith("pref_")]
    df[pref_cols] = df[pref_cols].astype(int)
    df.drop(columns=["join_date", "gender", "region_code", "income_group"], inplace=True)
    return df


# ──────────────────────────────────────────────
# 3. finance 피처 (final_predict.py와 동일)
# ──────────────────────────────────────────────
def build_finance_features(df):
    df = df.copy()
    num_cols = df.select_dtypes(include=[np.number]).columns
    df[num_cols] = df[num_cols].fillna(df[num_cols].median())

    df["loan_to_deposit"]  = df["total_loan_balance"] / (df["total_deposit_balance"] + 1)
    df["high_risk_credit"] = df["card_cash_service_amt"] + df["card_loan_amt"]
    df["has_overdue"]      = (df["fin_overdue_days"] > 0).astype(int)
    df["credit_band"]      = pd.qcut(df["credit_score"], q=5, labels=False, duplicates="drop")
    df["risk_ratio"]       = df["high_risk_credit"] / (df["total_deposit_balance"] + 1)
    df["trend_critical"]   = (df["fin_asset_trend_score"] < -1).astype(int)
    df["loan_has_any"]     = (df["card_loan_amt"] > 0).astype(int)
    df["loan_sqrt"]        = np.sqrt(df["card_loan_amt"])
    df["trend_cube"]       = df["fin_asset_trend_score"] ** 3
    df["trend_x_credit"]   = df["fin_asset_trend_score"] * df["credit_score"]
    df["danger_score"]     = (
        df["trend_critical"] * 3 +
        df["loan_has_any"]   * 2 +
        df["has_overdue"]    * 2 +
        (df["credit_score"] < 650).astype(int) * 1
    )
    return df


# ──────────────────────────────────────────────
# 4. transaction 피처 (final_predict.py와 동일)
# ──────────────────────────────────────────────
def build_transaction_features(tx, customer):
    tx = tx.copy()
    tx["is_installment"] = tx["is_installment"].astype(int)
    tx["days_ago"] = (SNAPSHOT_DATE - tx["trans_date"]).dt.days

    rfm = tx.groupby("customer_id").agg(
        recency          = ("days_ago",       "min"),
        frequency        = ("trans_id",       "count"),
        monetary         = ("trans_amount",   "sum"),
        avg_amount       = ("trans_amount",   "mean"),
        std_amount       = ("trans_amount",   "std"),
        installment_rate = ("is_installment", "mean"),
        online_rate      = ("biz_type",       lambda s: (s == "Online").astype(int).mean()),
    ).reset_index()

    for days in [30, 60, 90, 180]:
        p = tx[tx["days_ago"] <= days].groupby("customer_id").agg(
            **{f"freq_{days}d":   ("trans_id",     "count"),
               f"amount_{days}d": ("trans_amount", "sum")}
        ).reset_index()
        rfm = rfm.merge(p, on="customer_id", how="left")

    tx["month"] = tx["trans_date"].dt.month
    monthly = tx.groupby(["customer_id","month"])["trans_id"].count().unstack(fill_value=0)
    monthly.columns = [f"month_cnt_{int(c)}" for c in monthly.columns]
    rfm = rfm.merge(monthly, on="customer_id", how="left")

    early = [c for c in rfm.columns if c.startswith("month_cnt_") and int(c.split("_")[-1]) <= 9]
    late  = [c for c in rfm.columns if c.startswith("month_cnt_") and int(c.split("_")[-1]) >= 10]
    rfm["trend_late_vs_early"]       = rfm[late].sum(axis=1) - rfm[early].sum(axis=1)
    rfm["trend_late_vs_early_ratio"] = rfm[late].sum(axis=1) / (rfm[early].sum(axis=1) + 1e-6)

    cat_dummies = tx.groupby("customer_id")["item_category"].value_counts().unstack(fill_value=0).add_prefix("cat_cnt_")
    rfm = rfm.merge(cat_dummies, on="customer_id", how="left")

    n_cat = tx.groupby("customer_id")["item_category"].nunique().reset_index()
    n_cat.columns = ["customer_id","n_categories"]
    rfm = rfm.merge(n_cat, on="customer_id", how="left")

    tx2 = tx.merge(customer[["customer_id","prefer_category"]], on="customer_id", how="left")
    tx2["cat_match"] = (tx2["item_category"] == tx2["prefer_category"]).astype(int)
    match = tx2.groupby("customer_id")["cat_match"].mean().reset_index()
    match.columns = ["customer_id","prefer_match_rate"]
    rfm = rfm.merge(match, on="customer_id", how="left")

    tx_s = tx.sort_values(["customer_id","trans_date"])
    tx_s["gap"] = tx_s.groupby("customer_id")["days_ago"].diff(-1).abs()
    gap = tx_s.groupby("customer_id")["gap"].agg(["mean","std","max"]).reset_index()
    gap.columns = ["customer_id","gap_mean","gap_std","gap_max"]
    rfm = rfm.merge(gap, on="customer_id", how="left")

    return rfm


# ──────────────────────────────────────────────
# 5. 병합 + 결측 처리 (final_predict.py와 동일)
# ──────────────────────────────────────────────
def build_master(customer_feat, finance_feat, tx_feat, base):
    df = base.copy()
    df = df.merge(customer_feat, on="customer_id", how="left")
    df = df.merge(finance_feat,  on="customer_id", how="left")
    df = df.merge(tx_feat,       on="customer_id", how="left")

    tx_cols = [c for c in df.columns if c.startswith(("freq_","amount_","month_cnt_","cat_cnt_"))]
    tx_scalar = ["recency","frequency","monetary","avg_amount","std_amount",
                 "installment_rate","online_rate","n_categories","prefer_match_rate",
                 "gap_mean","gap_std","gap_max","trend_late_vs_early","trend_late_vs_early_ratio"]
    df[tx_cols + tx_scalar] = df[tx_cols + tx_scalar].fillna(0)
    df["recency"]    = df["recency"].replace(0, 180)
    df["std_amount"] = df["std_amount"].fillna(0)
    df["gap_std"]    = df["gap_std"].fillna(0)
    df = df.fillna(0)
    return df


# ──────────────────────────────────────────────
# 6. 실행
# ──────────────────────────────────────────────
customer_feat = build_customer_features(customer)
finance_feat  = build_finance_features(finance)
tx_feat       = build_transaction_features(transaction, customer)

base   = customer[["customer_id"]].copy()
master = build_master(customer_feat, finance_feat, tx_feat, base)

# task1, task2 동일한 피처 (타겟 없음)
master.to_csv(OUT_DIR / "0409test_task1_final.csv", index=False)
master.to_csv(OUT_DIR / "0409test_task2_final.csv", index=False)

print()
print("=" * 55)
print(f"✅ test_task1_final.csv  shape={master.shape}  null={master.isnull().sum().sum()}")
print(f"✅ test_task2_final.csv  shape={master.shape}  null={master.isnull().sum().sum()}")
print("=" * 55)
print()
print("📌 SAS Viya 다음 단계:")
print("  [Task2] 0409train_task2_1_final.csv 로 LTV 모델 학습")
print("          → test_task2_final.csv 로 LTV 예측 후 제출")
print()
print("  [Task1] 0409train_task1_1_final.csv 로 Churn 모델 학습")
print("          → test_task1_final.csv 로 Churn 예측 후 제출")
print()
print("  ※ SAS Viya Role 설정")
print("     Task1: target_churn=Target / customer_id=ID / 나머지=Input")
print("     Task2: target_ltv=Target   / customer_id=ID / target_ltv_log=Rejected / 나머지=Input")