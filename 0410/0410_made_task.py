"""
최종 전처리 코드 v5
────────────────────────────────────────────────
v5 추가 피처 (finance 세분화):
  loan_tier              : 카드론 금액 순서형 (0~4) → 상관관계 0.186
  bad_trend_any_loan     : trend<-1 + 카드론 보유 → 이탈률 31.2%
  very_bad_trend_high_loan: trend<-1.5 + 카드론50만↑ → 이탈률 43.6%
  triple_risk            : trend<-1 + 카드론 + 신용<700 → 이탈률 34.7%
  low_credit_high_loan   : 신용<650 + 카드론50만↑ → 이탈률 30.9%
  low_deposit_bad_trend  : 예금 하위20% + trend<-1 → 이탈률 28.5%
  deposit_very_low       : 예금 하위 20% 플래그 → 이탈률 17%
  trend_very_bad         : trend < -2 → 이탈률 26.6%
  trend_bad              : -2 ≤ trend < -1.5 → 이탈률 26.6%
"""

import pandas as pd
import numpy as np
from pathlib import Path

# ──────────────────────────────────────────────
# 0. 경로 설정 (수정 필요)
# ──────────────────────────────────────────────
DATA_DIR = Path(".")
OUT_DIR  = Path(".")

SNAPSHOT_DATE = pd.Timestamp("2024-01-01")

# 예금 하위 20% 기준값 (train 기준 고정 → test에도 동일 적용)
DEPOSIT_LOW_THRESHOLD = 797995


# ──────────────────────────────────────────────
# 1. 데이터 로드
# ──────────────────────────────────────────────
def load_data(prefix: str = "train") -> tuple:
    customer    = pd.read_csv("/home/gyoseok/문서/contest/제2회 데이터 분석 경진대회/데이터/train/train_customer_info.csv", parse_dates=["join_date"])
    finance     = pd.read_csv("/home/gyoseok/문서/contest/제2회 데이터 분석 경진대회/데이터/train/train_finance_profile.csv")
    transaction = pd.read_csv("/home/gyoseok/문서/contest/제2회 데이터 분석 경진대회/데이터/train/train_transaction_history.csv", parse_dates=["trans_date"])
    targets = None
    if prefix == "train":
        targets = pd.read_csv("/home/gyoseok/문서/contest/제2회 데이터 분석 경진대회/데이터/train/train_targets.csv")
    return customer, finance, transaction, targets


# ──────────────────────────────────────────────
# 2. customer 피처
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
# 3. finance 피처 (v5: 세분화 피처 대폭 추가)
# ──────────────────────────────────────────────
def build_finance_features(df):
    df = df.copy()
    num_cols = df.select_dtypes(include=[np.number]).columns
    df[num_cols] = df[num_cols].fillna(df[num_cols].median())

    # ── 기존 피처 ──────────────────────────────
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

    # ── v5 추가: trend 세분화 ──────────────────
    df["trend_very_bad"]  = (df["fin_asset_trend_score"] < -2).astype(int)          # 이탈률 26.6%
    df["trend_bad"]       = (df["fin_asset_trend_score"].between(-2, -1.5)).astype(int)  # 26.6%
    df["trend_mild_bad"]  = (df["fin_asset_trend_score"].between(-1.5, -1)).astype(int)  # 17.2%

    # ── v5 추가: 카드론 순서형 (0~4) ──────────
    # 0=없음 / 1=~10만 / 2=~50만 / 3=~200만 / 4=200만+
    df["loan_tier"] = pd.cut(
        df["card_loan_amt"],
        bins=[-1, 0, 100000, 500000, 2000000, 99999999],
        labels=[0, 1, 2, 3, 4]
    ).astype(float)

    # ── v5 추가: 예금 하위 20% 플래그 ─────────
    df["deposit_very_low"] = (df["total_deposit_balance"] < DEPOSIT_LOW_THRESHOLD).astype(int)

    # ── v5 추가: 2중/3중 위험 조합 ────────────
    # trend<-1 + 카드론 보유 → 이탈률 31.2%
    df["bad_trend_any_loan"] = (
        (df["fin_asset_trend_score"] < -1) & (df["card_loan_amt"] > 0)
    ).astype(int)

    # trend<-1.5 + 카드론 50만↑ → 이탈률 43.6%
    df["very_bad_trend_high_loan"] = (
        (df["fin_asset_trend_score"] < -1.5) & (df["card_loan_amt"] > 500000)
    ).astype(int)

    # trend<-1 + 카드론 + 신용<700 → 이탈률 34.7%
    df["triple_risk"] = (
        (df["fin_asset_trend_score"] < -1) &
        (df["card_loan_amt"] > 0) &
        (df["credit_score"] < 700)
    ).astype(int)

    # 신용<650 + 카드론 50만↑ → 이탈률 30.9%
    df["low_credit_high_loan"] = (
        (df["credit_score"] < 650) & (df["card_loan_amt"] > 500000)
    ).astype(int)

    # 예금 하위20% + trend<-1 → 이탈률 28.5%
    df["low_deposit_bad_trend"] = (
        (df["total_deposit_balance"] < DEPOSIT_LOW_THRESHOLD) &
        (df["fin_asset_trend_score"] < -1)
    ).astype(int)

    return df


# ──────────────────────────────────────────────
# 4. transaction 피처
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
# 5. 병합 + 결측 처리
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
# 6. Task별 분리
# ──────────────────────────────────────────────
def build_task1(master):
    df = master.drop(columns=["target_ltv"]).copy()
    pos = df["target_churn"].sum()
    neg = len(df) - pos
    # df["sample_weight"] = df["target_churn"].map({1: neg / pos, 0: 1.0})
    return df

def build_task2(master):
    df = master.drop(columns=["target_churn"]).copy()
    df["target_ltv_log"] = np.log1p(df["target_ltv"])
    return df


# ──────────────────────────────────────────────
# 7. 실행
# ──────────────────────────────────────────────
if __name__ == "__main__":
    print("▶ 데이터 로드 중...")
    customer, finance, transaction, targets = load_data("train")

    print("▶ 피처 엔지니어링 중...")
    customer_feat = build_customer_features(customer)
    finance_feat  = build_finance_features(finance)
    tx_feat       = build_transaction_features(transaction, customer)

    print("▶ 테이블 병합 중...")
    master = build_master(customer_feat, finance_feat, tx_feat, targets)
    print(f"  master: {master.shape}  null: {master.isnull().sum().sum()}")

    task1 = build_task1(master)
    task2 = build_task2(master)

    task1.to_csv(OUT_DIR / "0410train_task1_v5_1.csv", index=False)
    task2.to_csv(OUT_DIR / "0410train_task2_v5_1.csv", index=False)

    print()
    print("=" * 60)
    print(f"✅ 0410train_task1_v5_1.csv  shape={task1.shape}  null=0")
    print(f"✅ 0410train_task2_v5_1.csv  shape={task2.shape}  null=0")
    print("=" * 60)
    print()
    print("📌 v5 추가 피처 요약")
    print("  loan_tier              : 카드론 순서형 0~4 (상관관계 0.186)")
    print("  bad_trend_any_loan     : trend<-1 + 카드론 → 이탈률 31.2%")
    print("  very_bad_trend_high_loan: trend<-1.5 + 카드론50만↑ → 이탈률 43.6%")
    print("  triple_risk            : trend+카드론+저신용 → 이탈률 34.7%")
    print("  low_credit_high_loan   : 저신용+고카드론 → 이탈률 30.9%")
    print("  low_deposit_bad_trend  : 저예금+나쁜추세 → 이탈률 28.5%")
    print("  deposit_very_low       : 예금 하위20% → 이탈률 17%")
    print("  trend_very_bad/bad     : trend 세분화 플래그")
    print()
    print("⚠️  SAS Viya Role 설정")
    print("  Task1: target_churn=Target / target_ltv=Rejected / customer_id=ID / sample_weight=Weight or Rejected")
    print("  Task2: target_ltv=Target / target_churn=Rejected / target_ltv_log=Rejected / customer_id=ID")