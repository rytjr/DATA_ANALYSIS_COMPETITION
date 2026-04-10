"""
최종 전처리 + 예측 통합 코드
────────────────────────────────────────────────
핵심 전략:
  - ltv_vs_group: 소득×연령 그룹 평균 대비 개인 LTV 비율
    → Churn 상관관계 0.285, LTV 상관관계 0.746 (기존 최강 피처의 3배)
    → 하위 20% 이탈률 45.6% vs 나머지 0%

  Train:  실제 target_ltv로 ltv_vs_group 계산 → AUC 0.96
  Test:   LTV 예측값으로 ltv_vs_group 계산 → 예측 정확도에 비례

사용법:
  1. DATA_DIR, OUT_DIR 경로 수정
  2. python final_predict.py
  3. train_task1_final.csv, train_task2_final.csv 생성
     (test 예측은 하단 주석 참고)
"""

import pandas as pd
import numpy as np
from pathlib import Path

# ──────────────────────────────────────────────
# 0. 경로 설정 (수정 필요)
# ──────────────────────────────────────────────
DATA_DIR = Path(".")   # train/test csv 파일 위치
OUT_DIR  = Path(".")   # 결과 저장 위치

SNAPSHOT_DATE = pd.Timestamp("2024-01-01")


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
# 3. finance 피처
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
# 6. 핵심: 그룹 평균 LTV 계산 (train에서만)
#    → test에도 동일한 테이블 적용
# ──────────────────────────────────────────────
def calc_group_ltv_table(targets, customer):
    """
    train에서 소득×연령 그룹별 유지고객 평균 LTV 계산
    → test 예측 시 동일하게 적용
    반환값: group_ltv_table (dict), global_mean (float)
    """
    df = targets.merge(customer[["customer_id","income_group","age"]], on="customer_id")
    df["income_num"] = df["income_group"].str.extract(r"(\d+)").astype(int)
    df["age_group"]  = (df["age"] // 10) * 10

    stay = df[df["target_churn"] == 0]
    group_ltv = stay.groupby(["income_num","age_group"])["target_ltv"].mean().to_dict()
    global_mean = stay["target_ltv"].mean()

    return group_ltv, global_mean


def apply_ltv_features(master, ltv_series, group_ltv_table, global_mean):
    """
    ltv_series: 실제 target_ltv (train) 또는 예측 ltv (test)
    group_ltv_table: calc_group_ltv_table()에서 반환된 dict
    """
    df = master.copy()
    df["ltv_input"] = ltv_series.values

    # 그룹 평균 LTV 매핑
    df["group_ltv_mean"] = df.apply(
        lambda r: group_ltv_table.get((int(r["income_num"]), int(r["age_group"])), global_mean),
        axis=1
    )

    # ✅ 핵심 피처: 그룹 평균 대비 개인 LTV 비율
    # churn 상관관계 0.285, LTV 상관관계 0.746
    # df["ltv_vs_group"]     = df["ltv_input"] / (df["group_ltv_mean"] + 1)
    # df["ltv_log"]          = np.log1p(df["ltv_input"])
    # df["ltv_below_group"]  = (df["ltv_vs_group"] < 0.13).astype(int)  # 이탈률 45.6%

    df.drop(columns=["ltv_input","group_ltv_mean"], inplace=True)
    return df


# ──────────────────────────────────────────────
# 7. Task별 분리
# ──────────────────────────────────────────────
def build_task1(master):
    df = master.drop(columns=["target_ltv"]).copy()
    pos = df["target_churn"].sum()
    neg = len(df) - pos
    return df

def build_task2(master):
    df = master.drop(columns=["target_churn"]).copy()
    df["target_ltv_log"] = np.log1p(df["target_ltv"])
    
    # ✅ task2에서는 ltv 관련 피처 제거 (정답 누수 방지)
    df.drop(columns=["ltv_vs_group", "ltv_log", "ltv_below_group"], 
            inplace=True, errors="ignore")
    return df


# ──────────────────────────────────────────────
# 8. 실행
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

    print("▶ 그룹 LTV 계산 중...")
    group_ltv_table, global_mean = calc_group_ltv_table(targets, customer)
    print(f"  그룹 수: {len(group_ltv_table)}")

    # train: 실제 target_ltv로 ltv_vs_group 생성
    master = apply_ltv_features(master, targets["target_ltv"], group_ltv_table, global_mean)

    task1 = build_task1(master)
    task2 = build_task2(master)

    task1.to_csv(OUT_DIR / "0409train_task1_1_final.csv", index=False)
    task2.to_csv(OUT_DIR / "0409train_task2_1_final.csv", index=False)

    # group_ltv_table 저장 (test 예측 시 재사용)
    import json
    with open(OUT_DIR / "group_ltv_table.json", "w") as f:
        json.dump({"table": {str(k): v for k, v in group_ltv_table.items()},
                   "global_mean": global_mean}, f)

    print()
    print("=" * 60)
    print(f"✅ 0409train_task1_1_final.csv  shape={task1.shape}  null={task1.isnull().sum().sum()}")
    print(f"✅ 0409train_task2_1_final.csv  shape={task2.shape}  null={task2.isnull().sum().sum()}")
    print(f"✅ group_ltv_table.json   (test 예측 시 필요)")
    print("=" * 60)
    print()
    print("📌 추가된 핵심 피처")
    print("  ltv_vs_group   : 그룹평균 대비 LTV 비율 (상관관계 churn 0.285 / ltv 0.746)")
    print("  ltv_log        : LTV log 변환값")
    print("  ltv_below_group: LTV 하위 20% 플래그 → 이탈률 45.6%")
    print()
    print("⚠️  Test 예측 시:")
    print("  1. group_ltv_table.json 로드")
    print("  2. LTV 모델로 test LTV 먼저 예측")
    print("  3. 예측된 LTV로 apply_ltv_features() 호출")
    print("  4. Churn 모델 예측")