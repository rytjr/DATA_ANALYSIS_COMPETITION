"""
Test LTV 예측값으로 ltv_vs_group 계산 후 test_task1_final.csv 생성
"""

import pandas as pd
import numpy as np
import json
from pathlib import Path

# ──────────────────────────────────────────────
# 0. 경로 설정 (수정 필요)
# ──────────────────────────────────────────────
DATA_DIR = Path(".")
OUT_DIR  = Path(".")


# ──────────────────────────────────────────────
# 1. 파일 로드
# ──────────────────────────────────────────────
print("▶ 파일 로드 중...")
test     = pd.read_csv(DATA_DIR / "test_task2_2_final.csv")
ltv_pred = pd.read_csv(DATA_DIR / "test_ltv_pred.csv")

with open(DATA_DIR / "group_ltv_table.json") as f:
    saved = json.load(f)
    group_ltv_table = {eval(k): v for k, v in saved["table"].items()}
    global_mean = saved["global_mean"]

print(f"  test:     {test.shape}")
print(f"  ltv_pred: {ltv_pred.shape}")
print(f"  그룹 수:  {len(group_ltv_table)}")


# ──────────────────────────────────────────────
# 2. LTV 예측값 병합
# ──────────────────────────────────────────────
ltv_col = [c for c in ltv_pred.columns if c != "customer_id"][0]
print(f"  LTV 예측 컬럼명: {ltv_col}")

test = test.merge(ltv_pred[["customer_id", ltv_col]], on="customer_id", how="left")

# ✅ 문자열로 읽혔을 경우 숫자로 변환
test[ltv_col] = pd.to_numeric(test[ltv_col], errors="coerce").fillna(0)

# ✅ target_ltv 직접 학습 → 역변환 불필요
test["predicted_ltv"] = test[ltv_col]
test.drop(columns=[ltv_col], inplace=True)

print(f"  예측 LTV 분포: min={test['predicted_ltv'].min():.0f} / median={test['predicted_ltv'].median():.0f} / max={test['predicted_ltv'].max():.0f}")


# ──────────────────────────────────────────────
# 3. ltv_vs_group 계산 (train 그룹 평균 그대로 사용)
# ──────────────────────────────────────────────
print("▶ ltv_vs_group 계산 중...")

test["group_ltv_mean"] = test.apply(
    lambda r: group_ltv_table.get(
        (int(r["income_num"]), int(r["age_group"])), global_mean
    ),
    axis=1
)

test["ltv_vs_group"]    = test["predicted_ltv"] / (test["group_ltv_mean"] + 1)
test["ltv_log"]         = np.log1p(test["predicted_ltv"])
test["ltv_below_group"] = (test["ltv_vs_group"] < 0.13).astype(int)

test.drop(columns=["group_ltv_mean", "predicted_ltv"], inplace=True)


# ──────────────────────────────────────────────
# 4. 저장
# ──────────────────────────────────────────────
test.to_csv(OUT_DIR / "0408test_task1_final.csv", index=False)

print()
print("=" * 55)
print(f"✅ test_task1_final.csv  shape={test.shape}  null={test.isnull().sum().sum()}")
print("=" * 55)
print()
print("📌 다음 단계:")
print("  SAS Viya에서 train_task1_final.csv로 Churn 모델 학습")
print("  → test_task1_final.csv로 Churn 예측 후 제출")