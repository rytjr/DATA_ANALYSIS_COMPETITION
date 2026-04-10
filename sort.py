import pandas as pd

# CSV 파일 불러오기
df = pd.read_csv("table_0409_TASK1_FOREST.csv")

# customer_id 기준 정렬
df = df.sort_values(by="customer_id")

# 결과 저장 (선택)
df.to_csv("sorted1_file.csv", index=False)