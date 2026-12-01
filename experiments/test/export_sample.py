import duckdb

con = duckdb.connect("data/duck/bkk_traffic_features_clean.duckdb", read_only=True)
df = con.execute("SELECT * FROM gold.ml_features_15m LIMIT 200000").df()
con.close()

df.to_csv("data/export/sample_200000.csv", index=False, encoding="utf-8-sig")
print(df.shape)
