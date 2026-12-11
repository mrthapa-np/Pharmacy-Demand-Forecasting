# Makes the simulated sales file (seed 2026) and the true demand file for Pharmacies C and D
# Run: python make_sales.py
import sys
src = open("06_multiseed.py").read()
src = src[:src.index("# 3. Running each seed")]
sys.argv = [sys.argv[0], "--data", "."]
exec(compile(src, "06_multiseed.py", "exec"))
df = simulate(2026, oracle_out="oracle_expected_weekly_C_D.csv")
df.to_csv("pharmacy_sales_2024_2025.csv", index=False)
print(df.shape, df.groupby("pharmacy_id").units_dispensed.sum().round().to_dict())
