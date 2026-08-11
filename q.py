import sys, duckdb

con = duckdb.connect("cfpb.duckdb")

arg = " ".join(sys.argv[1:])
sql = open(arg).read() if arg.endswith(".sql") else arg

for stmt in [s.strip() for s in sql.split(";") if s.strip()]:
    label = next(l for l in stmt.splitlines() if not l.strip().startswith("--"))
    print(f"\n--- {label[:70]}")
    res = con.sql(stmt)
    if res is not None:
        res.show()
    else:
        print("ok")