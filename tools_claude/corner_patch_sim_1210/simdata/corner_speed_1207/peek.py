import sys, glob, pickle, pandas as pd
r = []
for f in glob.glob(sys.argv[1] + "/**/*.pkl", recursive=True): r += pickle.load(open(f, "rb"))
d = pd.DataFrame(r); print(d[["bag", "det", "seed", "corner", "sim_min", "sim_dep", "vcor", "vmax", "spd", "spdv"]].to_string())
