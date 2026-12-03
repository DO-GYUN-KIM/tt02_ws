import sys, json, pymupdf
d = pymupdf.open(sys.argv[1]); p = d[0]
dr = p.get_drawings()
cols = {}
for g in dr:
    k = (tuple(round(c, 2) for c in g["color"]) if g.get("color") else None,
         tuple(round(c, 2) for c in g["fill"]) if g.get("fill") else None, round(g.get("width") or 0, 2))
    cols.setdefault(k, []).append(g)
for k, v in cols.items():
    rs = [g["rect"] for g in v]
    x0 = min(r.x0 for r in rs); y0 = min(r.y0 for r in rs); x1 = max(r.x1 for r in rs); y1 = max(r.y1 for r in rs)
    print(k, len(v), "items", sum(len(g["items"]) for g in v), "bbox", round(x0,1), round(y0,1), round(x1,1), round(y1,1))
