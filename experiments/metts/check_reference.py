"""Compare the ED columns of examples/output/metts_B<k>.dat (ED computed by the benchmark script)
with data/reference/B<k>.dat, and METTS - reference in units of the error bar."""
import os
import sys

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")


def read(path):
    header, rows = None, []
    for line in open(path):
        if line.startswith("#"):
            toks = line[1:].split()
            if len(toks) > 2 and toks[0] == "beta" and toks[1] == "T":
                header = toks
            continue
        if line.strip() and header is not None:
            vals = line.split()
            if len(vals) == len(header):
                rows.append([float(v) for v in vals])
    return header, rows


def main(ids):
    for k in ids:
        mpath = os.path.join(ROOT, "examples", "output", f"metts_{k}.dat")
        rpath = os.path.join(ROOT, "data", "reference", f"{k}.dat")
        if not os.path.exists(mpath):
            print(f"{k}: no {mpath}")
            continue
        mh, mrows = read(mpath)
        if not os.path.exists(rpath):
            print(f"{k}: no reference file")
            continue
        rh, rrows = read(rpath)
        rb = {round(r[0], 6): r for r in rrows}
        maxdiff, nz, z1, z2, zmax = 0.0, 0, 0, 0, 0.0
        for row in mrows:
            b = round(row[0], 6)
            if b not in rb:
                print(f"{k}: beta {b} not in reference")
                continue
            ref = rb[b]
            for j, name in enumerate(mh):
                if name.endswith("_ED"):
                    col = name
                    if col in rh:
                        maxdiff = max(maxdiff, abs(row[j] - ref[rh.index(col)]))
                # Match error columns by name: docc and density are observables too.
                if name.endswith("_metts"):
                    base = name[: -len("_metts")]
                    dcol = "d" + name
                    rcol = base + "_ED"
                    if dcol in mh and rcol in rh:
                        err = row[mh.index(dcol)]
                        diff = row[j] - ref[rh.index(rcol)]
                        if err > 0:
                            z = diff / err
                            nz += 1
                            z1 += abs(z) < 1
                            z2 += abs(z) < 2
                            zmax = max(zmax, abs(z))
                        elif abs(diff) > 1e-8:
                            print(f"{k}: beta {b} {base}: zero error bar but diff {diff:.2e}")
        print(f"{k}: max |ED(benchmark) - reference| = {maxdiff:.2e}; METTS vs reference: "
              f"{z1}/{nz} within 1σ, {z2}/{nz} within 2σ, max |Δ/σ| = {zmax:.2f}")


if __name__ == "__main__":
    main(sys.argv[1:] or ["B1", "B2", "B5", "B6", "B7"])
