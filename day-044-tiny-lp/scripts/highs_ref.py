#!/usr/bin/env python3
"""Reference results from HiGHS for a set of MPS files.

usage: highs_ref.py [--time T] files... > ref.txt
Prints: name status objective rows cols nonzeros seconds nodes
Needs highspy (pip install highspy) in the Python that runs it.
"""
import gzip, os, sys, tempfile, time
import highspy

args = sys.argv[1:]
limit = None
if args and args[0] == "--time":
    limit = float(args[1]); args = args[2:]
print("# name status objective rows cols nonzeros seconds nodes   (HiGHS %s)" % highspy.Highs().version())
for f in args:
    path = f
    if f.endswith(".gz"):
        tmp = tempfile.NamedTemporaryFile(suffix=".mps", delete=False)
        tmp.write(gzip.open(f).read()); tmp.close(); path = tmp.name
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", 1)
    if limit:
        h.setOptionValue("time_limit", limit)
    h.readModel(path)
    t = time.time(); h.run(); dt = time.time() - t
    lp = h.getLp(); info = h.getInfo()
    nodes = info.mip_node_count if info.mip_node_count >= 0 else 0
    status = h.modelStatusToString(h.getModelStatus()).replace(" ", "_")
    print(os.path.basename(f), status, repr(info.objective_function_value), lp.num_row_, lp.num_col_,
          len(lp.a_matrix_.index_), "%.3f" % dt, nodes, flush=True)
