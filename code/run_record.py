# -*- coding: utf-8 -*-
"""Record of a run: software versions and the md5 of every script, data file and output file.

Run from the repository root after the other scripts:
    python code/run_record.py
Writes outputs/run_record.json.
"""
import os, json, hashlib, platform
import numpy, pandas, scipy, statsmodels, sklearn, patsy, matplotlib

OUT = os.path.join("outputs", "run_record.json")


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tree(folder):
    paths = sorted(os.path.join(d, f) for d, _, files in os.walk(folder) for f in files
                   if not f.startswith(".") and not f.endswith(".pyc"))
    return {p.replace(os.sep, "/"): md5(p) for p in paths if os.path.abspath(p) != os.path.abspath(OUT)}


record = {"python": platform.python_version(), "platform": platform.platform(), "numpy": numpy.__version__,
          "pandas": pandas.__version__, "scipy": scipy.__version__, "statsmodels": statsmodels.__version__,
          "scikit-learn": sklearn.__version__, "patsy": patsy.__version__, "matplotlib": matplotlib.__version__,
          "scripts_md5": tree("code"), "data_md5": tree("data"), "outputs_md5": tree("outputs")}
json.dump(record, open(OUT, "w"), indent=1, ensure_ascii=False)
print("written", OUT)
