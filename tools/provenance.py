"""Reproducibility tooling.

    python tools/provenance.py manifest [results/final]   # SHA-256 of code, data manifest, env, results
    python tools/provenance.py determinism               # run one small scenario twice, require identical rows

The manifest is written to <dir>/PROVENANCE.json. It records:
* every source file under phmbench/, experiments/ and tools/;
* data/MANIFEST.json, which hashes the raw and processed data;
* the Python, OS and package versions;
* the SHA-256 of every result file in <dir>.

A reader can then check that a table came from exactly this code and data.
"""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
import tempfile
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PKGS = ["numpy", "pandas", "pyarrow", "scipy", "scikit-learn", "h5py", "lightgbm", "matplotlib", "tabulate"]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def manifest(res_dir: Path) -> None:
    code = {str(p.relative_to(ROOT)).replace("\\", "/"): sha(p)
            for d in ("phmbench", "experiments", "tools") for p in sorted((ROOT / d).rglob("*.py"))}
    env = {"python": sys.version, "platform": platform.platform(),
           "packages": {k: _ver(k) for k in PKGS}}
    results = {p.name: sha(p) for p in sorted(res_dir.glob("*")) if p.is_file() and p.name != "PROVENANCE.json"}
    data_manifest = ROOT / "data" / "MANIFEST.json"
    out = {"code_sha256": code, "code_digest": hashlib.sha256("".join(code.values()).encode()).hexdigest(),
           "data_manifest_sha256": sha(data_manifest) if data_manifest.exists() else None,
           "environment": env, "results_sha256": results}
    (res_dir / "PROVENANCE.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"wrote {res_dir / 'PROVENANCE.json'}: {len(code)} code files, {len(results)} result files, "
          f"code digest {out['code_digest'][:12]}")


def _ver(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def determinism() -> None:
    import pandas as pd
    args = ["--domain", "severson", "--seeds", "1", "--n-post", "40", "--shifts", "shorter-life batch (2017-06-30)",
            "--monitors", "betting,three-channel-b", "--modes", "ipcw-c-0.3,imputed", "--explore-frac", "0.3",
            "--p-alarm", "0.5"]
    with tempfile.TemporaryDirectory() as td:
        outs = []
        for r in (1, 2):
            o = Path(td) / f"run{r}.parquet"
            subprocess.run([sys.executable, "-W", "ignore", str(ROOT / "experiments" / "track_p.py"), *args,
                            "--out", str(o)], check=True, cwd=ROOT, capture_output=True)
            outs.append(pd.read_parquet(o))
        same = outs[0].equals(outs[1])
        print(f"{len(outs[0])} rows; identical across runs: {same}")
        if not same:
            sys.exit(1)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "manifest"
    if cmd == "manifest":
        manifest(Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "results" / "final")
    elif cmd == "determinism":
        determinism()
    else:
        sys.exit(__doc__)
