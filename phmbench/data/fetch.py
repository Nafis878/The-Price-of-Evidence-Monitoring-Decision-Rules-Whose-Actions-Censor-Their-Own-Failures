"""Download the core raw datasets, convert them, and keep only the compact processed files.

Used both by the Colab setup notebook (output folder in Google Drive) and on a local machine::

    python -m phmbench.data.fetch --out data

Raw files go to a temporary folder and are deleted once converted. ``<out>/MANIFEST.json``
records the URL, size and SHA-256 of every raw download and every saved file. Re-running
skips everything already recorded, and interrupted downloads resume.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import shutil
import subprocess
import time
import zipfile

from phmbench.data import dashlink_prep, ncmapss_prep, severson_prep

S3 = "https://phm-datasets.s3.amazonaws.com/"
MATR = "https://data.matr.io/1/api/v1/file/"
# (output folder, url, local name, bytes, how to process). Sizes checked against the servers on 2026-11-09.
SOURCES = [
    ("cmapss", S3 + "NASA/6.+Turbofan+Engine+Degradation+Simulation+Data+Set.zip", "cmapss.zip", 12_429_152, "keep_files"),
    ("ncmapss", S3 + "NASA/17.+Turbofan+Engine+Degradation+Simulation+Data+Set+2.zip", "ncmapss.zip", 15_760_443_389, "ncmapss_zip"),
    ("ncmapss", S3 + "Data_Challenge_2021_N-CMAPSS_DS_Validation_f.h5", "N-CMAPSS_PHM2021_Validation.h5", 2_943_790_896, "ncmapss_h5"),
    ("battery_severson", MATR + "5c86c0b5fa2ede00015ddf66/download", "batch_2017-05-12.mat", 3_025_320_241, "matr"),
    ("battery_severson", MATR + "5c86bf13fa2ede00015ddd82/download", "batch_2017-06-30.mat", 2_007_331_155, "matr"),
    ("battery_severson", MATR + "5c86bd64fa2ede00015ddbb2/download", "batch_2018-04-12.mat", 3_236_690_412, "matr"),
    ("battery_severson", MATR + "5dcef152110002c7215b2c90/download", "batch_2019-01-24.mat", 2_601_295_745, "matr"),
]
# Further datasets, mirrored on Hugging Face (originals: NASA PCoE / PHM Society / NASA DASHlink).
HF = "https://huggingface.co/datasets/abdu11ahmahm00d/papers-dataset-corpus/resolve/main/corpus/"
_PHM24 = HF + "phm-na-2024%20(field%20dataset%201)/"
_DASH = HF + "dashlink%20(field%20dataset%202)/archives/"
EXTRA_SOURCES = [
    ("phm08", HF + "phm08/Challenge_Data.zip", "phm08_Challenge_Data.zip", 5_842_715, "keep_files"),
    ("phm2024", _PHM24 + "PHM2024_training_data.zip", "PHM2024_training_data.zip", 22_557_757, "keep_files"),
    ("phm2024", _PHM24 + "PHM2024_validation_data.zip", "PHM2024_validation_data.zip", 350_754, "keep_files"),
    ("phm2024", _PHM24 + "PHM2024_test_data.zip", "PHM2024_test_data.zip", 359_719, "keep_files"),
] + [
    ("dashlink", _DASH + f"Tail_687_{i}.zip", f"Tail_687_{i}.zip", size, "dashlink_zip")
    for i, size in enumerate([837_837_074, 837_334_163, 836_679_202, 838_128_255, 837_762_029,
                              838_845_723, 838_512_845, 837_830_084, 454_583_276], start=1)
]
PEAK_TEMP_GB = 35  # N-CMAPSS: outer zip + inner zip, or inner zip + one .h5


class Fetcher:
    def __init__(self, out: pathlib.Path, scratch: pathlib.Path):
        self.out, self.scratch = pathlib.Path(out), pathlib.Path(scratch)
        self.out.mkdir(parents=True, exist_ok=True)
        self.scratch.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.out / "MANIFEST.json"
        self.manifest = json.loads(self.manifest_path.read_text()) if self.manifest_path.exists() else {}
        for k in ("raw", "files", "done"):
            self.manifest.setdefault(k, {})

    # ---- bookkeeping -------------------------------------------------------------------
    def save_manifest(self):
        self.manifest["updated"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        tmp = self.manifest_path.with_suffix(".json.partial")
        tmp.write_text(json.dumps(self.manifest, indent=2, sort_keys=True))
        tmp.replace(self.manifest_path)

    def mark_done(self, key):
        self.manifest["done"][key] = True
        self.save_manifest()

    @staticmethod
    def sha256(path):
        h = hashlib.sha256()
        with open(path, "rb") as f:
            while chunk := f.read(16 << 20):
                h.update(chunk)
        return h.hexdigest()

    def download(self, url, dest, expected):
        """Resumable download; checks the size and records the SHA-256."""
        if not (dest.exists() and dest.stat().st_size == expected):
            subprocess.run(["curl", "-L", "-#", "-C", "-", "--retry", "20", "--retry-all-errors",
                            "--retry-delay", "5", "-o", str(dest), url], check=True)
        got = dest.stat().st_size
        if got != expected:
            raise RuntimeError(f"{dest.name}: got {got} bytes, expected {expected}. Run again to resume.")
        self.manifest["raw"][url] = {"bytes": got, "sha256": self.sha256(dest), "name": dest.name}
        self.save_manifest()

    def save(self, src, folder, source_url):
        """Copy one processed file into <out>/<folder>/ and record its SHA-256."""
        dst = self.out / folder / src.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.resolve() != dst.resolve():
            shutil.copyfile(src, dst)
        self.manifest["files"][f"{folder}/{src.name}"] = {
            "bytes": src.stat().st_size, "sha256": self.sha256(src), "derived_from": source_url}
        self.save_manifest()

    # ---- archives ----------------------------------------------------------------------
    def extract_member(self, z, member):
        out = self.scratch / pathlib.PurePosixPath(member.filename).name
        with z.open(member) as src, open(out, "wb") as dst:
            shutil.copyfileobj(src, dst, 16 << 20)
        return out

    def files_in_zip(self, zpath):
        """Every file inside a zip, unpacking nested zips; yields (zipfile, member)."""
        with zipfile.ZipFile(zpath) as z:
            for m in z.infolist():
                name = pathlib.PurePosixPath(m.filename)
                if m.is_dir() or "__MACOSX" in name.parts or name.name.startswith("._"):
                    continue
                if name.suffix.lower() == ".zip":
                    inner = self.extract_member(z, m)
                    yield from self.files_in_zip(inner)
                    inner.unlink()
                else:
                    yield z, m

    # ---- converters --------------------------------------------------------------------
    def convert_ncmapss(self, h5, folder, url, done_key):
        out = self.scratch / "out"
        shutil.rmtree(out, ignore_errors=True)
        try:
            for p in ncmapss_prep.process_file(h5, out):
                self.save(p, folder, url)
        except (OSError, RuntimeError) as e:   # DS08d-010 is truncated/corrupt in NASA's archive
            print("  EXCLUDED (unreadable at source):", h5.name, "-", str(e)[:120], flush=True)
            self.manifest.setdefault("excluded", {})[done_key] = f"unreadable at source: {str(e)[:200]}"
        shutil.rmtree(out, ignore_errors=True)
        self.mark_done(done_key)

    def run(self, sources=SOURCES):
        for folder, url, name, size, kind in sources:
            if self.manifest["done"].get(url):
                print("ok     ", name, flush=True)
                continue
            print("==", name, f"({size / 1e9:.2f} GB)", flush=True)
            local = self.scratch / name
            self.download(url, local, size)

            if kind == "keep_files":
                for z, m in self.files_in_zip(local):
                    f = self.extract_member(z, m)
                    self.save(f, folder, url)
                    f.unlink()

            elif kind == "ncmapss_zip":
                # Outer zip -> inner data_set.zip -> one .h5 per sub-dataset. Each .h5 is converted
                # and deleted before the next is unpacked, so the temporary disk never holds them all.
                with zipfile.ZipFile(local) as z:
                    inner = [self.extract_member(z, m) for m in z.infolist() if m.filename.lower().endswith(".zip")]
                local.unlink()  # closed first, so the space is really freed
                for inner_zip in inner:
                    for z, m in self.files_in_zip(inner_zip):
                        member = pathlib.PurePosixPath(m.filename).name
                        key = f"{url}#{member}"
                        if self.manifest["done"].get(key):
                            print("  ok   ", member, flush=True)
                            continue
                        raw = self.extract_member(z, m)
                        print("  convert", member, f"({m.file_size / 1e9:.2f} GB)", flush=True)
                        if member.endswith(".h5"):
                            self.convert_ncmapss(raw, folder, url, key)
                        else:  # documentation files are small: keep them as they are
                            self.save(raw, folder, url)
                            self.mark_done(key)
                        raw.unlink()
                    inner_zip.unlink()

            elif kind == "ncmapss_h5":
                self.convert_ncmapss(local, folder, url, f"{url}#{name}")

            elif kind == "matr":
                out = self.scratch / "out"
                shutil.rmtree(out, ignore_errors=True)
                print("  convert (reads ~100k cycles; takes a few minutes)", flush=True)
                for p in severson_prep.process_batch(local, out, name.removesuffix(".mat")):
                    self.save(p, folder, url)
                shutil.rmtree(out, ignore_errors=True)

            elif kind == "dashlink_zip":
                # ~650 flights per archive; each .mat is unpacked, summarised and deleted.
                rows, skipped = [], 0
                with zipfile.ZipFile(local) as z:
                    for m in z.infolist():
                        if not m.filename.lower().endswith(".mat"):
                            continue
                        raw = self.extract_member(z, m)
                        try:
                            rows += dashlink_prep.flight_rows(raw)
                        except Exception as e:  # a few flights are truncated or lack ALT
                            skipped += 1
                            print("  skip", m.filename, type(e).__name__, e, flush=True)
                        raw.unlink()
                print(f"  {len(rows) // 4} flights converted, {skipped} skipped", flush=True)
                out = self.scratch / "out"
                out.mkdir(parents=True, exist_ok=True)
                p = out / f"{name.removesuffix('.zip')}_engine_flights.parquet"
                dashlink_prep.to_frame(rows).to_parquet(p, compression="zstd", index=False)
                self.save(p, folder, url)
                shutil.rmtree(out, ignore_errors=True)

            else:
                raise ValueError(f"unknown kind {kind!r}")

            if local.exists():
                local.unlink()
            self.mark_done(url)
        print("Finished. Manifest:", self.manifest_path, flush=True)

    def summary(self):
        per = {}
        for k, v in self.manifest["files"].items():
            n, b = per.get(k.split("/", 1)[0], (0, 0))
            per[k.split("/", 1)[0]] = (n + 1, b + v["bytes"])
        for d, (n, b) in sorted(per.items()):
            print(f"{d:18s} {n:4d} files {b / 1e9:7.3f} GB")
        print(f"{'total':18s}      {sum(b for _, b in per.values()) / 1e9:13.3f} GB")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=pathlib.Path, help="folder for processed files + MANIFEST.json")
    ap.add_argument("--scratch", type=pathlib.Path, help="temporary folder for raw files (default: <out>/_scratch)")
    ap.add_argument("--extra", action="store_true", help="also fetch PHM08, PHM NA 2024 and DASHlink Tail 687")
    ap.add_argument("--only", default="", help="comma list of source file names, e.g. cmapss.zip,ncmapss.zip")
    args = ap.parse_args()
    sources = SOURCES + (EXTRA_SOURCES if args.extra else [])
    if args.only:
        want = args.only.split(",")
        sources = [s for s in sources if s[2] in want]
    scratch = args.scratch or args.out / "_scratch"
    scratch.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(scratch).free / 1e9
    print(f"Temporary disk free: {free_gb:.0f} GB (needs about {PEAK_TEMP_GB} GB at peak)", flush=True)
    if free_gb < PEAK_TEMP_GB:
        raise SystemExit("Not enough free disk for the temporary raw files.")
    fetcher = Fetcher(args.out, scratch)
    fetcher.run(sources)
    fetcher.summary()
    shutil.rmtree(scratch, ignore_errors=True)


if __name__ == "__main__":
    main()
