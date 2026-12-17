"""Loopback-only interface for the standard Python indexing pipeline."""

import argparse
import base64
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import tempfile
import threading
import webbrowser
import zipfile
from uuid import uuid4

from src.pipelines.runner import execute
from src.web import solver
from src.web.model import Archive, Results
import numpy as np

ROOT = Path(__file__).parent
FILES = {
    "": "text/html; charset=utf-8",
    "style.css": "text/css",
    "structure.js": "text/javascript",
    "structure.json": "application/json",
    "planes.js": "text/javascript",
    "app.js": "text/javascript",
    "worker.js": "text/javascript",
    "reference.json": "application/json",
}


def pixels(image):
    signal = np.log1p(np.maximum(image.astype(float) - np.median(image), 0))
    return base64.b64encode(
        np.minimum(255, 255 * signal / max(1, np.percentile(signal, 99.99))).astype(
            np.uint8
        )
    )


def search_roots():
    home = Path.home()
    roots = [Path("data"), home / "Downloads", home / "Desktop", home / "Documents"]
    return [r.resolve() for r in roots if r.is_dir() and not r.is_symlink()]


def scan(depth=3, expected=664):
    """Find PED archives (ZIP files holding the 664 TIFF patterns) and CIF files near the usual places."""
    archives, cifs, seen = [], [], set()

    def walk(folder, level):
        try:
            entries = list(os.scandir(folder))
        except OSError:
            return
        for e in entries:
            p = Path(e.path)
            if e.is_dir(follow_symlinks=False):
                if (
                    level < depth
                    and not e.name.startswith((".", "__"))
                    and e.name not in ("node_modules", ".venv", "AppData")
                ):
                    walk(p, level + 1)
                continue
            if not e.is_file(follow_symlinks=False):
                continue
            key = os.path.normcase(str(p))
            if key in seen:
                continue
            seen.add(key)
            low = e.name.lower()
            try:
                if not low.endswith((".zip", ".cif")):
                    continue
                stat = e.stat(follow_symlinks=False)
                size = stat.st_size
                identity = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)
                if low.endswith(".zip"):
                    with zipfile.ZipFile(p) as z:
                        tifs = sum(
                            n.lower().endswith((".tif", ".tiff")) for n in z.namelist()
                        )
                        has_cif = any(n.lower().endswith(".cif") for n in z.namelist())
                    if tifs >= 1:
                        archives.append(
                            dict(
                                path=str(p),
                                identity=identity,
                                name=e.name,
                                folder=str(p.parent),
                                size=size,
                                tiffs=tifs,
                                ok=tifs == expected,
                                cif_inside=has_cif,
                            )
                        )
                elif low.endswith(".cif") and size < 64 * 2**20:
                    cifs.append(
                        dict(
                            path=str(p),
                            identity=identity,
                            name=e.name,
                            folder=str(p.parent),
                            size=size,
                        )
                    )
            except (OSError, zipfile.BadZipFile):
                pass

    for root in search_roots():
        walk(root, 0)
    archives.sort(key=lambda f: (not f["ok"], f["name"]))
    cifs.sort(key=lambda f: ("acsala" not in f["name"].lower(), f["name"]))
    return dict(archives=archives[:20], cifs=cifs[:20])


def read_cif(text):
    """Unit cell, space group and non-hydrogen atoms (Cartesian, Å) of the first crystal block of a CIF."""
    import gemmi

    doc = gemmi.cif.read_string(text)
    block = next((b for b in doc if b.find_value("_cell_length_a")), None)
    if block is None:
        raise ValueError("No unit cell (_cell_length_a) in this CIF.")
    st = gemmi.make_small_structure_from_block(block)
    c = st.cell
    if not all(
        block.find_value("_cell_" + field) not in (None, "?", ".")
        for field in (
            "length_a",
            "length_b",
            "length_c",
            "angle_alpha",
            "angle_beta",
            "angle_gamma",
        )
    ):
        raise ValueError("Incomplete CIF cell parameters.")
    atoms = []
    for s in st.sites:
        if s.element.name in ("H", "D"):
            continue
        p = c.orthogonalize(s.fract)
        if len(atoms) >= 1000:
            raise ValueError("Molecule preview supports up to 1000 non-H sites.")
        atoms.append(
            dict(
                label=s.label,
                el=s.element.name,
                xyz=[round(p.x, 4), round(p.y, 4), round(p.z, 4)],
            )
        )
    if not atoms or not np.isfinite(c.volume) or c.volume <= 0:
        raise ValueError("Expected a valid unit cell and non-H atom positions.")
    return dict(
        block=block.name,
        spacegroup=st.spacegroup_hm
        or (block.find_value("_space_group_name_H-M_alt") or "").strip("'"),
        cell=[round(v, 4) for v in (c.a, c.b, c.c, c.alpha, c.beta, c.gamma)],
        atoms=atoms,
    )


class Server(ThreadingHTTPServer):
    daemon_threads = False

    def __init__(self, folder, output):
        super().__init__(("127.0.0.1", 0), Handler)
        self.origin = f"http://127.0.0.1:{self.server_port}"
        self.folder = folder
        self.output = output
        self.archives = {}
        self.solvable = {
            "reference": json.loads((ROOT / "reference.json").read_text())[
                "hkl"
            ].encode("ascii")
        }
        self.found = {}
        self.lock = threading.Lock()


class Handler(BaseHTTPRequestHandler):
    def send(self, data, kind="text/plain; charset=utf-8", status=200):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; img-src 'self' data:; frame-ancestors 'none'",
        )
        self.end_headers()
        self.wfile.write(data)

    def local(self):
        return "http://" + self.headers.get("Host", "") == self.server.origin

    def do_GET(self):
        key = self.path[1:]
        if not self.local() or key not in FILES:
            return self.send_error(404)
        data = (ROOT / (key or "index.html")).read_bytes()
        if not key:
            data = data.replace(b"<!--HELP-->", (ROOT / "help.html").read_bytes())
        self.send(data, FILES[key])

    def selection(self, kind: str, length: int) -> Path:
        token = self.rfile.read(length).decode("ascii")
        item = self.server.found.get(token)
        if item is None or item[0] != kind:
            raise ValueError("Selection expired. Search again.")
        _, path, identity = item
        stat = path.lstat()
        if (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns) != identity:
            raise ValueError("File changed. Search again.")
        return path

    def do_POST(self):
        if (
            not self.local()
            or self.headers.get("Origin") != self.server.origin
            or self.headers.get("X-Local-App") != "1"
        ):
            return self.send_error(403)
        try:
            n = int(self.headers.get("Content-Length", "0"))
            if not 0 <= n <= 2**31 or self.headers.get("Transfer-Encoding"):
                return self.send_error(413)
            if self.path.startswith("/pixels/") and 0 < n <= 4096:
                archive = self.server.archives[self.path[8:]]
                name = self.rfile.read(n).decode()
                return self.send(pixels(archive.read(name)))
            if self.path == "/scan" and n == 0:
                listing = scan()
                choices = {}
                for kind, items in listing.items():
                    for item in items:
                        token = uuid4().hex
                        item["id"] = token
                        choices[token] = (
                            kind,
                            Path(item.pop("path")),
                            item.pop("identity"),
                        )
                self.server.found = choices
                return self.send(json.dumps(listing).encode(), "application/json")
            if self.path == "/cif" and 0 < n <= 64 * 2**20:
                data = read_cif(self.rfile.read(n).decode("utf-8", "replace"))
                return self.send(
                    json.dumps(data, allow_nan=False).encode(), "application/json"
                )
            if self.path == "/cif-local" and n == 32:
                path = self.selection("cifs", n)
                data = read_cif(path.read_text("utf-8", "replace"))
                return self.send(
                    json.dumps(dict(data, name=path.name), allow_nan=False).encode(),
                    "application/json",
                )
            if self.path == "/solver" and n == 0:
                return self.send(
                    json.dumps(solver.availability()).encode(), "application/json"
                )
            local = None
            hkl = None
            if self.path == "/solve" and n in (9, 32):
                hkl = self.server.solvable.get(self.rfile.read(n).decode("ascii"))
                if hkl is None:
                    raise ValueError("Unknown experimental run")
            elif self.path == "/index-local" and n == 32:
                local = self.selection("archives", n)
                n = 0
            elif self.path not in ("/demo", "/index") or (self.path == "/demo") != (
                n == 0
            ):
                return self.send_error(400)
            if not self.server.lock.acquire(False):
                return self.send(b"Another calculation is running.", status=409)
            try:
                if hkl is None:
                    payload = self.run_job(n, local)
                else:
                    folder = self.server.output / "shelxt" / uuid4().hex
                    payload = json.dumps(
                        solver.solve(folder, hkl), allow_nan=False
                    ).encode()
            finally:
                self.server.lock.release()
        except Exception as exc:
            return self.send(str(exc).encode(), status=400)
        self.send(payload, "application/json")

    def run_job(self, n, local=None):
        token = uuid4().hex
        path = local or self.server.folder / (token + ".zip")
        try:
            if local is not None:
                archive = Archive(local)
            elif n:
                with path.open("xb") as stream:
                    while n:
                        chunk = self.rfile.read(min(n, 1024 * 1024))
                        if not chunk:
                            raise ValueError("Incomplete ZIP")
                        stream.write(chunk)
                        n -= len(chunk)
                archive = Archive(path)
            else:
                archive = None
            out = execute(
                "cone" if archive else "demo",
                min(8, os.cpu_count() or 1),
                archive_path=path if archive else None,
                output_root=self.server.output,
            )
            if archive is None:
                archive = Archive(out / "simulation.zip", 24)
            result = Results(out, archive).describe()
            data = json.dumps(dict(run=token, **result), allow_nan=False).encode()
            if "planes" in result:
                self.server.solvable[token] = result["hkl"].encode("ascii")
            self.server.archives[token] = archive
            return data
        finally:
            if token not in self.server.archives and not local:
                path.unlink(
                    missing_ok=True
                )  # only the temporary upload copy, never a file of the user


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args(argv)
    with tempfile.TemporaryDirectory() as folder, Server(
        Path(folder), Path("results/runs")
    ) as server:
        url = server.origin + "/"
        print(url, flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
