"""Integration checks for selection of local inputs."""
import http.client
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
import zipfile

if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.web.server import Server, Handler, search_roots


class SetupTests(unittest.TestCase):
    def setUp(self):
        temp = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(temp)
        self.server = self.enterContext(Server(self.root, self.root))
        thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": .01})
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(self.server.shutdown)

    def post(self, path, body=b""):
        conn = http.client.HTTPConnection(*self.server.server_address, timeout=5)
        try:
            conn.request("POST", path, body, {"Origin": self.server.origin, "X-Local-App": "1"})
            response = conn.getresponse()
            return response.status, response.read()
        finally:
            conn.close()

    def test_solve_run_binding(self):
        with patch("src.web.solver.solve", return_value={}) as solve:
            self.assertEqual(self.post("/solve", b"x" * 32)[0], 400)
            with self.server.lock:
                self.assertEqual(self.post("/solve", b"reference")[0], 409)
            solve.assert_not_called()
            for token, payload in [("reference", self.server.solvable["reference"]), ("a"*32, b"local")]:
                self.server.solvable[token] = payload
                self.assertEqual(self.post("/solve", token.encode())[0], 200)
                self.assertEqual(solve.call_args.args[1], payload)

    def test_missing_solver(self):
        with patch("src.web.solver.shutil.which", return_value=None):
            status, body = self.post("/solver")
            self.assertEqual(status, 200)
            config = json.loads(body)
            self.assertFalse(config["available"])
            self.assertIn("LATT -1", config["instructions"])

    def test_solver_failures(self):
        for log, expected in [("SHELXT finished", "no_solution"), ("partial", "failed")]:
            def run(*args, **kwargs):
                kwargs["stdout"].write(log)
            with patch("src.benchmark.hkl_check.subprocess.run", side_effect=run):
                status, body = self.post("/solve", b"reference")
                self.assertEqual(status, 200)
                data = json.loads(body)
                self.assertIsNone(data["model"])
                self.assertEqual(data["status"], expected)
                self.assertEqual(data["files"]["input.log"], log)
                self.assertNotIn("candidate.cif", data["files"])

    def test_scope(self):
        with patch.object(Path, "home", return_value=self.root):
            self.assertNotIn(Path.cwd(), search_roots(), "Unexpected file selection")

    def selection(self, kind):
        status, body = self.post("/scan")
        self.assertEqual(status, 200)
        return str(json.loads(body)[kind][0]["id"]).encode()

    def test_stale_cif(self):
        self.enterContext(patch("src.web.server.search_roots", return_value=[self.root]))
        (self.root / "b.cif").write_text("data_b")
        old = self.selection("cifs")
        (self.root / "a.cif").write_text("data_a")
        current = self.selection("cifs")
        with patch("src.web.server.read_cif", return_value={}) as read:
            self.assertEqual(self.post("/cif-local", old)[0], 400, "Unexpected file selection")
            read.assert_not_called()
            self.assertEqual(self.post("/cif-local", current)[0], 200)
            read.assert_called_once_with("data_a")

    def test_stale_zip(self):
        self.enterContext(patch("src.web.server.search_roots", return_value=[self.root]))
        with zipfile.ZipFile(self.root / "data.zip", "w") as archive:
            for i in range(664):
                archive.writestr(f"{i}.tif", b"")
        old = self.selection("archives")
        self.selection("archives")
        with patch.object(Handler, "run_job", return_value=b"{}") as run:
            with patch("src.web.server.Archive") as archive:
                self.post("/index-local", old)
                self.assertFalse(archive.called or run.called, "Unexpected file selection")


if __name__ == "__main__":
    unittest.main()
