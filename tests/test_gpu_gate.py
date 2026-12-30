"""Exercise the GPU gate's verdict and evidence handling with CPU fixtures."""

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class GpuGateTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.bin = self.root / "bin"
        self.bin.mkdir()
        build = self.root / "build"
        build.mkdir()
        self.tests = build / "CTestTestfile.cmake"
        scripts = self.root / "scripts"
        scripts.mkdir()
        shutil.copy(Path(__file__).resolve().parents[1] / "scripts/run-gpu-gate.sh", scripts)
        self.env = {
            "HOME": str(self.root / "home"),
            "PATH": f"{self.bin}:{os.environ['PATH']}",
            "BUILD_DIR": str(build),
        }
        subprocess.run(["git", "init", "-q", str(self.root)], check=True, env=self.env)
        for name in ("nvcc", "nvidia-smi", "cmake"):
            self.stub(name, "echo 'CPU test fixture'")
        for var in ("TLLM_GGUF_TEST_MODEL", "TLLM_GGUF_TEST_MODEL_2"):
            model = self.root / var
            model.write_text(var)
            self.env[var] = str(model)

    def stub(self, name, command):
        script = self.bin / name
        script.write_text(f"#!/bin/sh\n{command}\n")
        script.chmod(0o755)

    def gate(self, cases):
        self.tests.write_text(cases)
        return subprocess.run(
            ["bash", "scripts/run-gpu-gate.sh"], cwd=self.root, env=self.env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=15,
        )

    def test_rejects_missing_or_incomplete_execution(self):
        for cases in (
            "",
            'add_test(failure "/bin/false")',
            'add_test(valid "/bin/true")\nadd_test(off "/bin/true")\n'
            'set_tests_properties(off PROPERTIES DISABLED TRUE)',
            'add_test(skip "/bin/false")\nset_tests_properties(skip PROPERTIES SKIP_RETURN_CODE 1)',
        ):
            with self.subTest(cases=cases):
                run = self.gate(cases)
                self.assertNotEqual(run.returncode, 0, run.stdout)
                self.assertNotIn("gate OK", run.stdout)

    def test_rejects_success_exit_without_summary(self):
        self.stub("ctest", "echo 'truncated output'")
        run = self.gate('add_test(valid "/bin/true")')
        self.assertNotEqual(run.returncode, 0, run.stdout)

    def test_device_inventory_is_not_truncated_to_the_first_gpu(self):
        self.stub("nvidia-smi", "echo '0, GPU-a'\necho '1, GPU-b'")
        self.env.update(CUDA_VISIBLE_DEVICES="1", CUDA_DEVICE_ORDER="PCI_BUS_ID")
        run = self.gate('add_test(valid "/bin/true")')
        self.assertEqual(run.returncode, 0, run.stdout)
        data = self.root / "docs/performance/results/data"
        log = next(data.glob("*.log")).read_text()
        self.assertIn("0, GPU-a\n1, GPU-b", log)
        self.assertIn("CUDA_VISIBLE_DEVICES: 1", log)
        self.assertIn("CUDA_DEVICE_ORDER: PCI_BUS_ID", log)

    def test_rerun_keeps_failed_log_and_writes_separate_success(self):
        logs = self.root / "logs"
        self.env["GPU_GATE_LOG_DIR"] = str(logs)
        failed = self.gate('add_test(first "/bin/false")')
        self.assertNotEqual(failed.returncode, 0, failed.stdout)
        self.assertEqual(len(list(logs.glob("*.log"))), 1)
        first = next(logs.glob("*.log"))
        original = first.read_text()
        self.assertIn("first", original)
        run = self.gate('add_test(second "/bin/true")')
        self.assertEqual(run.returncode, 0, run.stdout)
        self.assertIn("gate OK: 1 tests executed", run.stdout)
        self.assertEqual(first.read_text(), original)
        self.assertEqual(len(list(logs.glob("*.log"))), 2)
        for log in logs.glob("*.log"):
            self.assertNotIn(str(self.root), log.read_text())
