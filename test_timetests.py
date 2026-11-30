"""Run with python3 -m unittest -v test_timetests (no OpenCL device required)."""

import csv
from contextlib import redirect_stderr
import io
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import timetests


class TimingInputTests(unittest.TestCase):
    def test_elapsed_time_comes_from_final_reported_value(self):
        output = "Newton 0: relative residual = 1\nElapsed time: 900 ms\nElapsed time: 1.25e2 ms\n"
        self.assertEqual(timetests.parse_elapsed_ms(output), 125)
        self.assertEqual(timetests.parse_elapsed_ms("Elapsed time: 0 ms\n"), 0)
        for output in ("Elapsed time: 1 seconds", "Newton failed", "Elapsed time: -1 ms",
                       "Elapsed time: nan ms", "Elapsed time: 1e999 ms"):
            with self.subTest(output=output), self.assertRaises(ValueError):
                timetests.parse_elapsed_ms(output)

    def test_inclusive_ranges_and_integer_deduplication(self):
        self.assertEqual(timetests._linear_values(8, 18, 3, integers=True), [8, 13, 18])
        self.assertEqual(timetests._linear_values(8, 10, 20, integers=True), [8, 9, 10])
        self.assertEqual(timetests._linear_values(8, 8, 1, integers=True), [8])
        self.assertEqual(timetests._linear_values(0.25, 1.25, 3), [0.25, 0.75, 1.25])
        self.assertEqual(timetests._power_of_two_values(32, 256), [32, 64, 128, 256])
        self.assertEqual(timetests._power_of_two_values(33, 200), [64, 128])
        for minimum, maximum, samples in ((18, 8, 3), (0, 8, 3), (8, 18, 1), (8, 18, 0),
                                          (8.5, 18, 3), (8, 2**40, 3)):
            with self.subTest(bounds=(minimum, maximum, samples)), self.assertRaises(ValueError):
                timetests._linear_values(minimum, maximum, samples, integers=True)
        for bounds in ((1, 128), (128, 32), (129, 255)):
            with self.subTest(bounds=bounds), self.assertRaises(ValueError):
                timetests._power_of_two_values(*bounds)

    def test_cli_dispatches_bounds_and_fixed_arguments(self):
        with patch.object(timetests, "sweep_work_group_size") as sweep:
            self.assertEqual(timetests.main([
                "work-group", "--min", "32", "--max", "128", "--nel", "8",
                "--TractioinOverYieldStress", "0.4", "--LoadIncrements", "2", "--no-show",
                "--svmType=COARSE_GRAIN_BUFFER",
            ]), 0)
        self.assertEqual(sweep.call_args.args, (32, 128))
        options = sweep.call_args.kwargs
        self.assertFalse(options["show"])
        self.assertEqual(options["fixed_arguments"]["nel"], 8)
        self.assertEqual(options["fixed_arguments"]["TractionOverYieldStress"], 0.4)
        self.assertEqual(options["fixed_arguments"]["LoadIncrements"], 2)
        self.assertEqual(options["fixed_arguments"]["svmType"], "COARSE_GRAIN_BUFFER")

    def test_invalid_svm_type_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "svmType"):
            timetests._arguments({"svmType": "invalid"})


class TimingSweepTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="test-fem-timing-")
        self.addCleanup(temporary.cleanup)
        self.addCleanup(plt.close, "all")
        self.root = Path(temporary.name)
        self.executable = self.root / "verification2Dquad"
        self.executable.touch()  # subprocess is mocked, but input paths are checked.
        self.config = self.root / "config.txt"
        self.config.write_text("platform = 2\ndevice = 0\n", encoding="utf-8")
        self.options = dict(executable=self.executable, config=self.config,
                            output_dir=self.root / "results", show=False)

    def test_sweeps_change_only_one_argument_and_save_plots(self):
        fixed = {"solver": "custom", "nel": 777, "TractionOverYieldStress": 0.3,
                 "LoadIncrements": 2, "maxNewtonIter": 9, "maxPCGIter": 333,
                 "checkEvery": 7, "min_work_group_size": 128, "svmType": "FINE_GRAIN_BUFFER"}
        original = fixed.copy()
        preserved_output = self.root / "Numerical.dat"
        preserved_output.write_text("existing solution", encoding="utf-8")
        cases = (
            (timetests.sweep_nel, (8, 18, 3), "nel", [8, 13, 18]),
            (timetests.sweep_traction, (0.25, 1.25, 3), "TractionOverYieldStress", [0.25, 0.75, 1.25]),
            (timetests.sweep_work_group_size, (33, 200), "min_work_group_size", [64, 128]),
            (timetests.sweep_check_every, (1, 9, 3), "checkEvery", [1, 5, 9]),
        )
        for function, bounds, parameter, values in cases:
            commands = []
            directories = []

            def run(command, **kwargs):
                commands.append(command)
                workdir = kwargs["cwd"]
                directories.append(workdir)
                self.assertEqual((workdir / "config.txt").read_text(), self.config.read_text())
                self.assertNotEqual(workdir, self.root)
                (workdir / "Numerical.dat").write_text("new solution", encoding="utf-8")
                return subprocess.CompletedProcess(command, 0, "Elapsed time: 25 ms\n")

            with self.subTest(parameter=parameter), patch.object(timetests.subprocess, "run", side_effect=run):
                result = function(*bounds, fixed_arguments=fixed, **self.options)
                self.assertEqual(result.values, values)
                self.assertEqual(result.elapsed_ms, [25] * len(values))
                for command, value in zip(commands, values):
                    arguments = dict(option[2:].split("=", 1) for option in command[1:])
                    self.assertEqual(arguments, {key: str(value if key == parameter else item)
                                                 for key, item in fixed.items()})
                self.assertEqual(len(commands), len(values))
                self.assertEqual(fixed, original)
                self.assertEqual(preserved_output.read_text(), "existing solution")
                self.assertTrue(all(not directory.exists() for directory in directories))
                self.assertTrue((result.output_dir / "timing.png").is_file())
                axes = result.figure.axes[0]
                self.assertEqual(axes.get_xlabel(), timetests.AXIS_LABELS[parameter])
                self.assertEqual(axes.get_ylabel(), "Elapsed time (ms)")
                self.assertEqual(axes.lines[0].get_linestyle(), "-")
                with (result.output_dir / "measurements.csv").open(newline="") as csv_file:
                    rows = list(csv.DictReader(csv_file))
                self.assertEqual([float(row[parameter]) for row in rows], values)
                self.assertEqual([float(row["elapsed_ms"]) for row in rows], [25] * len(values))

    def test_check_every_rejects_viennacl_before_running(self):
        with patch.object(timetests.subprocess, "run") as run:
            with self.assertRaisesRegex(ValueError, "requires --solver=custom"):
                timetests.sweep_check_every(1, 9, fixed_arguments={"solver": "viennacl"}, **self.options)
            errors = io.StringIO()
            with redirect_stderr(errors), self.assertRaises(SystemExit) as exit_status:
                timetests.main([
                    "check-every", "--min", "1", "--max", "9", "--solver", "viennacl",
                    "--executable", str(self.executable), "--config", str(self.config),
                    "--output-dir", str(self.options["output_dir"]), "--no-show",
                ])
            self.assertEqual(exit_status.exception.code, 1)
            self.assertIn("requires --solver=custom", errors.getvalue())
            run.assert_not_called()
        self.assertFalse(self.options["output_dir"].exists())

    def test_other_sweeps_still_allow_viennacl(self):
        with patch.object(timetests.subprocess, "run") as run:
            run.return_value = subprocess.CompletedProcess([], 0, "Elapsed time: 25 ms\n")
            result = timetests.sweep_nel(8, 8, fixed_arguments={"solver": "viennacl"}, **self.options)
        self.assertEqual(result.fixed_arguments["solver"], "viennacl")
        self.assertIn("--solver=viennacl", run.call_args.args[0])

    def test_repeats_use_median_and_exclude_warmup(self):
        responses = [subprocess.CompletedProcess([], 0, f"Elapsed time: {value} ms\n")
                     for value in (9000, 3, 1, 2)]
        with patch.object(timetests.subprocess, "run", side_effect=responses) as run:
            result = timetests.sweep_nel(8, 8, 1, repeats=3, warmups=1, **self.options)
        self.assertEqual(run.call_count, 4)
        self.assertEqual(result.samples_ms, [[3, 1, 2]])
        self.assertEqual(result.elapsed_ms, [2])
        with (result.output_dir / "measurements.csv").open(newline="") as csv_file:
            rows = list(csv.DictReader(csv_file))
        self.assertEqual([float(row["elapsed_ms"]) for row in rows], [3, 1, 2])
        self.assertEqual([int(row["repeat"]) for row in rows], [1, 2, 3])

    def test_failed_or_unreported_runs_are_not_measurements(self):
        for returncode, output in ((1, "Elapsed time: 1 ms\nFatal error\n"), (0, "No timing output\n")):
            with self.subTest(returncode=returncode), patch.object(timetests.subprocess, "run") as run:
                run.return_value = subprocess.CompletedProcess([], returncode, output)
                with self.assertRaisesRegex(RuntimeError, "[Ss]ee"):
                    timetests.sweep_nel(8, 8, **self.options)
        for csv_path in (self.root / "results").glob("*/measurements.csv"):
            with csv_path.open(newline="") as csv_file:
                self.assertEqual(list(csv.DictReader(csv_file)), [])
            self.assertFalse((csv_path.parent / "timing.png").exists())
            self.assertTrue((csv_path.parent / "point-001-run-001.log").is_file())

    def test_timeout_preserves_partial_log(self):
        error = subprocess.TimeoutExpired("verification2Dquad", 0.1, output=b"partial solver output\n")
        with patch.object(timetests.subprocess, "run", side_effect=error):
            with self.assertRaisesRegex(RuntimeError, "timed out"):
                timetests.sweep_nel(8, 8, timeout=0.1, **self.options)
        log = next((self.root / "results").glob("*/point-001-run-001.log"))
        self.assertIn("partial solver output", log.read_text())


if __name__ == "__main__":
    unittest.main()
