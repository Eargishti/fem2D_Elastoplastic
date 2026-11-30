"""One-variable timing sweeps of verification2Dquad's reported elapsed time.

Examples:
    python3 timetests.py nel --min 1000 --max 5000 --samples 20
    python3 timetests.py traction --min 0.2 --max 1.5 --samples 20 --nel 2000
    python3 timetests.py work-group --min 16 --max 4096 --repeats 2 --nel 8040
    python3 timetests.py check-every --min 128 --max 1024 --samples 8 --solver custom --repeats 2 --nel 1960

Only Matplotlib is required beyond the Python standard library. Importing this
module does not run a sweep; the sweep_* functions can also be used from
notebooks or other scripts.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime
import math
import os
from pathlib import Path
import re
import shlex
import shutil
from statistics import median
import subprocess
import tempfile
import textwrap
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from matplotlib.figure import Figure


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_ARGUMENTS = {
    "solver": "custom",
    "nel": 20000,
    "TractionOverYieldStress": 1.2,
    "LoadIncrements": 50,
    "maxNewtonIter": 55,
    "maxPCGIter": 15000,
    "checkEvery": 64,
    "min_work_group_size": 256,
    "svmType": "none",
}
SVM_TYPES = (
    "none", "COARSE_GRAIN_BUFFER", "FINE_GRAIN_BUFFER", "FINE_GRAIN_BUFFER_ATOMICS",
    "FINE_GRAIN_SYSTEM", "FINE_GRAIN_SYSTEM_ATOMICS",
)
AXIS_LABELS = {
    "nel": "Target element count (nel)",
    "TractionOverYieldStress": "Traction / yield stress",
    "min_work_group_size": "Requested work-group size cap",
    "checkEvery": "PCG convergence-check interval (checkEvery)",
}
ELAPSED_TIME = re.compile(
    r"^\s*Elapsed time:\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*ms\s*$",
    re.MULTILINE,
)


@dataclass
class SweepResult:
    parameter: str
    values: list[int | float]
    elapsed_ms: list[float]
    samples_ms: list[list[float]]
    fixed_arguments: dict
    output_dir: Path
    figure: Figure


def parse_elapsed_ms(output: str) -> float:
    """Read the final 'Elapsed time: ... ms' line, rather than process wall time."""
    matches = ELAPSED_TIME.findall(output)
    if not matches:
        raise ValueError("The program did not print an 'Elapsed time: ... ms' line.")
    elapsed = float(matches[-1])
    if not math.isfinite(elapsed) or elapsed < 0:
        raise ValueError("The reported elapsed time must be finite and nonnegative.")
    return elapsed


def _integer(value, name, minimum=1):
    if not isinstance(value, int) or isinstance(value, bool) or not minimum <= value <= 2**31 - 1:
        raise ValueError(f"{name} must be an integer between {minimum} and {2**31 - 1}.")
    return value


def _arguments(fixed_arguments):
    arguments = DEFAULT_ARGUMENTS.copy()
    supplied = dict(fixed_arguments or {})
    if "TractioinOverYieldStress" in supplied:
        if "TractionOverYieldStress" in supplied:
            raise ValueError("Specify only one spelling of TractionOverYieldStress.")
        supplied["TractionOverYieldStress"] = supplied.pop("TractioinOverYieldStress")
    unknown = supplied.keys() - arguments.keys()
    if unknown:
        raise ValueError(f"Unknown main arguments: {', '.join(sorted(unknown))}")
    arguments.update(supplied)
    if arguments["solver"] not in ("custom", "viennacl"):
        raise ValueError("solver must be 'custom' or 'viennacl'.")
    if arguments["svmType"] not in SVM_TYPES:
        raise ValueError(f"svmType must be one of: {', '.join(SVM_TYPES)}.")
    if not math.isfinite(arguments["TractionOverYieldStress"]):
        raise ValueError("TractionOverYieldStress must be finite.")
    for name in ("nel", "LoadIncrements", "maxNewtonIter", "maxPCGIter", "checkEvery", "min_work_group_size"):
        minimum = 0 if name == "maxPCGIter" else 2 if name == "min_work_group_size" else 1
        _integer(arguments[name], name, minimum)
    return arguments


def _linear_values(minimum, maximum, samples, *, integers=False):
    if integers:
        _integer(minimum, "minimum sweep value")
        _integer(maximum, "maximum sweep value")
    if not math.isfinite(minimum) or not math.isfinite(maximum) or minimum > maximum:
        raise ValueError("Sweep bounds must be finite and minimum must not exceed maximum.")
    _integer(samples, "samples")
    if minimum == maximum:
        return [minimum]
    if samples < 2:
        raise ValueError("At least two samples are needed to include both sweep endpoints.")
    values = [minimum]
    for i in range(1, samples - 1):
        fraction = i / (samples - 1)
        value = (1 - fraction) * minimum + fraction * maximum
        values.append(round(value) if integers else value)
    values.append(maximum)
    # Rounding integer samples can otherwise run exactly the same input twice.
    return list(dict.fromkeys(values))


def _power_of_two_values(minimum, maximum):
    _integer(minimum, "minimum work-group size", 2)
    _integer(maximum, "maximum work-group size", 2)
    if minimum > maximum:
        raise ValueError("Minimum work-group size must not exceed maximum.")
    value = 1 << (minimum - 1).bit_length()
    values = []
    while value <= maximum:
        values.append(value)
        value *= 2
    if not values:
        raise ValueError("The specified interval contains no power-of-two work-group sizes.")
    return values


def _run_verification(arguments, executable, workdir, environment, timeout, log_path):
    command = [str(executable), *(f"--{name}={value}" for name, value in arguments.items())]
    with log_path.open("w", encoding="utf-8") as log:
        log.write(f"$ {shlex.join(command)}\n\n")
        log.flush()
        try:
            completed = subprocess.run(
                command, cwd=workdir, env=environment, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True, timeout=timeout, check=False,
            )
        except subprocess.TimeoutExpired as error:
            output = error.stdout or ""
            log.write(output.decode(errors="replace") if isinstance(output, bytes) else output)
            raise RuntimeError(f"Verification timed out after {timeout}s; see {log_path}") from error
        log.write(completed.stdout)
    if completed.returncode != 0:
        raise RuntimeError(f"Verification exited with status {completed.returncode}; see {log_path}")
    try:
        return parse_elapsed_ms(completed.stdout)
    except ValueError as error:
        raise RuntimeError(f"{error} See {log_path}") from error


def _sweep(
    parameter, values, *, fixed_arguments=None, repeats=1, warmups=0,
    executable=PROJECT_DIR / "verification2Dquad", config=PROJECT_DIR / "config.txt",
    output_dir="timing_results", timeout=None, show=True,
):
    arguments = _arguments(fixed_arguments)
    if parameter == "checkEvery" and arguments["solver"] != "custom":
        raise ValueError("The checkEvery sweep requires --solver=custom.")
    _integer(repeats, "repeats")
    _integer(warmups, "warmups", 0)
    if timeout is not None and (not math.isfinite(timeout) or timeout <= 0):
        raise ValueError("timeout must be a positive number of seconds.")
    executable = Path(executable).expanduser().resolve()
    config = Path(config).expanduser().resolve()
    if not executable.is_file():
        raise FileNotFoundError(f"Executable not found: {executable}. Build it with make verification2Dquad.")
    if not config.is_file():
        raise FileNotFoundError(f"OpenCL configuration not found: {config}")
    try:
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise RuntimeError("Install Matplotlib with: python3 -m pip install matplotlib") from error

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    result_dir = Path(output_dir).expanduser().resolve() / f"{parameter}_{stamp}"
    result_dir.mkdir(parents=True)
    shutil.copy2(config, result_dir / "config.txt")
    environment = os.environ.copy()
    environment.setdefault("RUSTICL_ENABLE", "radeonsi")
    print(f"Sweep results: {result_dir}", flush=True)
    samples_ms = []
    elapsed_ms = []
    with tempfile.TemporaryDirectory(prefix="fem-timing-") as directory:
        workdir = Path(directory)
        shutil.copy2(config, workdir / "config.txt")
        with (result_dir / "measurements.csv").open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=[*DEFAULT_ARGUMENTS, "repeat", "elapsed_ms"])
            writer.writeheader()
            csv_file.flush()
            for point, value in enumerate(values, start=1):
                current = arguments.copy()
                current[parameter] = value
                for warmup in range(1, warmups + 1):
                    print(f"{parameter}={value}: warm-up {warmup}/{warmups}", flush=True)
                    _run_verification(
                        current, executable, workdir, environment, timeout,
                        result_dir / f"point-{point:03d}-warmup-{warmup:03d}.log",
                    )
                measurements = []
                for repeat in range(1, repeats + 1):
                    print(f"{parameter}={value}: measurement {repeat}/{repeats}", flush=True)
                    elapsed = _run_verification(
                        current, executable, workdir, environment, timeout,
                        result_dir / f"point-{point:03d}-run-{repeat:03d}.log",
                    )
                    measurements.append(elapsed)
                    writer.writerow({**current, "repeat": repeat, "elapsed_ms": elapsed})
                    csv_file.flush()
                samples_ms.append(measurements)
                elapsed_ms.append(median(measurements))
                print(f"  median elapsed time: {elapsed_ms[-1]:g} ms", flush=True)

    fixed = {name: value for name, value in arguments.items() if name != parameter}
    figure, axes = plt.subplots(figsize=(11, 6))
    figure.suptitle(f"Verification elapsed time vs {parameter}", fontsize=16)
    axes.set_title(textwrap.fill("Fixed: " + ", ".join(f"{k}={v}" for k, v in fixed.items()), 105), fontsize=9)
    # Straight segments provide piecewise-linear interpolation of measured points.
    axes.plot(values, elapsed_ms, marker="o", linestyle="-", label=f"Median of {repeats} run(s)")
    axes.set_xlabel(AXIS_LABELS[parameter])
    axes.set_ylabel("Elapsed time (ms)")
    axes.grid(True, alpha=0.35)
    axes.legend()
    figure.tight_layout()
    figure.savefig(result_dir / "timing.png", dpi=160)
    result = SweepResult(parameter, list(values), elapsed_ms, samples_ms, fixed, result_dir, figure)
    print(f"Saved {result_dir / 'timing.png'} and measurements.csv", flush=True)
    if show:
        plt.show()
    return result


def sweep_nel(minimum, maximum, samples=10, *, fixed_arguments=None, **run_options):
    """Sweep inclusive, linearly spaced integer nel values, removing duplicates.

    Other main arguments come from fixed_arguments over DEFAULT_ARGUMENTS.
    run_options accepts repeats, warmups, executable, config, output_dir,
    timeout (seconds per invocation), and show. Returns a SweepResult.
    """
    return _sweep("nel", _linear_values(minimum, maximum, samples, integers=True),
                  fixed_arguments=fixed_arguments, **run_options)


def sweep_traction(minimum, maximum, samples=10, *, fixed_arguments=None, **run_options):
    """Sweep inclusive, linearly spaced traction/yield ratios; see sweep_nel options."""
    return _sweep("TractionOverYieldStress", _linear_values(minimum, maximum, samples),
                  fixed_arguments=fixed_arguments, **run_options)


def sweep_work_group_size(minimum, maximum, *, fixed_arguments=None, **run_options):
    """Sweep every power of two within the inclusive size bounds (minimum >= 2).

    The x-axis is the requested cap; the OpenCL device may clamp the actual size.
    See sweep_nel for the shared run_options.
    """
    return _sweep("min_work_group_size", _power_of_two_values(minimum, maximum),
                  fixed_arguments=fixed_arguments, **run_options)


def sweep_check_every(minimum, maximum, samples=10, *, fixed_arguments=None, **run_options):
    """Sweep positive integer checkEvery intervals with the custom PCG solver.

    Values are linearly spaced, rounded, and deduplicated as in sweep_nel.
    Selecting any other solver raises ValueError before running verification.
    See sweep_nel for the shared run_options.
    """
    return _sweep("checkEvery", _linear_values(minimum, maximum, samples, integers=True),
                  fixed_arguments=fixed_arguments, **run_options)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sweep", choices=("nel", "traction", "work-group", "check-every"))
    parser.add_argument("--min", dest="minimum", required=True, help="Inclusive minimum of the varied parameter")
    parser.add_argument("--max", dest="maximum", required=True, help="Inclusive maximum of the varied parameter")
    parser.add_argument("--samples", type=int, default=10,
                        help="Number of nel/traction/check-every samples (default: 10)")
    parser.add_argument("--repeats", type=int, default=1, help="Measured runs per point; plot their median")
    parser.add_argument("--warmups", type=int, default=0, help="Unmeasured runs before each point (default: 0)")
    parser.add_argument("--timeout", type=float, help="Maximum seconds per verification invocation")
    parser.add_argument("--executable", type=Path, default=PROJECT_DIR / "verification2Dquad")
    parser.add_argument("--config", type=Path, default=PROJECT_DIR / "config.txt")
    parser.add_argument("--output-dir", type=Path, default=Path("timing_results"))
    parser.add_argument("--no-show", action="store_true", help="Save plots using a noninteractive backend")
    for name, default in DEFAULT_ARGUMENTS.items():
        flags = [f"--{name}"]
        if name == "TractionOverYieldStress":
            flags.append("--TractioinOverYieldStress")
        options = {"choices": ("custom", "viennacl")} if name == "solver" else {"type": type(default)}
        if name == "svmType":
            options = {"choices": SVM_TYPES}
        parser.add_argument(*flags, default=default, help=f"Fixed main argument (default: {default})", **options)
    args = parser.parse_args(argv)
    try:
        if args.no_show:
            import matplotlib
            matplotlib.use("Agg")
        fixed = {name: getattr(args, name) for name in DEFAULT_ARGUMENTS}
        options = dict(fixed_arguments=fixed, repeats=args.repeats, warmups=args.warmups,
                       timeout=args.timeout, executable=args.executable, config=args.config,
                       output_dir=args.output_dir, show=not args.no_show)
        if args.sweep == "nel":
            sweep_nel(int(args.minimum), int(args.maximum), args.samples, **options)
        elif args.sweep == "traction":
            sweep_traction(float(args.minimum), float(args.maximum), args.samples, **options)
        elif args.sweep == "check-every":
            sweep_check_every(int(args.minimum), int(args.maximum), args.samples, **options)
        else:
            sweep_work_group_size(int(args.minimum), int(args.maximum), **options)
    except ImportError:
        parser.exit(1, "Install Matplotlib with: python3 -m pip install matplotlib\n")
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Timing sweep failed: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
