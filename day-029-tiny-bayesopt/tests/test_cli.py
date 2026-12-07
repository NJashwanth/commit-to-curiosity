import os

import pytest

from tbo import cli


def run(capsys, *argv):
    code = cli.main(list(argv))
    return code, capsys.readouterr()


def test_functions(capsys):
    code, out = run(capsys, "functions")
    assert code == 0 and "hartmann6" in out.out and "-3.322368" in out.out


def test_fit_writes_figure(tmp_path, capsys):
    code, out = run(capsys, "--out", str(tmp_path), "fit", "--n", "12", "--restarts", "0")
    assert code == 0
    assert "Matern 1/2" in out.out and "RationalQuadratic" in out.out
    assert os.path.getsize(tmp_path / "fit.png") > 1000


def test_structure_learns_the_period(tmp_path, capsys):
    code, out = run(capsys, "--out", str(tmp_path), "structure", "--years", "6", "--train-years", "4", "--restarts", "0")
    assert code == 0
    line = next(l for l in out.out.splitlines() if l.startswith("learned period"))
    assert abs(float(line.split()[2]) - 1.0) < 0.05
    assert (tmp_path / "structure.png").exists()


@pytest.mark.parametrize("acq", ["ei", "random"])
def test_run_2d_with_plot(tmp_path, capsys, acq):
    code, out = run(capsys, "--out", str(tmp_path), "run", "camel", "--acq", acq, "--iters", "8", "--plot")
    assert code == 0 and "regret" in out.out
    assert (tmp_path / f"run-camel-{acq}.png").exists()


def test_run_3d_verbose_plot(tmp_path, capsys):
    code, out = run(capsys, "--out", str(tmp_path), "run", "hartmann3", "--iters", "7", "--plot")
    assert code == 0 and "   7  f =" in out.out and "final GP" in out.out
    assert (tmp_path / "run-hartmann3-ei.png").exists()


def test_bench(tmp_path, capsys):
    code, out = run(capsys, "--out", str(tmp_path), "bench", "--fns", "forrester,branin", "--acqs", "random,ei",
                    "--seeds", "2", "--iters", "8", "--plot")
    assert code == 0
    assert "median log10" in out.out and "random search needs" in out.out
    assert (tmp_path / "bench.png").exists()


def test_bench_many_panels_without_random(tmp_path, capsys):
    code, out = run(capsys, "--out", str(tmp_path), "bench", "--fns", "forrester,camel,branin,ackley2",
                    "--acqs", "lcb", "--seeds", "1", "--iters", "6", "--plot")
    assert code == 0 and "random search needs" not in out.out


def test_animate(tmp_path, capsys):
    code, out = run(capsys, "--out", str(tmp_path), "animate", "--iters", "5")
    assert code == 0 and "5 frames" in out.out
    assert os.path.getsize(tmp_path / "forrester.gif") > 1000


def test_bad_command():
    with pytest.raises(SystemExit):
        cli.main(["run", "nope"])
