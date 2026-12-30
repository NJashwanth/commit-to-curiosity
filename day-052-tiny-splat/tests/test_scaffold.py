import subprocess
import sys

import tiny_splat
from tiny_splat.cli import build_parser, main


def test_version():
    assert tiny_splat.__version__ == "0.1.0"


def test_no_command_prints_help(capsys):
    assert main([]) == 1
    assert "usage" in capsys.readouterr().out


def test_parser_has_version():
    assert build_parser().prog == "tiny_splat"


def test_module_entry_point():
    out = subprocess.run([sys.executable, "-m", "tiny_splat", "--version"],
                         capture_output=True, text=True)
    assert out.returncode == 0 and "0.1.0" in out.stdout
