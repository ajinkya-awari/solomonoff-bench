"""Tests for --device argument in run_format_c_benchmark.py."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))


def build_parser() -> argparse.ArgumentParser:
    """Mirror of the parser in run_format_c_benchmark.main()."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        'run_format_c_benchmark',
        Path(__file__).parent.parent / 'src' / 'run_format_c_benchmark.py',
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.build_parser()


def test_device_cpu_accepted():
    parser = build_parser()
    args = parser.parse_args(['--model', 'gpt2', '--device', 'cpu', '--sanity-only'])
    assert args.device == 'cpu'


def test_device_mps_accepted():
    parser = build_parser()
    args = parser.parse_args(['--model', 'gpt2', '--device', 'mps', '--sanity-only'])
    assert args.device == 'mps'


def test_device_defaults_to_cpu():
    parser = build_parser()
    args = parser.parse_args(['--model', 'gpt2', '--sanity-only'])
    assert args.device == 'cpu'
