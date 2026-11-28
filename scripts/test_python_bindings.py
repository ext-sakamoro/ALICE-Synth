#!/usr/bin/env python3
"""Python-side tests for the `python` feature (src/python.rs).

Builds the crate as a Python extension for the interpreter running this script
(`cargo rustc --lib --crate-type cdylib --features pyo3`, PYO3_PYTHON = this
interpreter), imports it as `alice_synth`, checks that every name the module registers is
exported, MIDI note frequencies against 440 * 2**((n - 69) / 12), the sine
approximation against math.sin, the ADSR segment lengths and levels, the
oscillator period, and the synthesizer's note on / off.

The extension is built in the debug profile on purpose: debug assertions make
pyo3 abort on a misaligned pyclass (contents aligned above CPython's 16 bytes),
which a release build would run as silent undefined behaviour (src/python.rs
also asserts the alignment of every pyclass at compile time).

Usage: python3 scripts/test_python_bindings.py
Exit 1 when the build fails, when a test fails or when no test ran.
"""

from __future__ import annotations

import importlib.util
import math
import os
import pathlib
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
MODULE = None  # set by load_module()


def build_extension() -> pathlib.Path:
    env = dict(os.environ)
    env["PYO3_PYTHON"] = sys.executable
    target_dir = pathlib.Path(env.get("CARGO_TARGET_DIR", ROOT / "target"))
    cmd = ["cargo", "rustc", "--lib", "--crate-type", "cdylib", "--features", "python"]
    profile = "debug"
    if sys.platform == "darwin":
        # the interpreter provides the Python symbols at import time; maturin passes the same
        # two arguments (a dependency's build script cannot add link arguments to this cdylib)
        cmd += ["--", "-C", "link-arg=-undefined", "-C", "link-arg=dynamic_lookup"]
    print("+", " ".join(cmd), f"(PYO3_PYTHON={sys.executable})", flush=True)
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)
    out = target_dir / profile
    for name in ("libalice_synth.so", "libalice_synth.dylib", "alice_synth.dll"):
        if (out / name).is_file():
            return out / name
    raise SystemExit(f"no extension library found in {out}")


def load_module(lib: pathlib.Path, workdir: pathlib.Path):
    suffix = ".pyd" if sys.platform == "win32" else ".so"
    dest = workdir / f"alice_synth{suffix}"
    shutil.copyfile(lib, dest)
    spec = importlib.util.spec_from_file_location("alice_synth", dest)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot load {dest}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


import math

EXPORTED = ["Adsr", "AdsrState", "Oscillator", "Synthesizer", "midi_to_freq", "sin_approx"]


class ExportTests(unittest.TestCase):
    def test_every_registered_name_is_exported(self):
        self.assertEqual([n for n in EXPORTED if not hasattr(MODULE, n)], [])


class PitchTests(unittest.TestCase):
    def test_midi_to_freq_is_equal_temperament(self):
        for n in (21, 57, 60, 69, 81, 108, 127):
            want = 440.0 * 2.0 ** ((n - 69) / 12)
            self.assertAlmostEqual(MODULE.midi_to_freq(n), want, delta=want * 1e-4, msg=n)

    def test_sin_approx_against_math_sin(self):
        worst = max(abs(MODULE.sin_approx(x) - math.sin(x)) for x in [i * math.pi / 64 for i in range(-64, 65)])
        self.assertLess(worst, 2e-3)


class EnvelopeTests(unittest.TestCase):
    def test_segment_lengths_in_samples(self):
        a = MODULE.Adsr(10.0, 20.0, 0.5, 30.0, sample_rate=1000.0)
        self.assertEqual((a.attack, a.decay, a.release), (10, 20, 30))
        self.assertAlmostEqual(a.sustain, 0.5, places=6)

    def test_levels_through_attack_decay_sustain_release(self):
        a = MODULE.Adsr(10.0, 20.0, 0.5, 30.0, sample_rate=1000.0)
        s = MODULE.AdsrState()
        self.assertFalse(s.is_active)
        s.note_on()
        levels = [s.next(a) for _ in range(10 + 20 + 50)]
        self.assertAlmostEqual(max(levels), 1.0, delta=0.11)
        self.assertAlmostEqual(levels[-1], 0.5, delta=1e-3)
        s.note_off()
        tail = [s.next(a) for _ in range(30 + 5)]
        self.assertAlmostEqual(tail[-1], 0.0, delta=1e-3)
        self.assertFalse(s.is_active)


class OscillatorTests(unittest.TestCase):
    def test_unknown_waveform_raises(self):
        with self.assertRaises(ValueError):
            MODULE.Oscillator("pulse")

    def test_period_and_amplitude(self):
        sr = 1000.0
        for wf in ("sine", "saw", "square", "triangle"):
            with self.subTest(wf=wf):
                osc = MODULE.Oscillator(wf)
                block = osc.render_block(10.0, 1.0 / sr, 300)  # 10 Hz at 1 kHz: a period of 100 samples
                self.assertTrue(all(abs(v) <= 1.0 + 1e-6 for v in block))
                # saw and square jump between -1 and +1; the f32 phase can put the jump one sample early or late
                # across periods, so at most the samples next to a jump may differ
                differ = [i for i in range(100) if abs(block[i] - block[i + 100]) > 2e-3]
                self.assertLessEqual(len(differ), 2, (wf, differ))
                for i in differ:
                    self.assertTrue(abs(block[i]) > 0.95 or abs(block[i + 100]) > 0.95, (wf, i, block[i], block[i + 100]))
                self.assertGreater(max(block), 0.9)


class WaveformShapeTests(unittest.TestCase):
    """Each waveform's shape over a 100-sample period (10 Hz at 1 kHz), independent of its starting phase."""

    def block(self, wf):
        return MODULE.Oscillator(wf).render_block(10.0, 1.0 / 1000.0, 200)

    def test_sine_quadrature(self):
        b = self.block("sine")
        for n in range(100):
            self.assertAlmostEqual(b[n] ** 2 + b[n + 25] ** 2, 1.0, delta=5e-3, msg=n)

    def test_saw_rises_linearly(self):
        b = self.block("saw")
        steps = [b[n + 1] - b[n] for n in range(150)]
        rising = [d for d in steps if d > 0]
        self.assertGreaterEqual(len(rising), 147)
        for d in rising:
            self.assertAlmostEqual(d, 2.0 / 100, delta=1e-3)

    def test_square_is_plus_or_minus_one_half_the_time(self):
        b = self.block("square")
        self.assertTrue(all(abs(abs(v) - 1.0) < 1e-6 for v in b))
        self.assertAlmostEqual(sum(1 for v in b[:100] if v > 0), 50, delta=1)

    def test_triangle_changes_by_four_per_period(self):
        b = self.block("triangle")
        steps = [abs(b[n + 1] - b[n]) for n in range(100)]
        for d in steps:
            self.assertAlmostEqual(d, 4.0 / 100, delta=2e-3)


class SynthTests(unittest.TestCase):
    def test_note_on_sounds_and_note_off_releases(self):
        syn = MODULE.Synthesizer(44100)
        self.assertEqual(syn.active_voices, 0)
        self.assertTrue(all(v == 0.0 for v in syn.render(256)))
        syn.note_on(0, 69, 100)
        self.assertGreater(syn.active_voices, 0)
        self.assertGreater(max(abs(v) for v in syn.render(2048)), 0.0)
        syn.note_off(0, 69)
        for _ in range(200):
            syn.render(1024)
        self.assertEqual(syn.active_voices, 0)

    def test_garbage_score_raises(self):
        with self.assertRaises(Exception):
            MODULE.Synthesizer().load_score(b"\x00\x01garbage")


def main() -> int:
    global MODULE
    print(f"python {sys.version.split()[0]} ({sys.executable})", flush=True)
    lib = build_extension()
    with tempfile.TemporaryDirectory() as tmp:
        MODULE = load_module(lib, pathlib.Path(tmp))
        suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
        result = unittest.TextTestRunner(verbosity=2).run(suite)
    if result.testsRun == 0:
        print("no test ran", file=sys.stderr)
        return 1
    print(f"python bindings: {result.testsRun} tests, {len(result.failures)} failures, {len(result.errors)} errors")
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
