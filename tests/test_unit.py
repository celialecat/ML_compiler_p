"""Quick unit tests for core components (no LLVM tools needed for most)."""
from __future__ import annotations

import sys
import os
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.optimizer.passes import PassSequence, O1, O2, O3
from src.encoder.ir_features import extract_features
from src.verifier.translation_validation import validate_transformation, TVResult


class TestPassSequence(unittest.TestCase):
    def test_empty_sequence(self):
        seq = PassSequence([], name="empty")
        self.assertEqual(seq.to_opt_arg(), "")

    def test_function_only_passes(self):
        seq = PassSequence(["instcombine", "dce"])
        self.assertEqual(seq.to_opt_arg(), "instcombine,dce")

    def test_module_pass_wrapping(self):
        seq = PassSequence(["instcombine", "globalopt", "dce"])
        arg = seq.to_opt_arg()
        self.assertIn("module(", arg)
        self.assertIn("globalopt", arg)
        self.assertIn("function(instcombine)", arg)
        self.assertIn("function(dce)", arg)

    def test_cgscc_pass_wrapping(self):
        seq = PassSequence(["mem2reg", "inline", "dce"])
        arg = seq.to_opt_arg()
        self.assertIn("cgscc(inline)", arg)

    def test_standard_sequences_valid(self):
        for seq in [O1, O2, O3]:
            arg = seq.to_opt_arg()
            self.assertTrue(len(arg) > 0, f"{seq.name} produced empty arg")


class TestIRFeatures(unittest.TestCase):
    SAMPLE_IR = """\
define i32 @add(i32 %a, i32 %b) {
entry:
  %0 = add i32 %a, %b
  %1 = mul i32 %0, 2
  ret i32 %1
}
"""

    def test_basic_extraction(self):
        features = extract_features(self.SAMPLE_IR)
        self.assertEqual(features.n_functions, 1)
        self.assertGreater(features.n_instructions, 0)
        self.assertGreater(features.n_binary_ops, 0)
        self.assertEqual(features.n_ret, 1)

    def test_vector_length(self):
        features = extract_features(self.SAMPLE_IR)
        vec = features.to_vector()
        self.assertEqual(len(vec), 14)

    def test_empty_ir(self):
        features = extract_features("")
        self.assertEqual(features.n_instructions, 0)
        self.assertEqual(features.n_functions, 0)


class TestTranslationValidation(unittest.TestCase):
    def test_identical_ir_proves_equivalent(self):
        ir = """\
define i32 @f(i32 %a) {
  %1 = add i32 %a, 1
  ret i32 %1
}
"""
        result = validate_transformation(ir, ir)
        self.assertTrue(result.equivalent)

    def test_different_computation_disproves(self):
        src = """\
define i32 @f(i32 %a) {
  %1 = add i32 %a, 1
  ret i32 %1
}
"""
        tgt = """\
define i32 @f(i32 %a) {
  %1 = add i32 %a, 2
  ret i32 %1
}
"""
        result = validate_transformation(src, tgt)
        self.assertFalse(result.equivalent)
        self.assertIsNotNone(result.counterexample)

    def test_algebraic_equivalence(self):
        src = """\
define i32 @f(i32 %a) {
  %1 = mul i32 %a, 2
  ret i32 %1
}
"""
        tgt = """\
define i32 @f(i32 %a) {
  %1 = add i32 %a, %a
  ret i32 %1
}
"""
        result = validate_transformation(src, tgt)
        self.assertTrue(result.equivalent)

    def test_no_function_returns_unknown(self):
        result = validate_transformation("", "define i32 @f() { ret i32 0 }")
        self.assertIsNone(result.equivalent)


if __name__ == "__main__":
    unittest.main()
