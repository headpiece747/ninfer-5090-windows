"""Formal Z3 bitvector proofs for src/core/uint128.h (MSVC fallback Uint128)."""
from __future__ import annotations

import z3  # type: ignore[import-untyped]


def _bv128(hi: z3.BitVecRef, lo: z3.BitVecRef) -> z3.BitVecRef:
    return z3.Concat(hi, lo)


def _assert_unsat(solver: z3.Solver, prop: z3.BoolRef, name: str) -> None:
    solver.push()
    solver.add(z3.Not(prop))
    res = solver.check()
    if res != z3.unsat:
        model = solver.model() if res == z3.sat else None
        solver.pop()
        raise AssertionError(f"Z3 proof failed for {name}: {res}, counterexample={model}")
    solver.pop()


def test_uint128_add_sub_not_cmp_z3() -> None:
    s = z3.Solver()
    a_hi, a_lo = z3.BitVecs("a_hi a_lo", 64)
    b_hi, b_lo = z3.BitVecs("b_hi b_lo", 64)
    a128 = _bv128(a_hi, a_lo)
    b128 = _bv128(b_hi, b_lo)

    add_lo = a_lo + b_lo
    carry = z3.If(z3.ULT(add_lo, a_lo), z3.BitVecVal(1, 64), z3.BitVecVal(0, 64))
    add_hi = a_hi + b_hi + carry
    _assert_unsat(s, _bv128(add_hi, add_lo) == (a128 + b128), "operator+")

    sub_lo = a_lo - b_lo
    borrow = z3.If(z3.ULT(a_lo, b_lo), z3.BitVecVal(1, 64), z3.BitVecVal(0, 64))
    sub_hi = a_hi - b_hi - borrow
    _assert_unsat(s, _bv128(sub_hi, sub_lo) == (a128 - b128), "operator-")

    _assert_unsat(s, _bv128(~a_hi, ~a_lo) == (~a128), "operator~")
    _assert_unsat(s, z3.And(a_hi == b_hi, a_lo == b_lo) == (a128 == b128), "operator==")
    lt_impl = z3.Or(z3.ULT(a_hi, b_hi), z3.And(a_hi == b_hi, z3.ULT(a_lo, b_lo)))
    _assert_unsat(s, lt_impl == z3.ULT(a128, b128), "operator<")


def test_uint128_multiply_z3() -> None:
    """Prove widening_multiply_high middle-limb bound + integer-ring equivalence for operator*."""
    # Integer arithmetic in Z3 proves 32-bit limb decomposition & 128-bit mod 2^128 without bit-blasting.
    s = z3.Solver()
    a_low, a_high, b_low, b_high, a_hi, b_hi = z3.Ints("a_low a_high b_low b_high a_hi b_hi")
    B32 = 2**32
    B64 = 2**64
    B128 = 2**128
    for v in (a_low, a_high, b_low, b_high):
        s.add(v >= 0, v < B32)
    for v in (a_hi, b_hi):
        s.add(v >= 0, v < B64)

    a_lo = a_low + B32 * a_high
    b_lo = b_low + B32 * b_high
    low = a_low * b_low
    mid_a = a_high * b_low
    mid_b = a_low * b_high
    high = a_high * b_high
    middle = (low / B32) + (mid_a % B32) + (mid_b % B32)

    _assert_unsat(s, middle <= 3 * (B32 - 1), "widening_multiply_high middle bound")

    wmul_hi = high + (mid_a / B32) + (mid_b / B32) + (middle / B32)
    _assert_unsat(s, wmul_hi == (a_lo * b_lo) / B64, "widening_multiply_high exact")

    mul_lo = (a_lo * b_lo) % B64
    mul_hi = (wmul_hi + a_hi * b_lo + a_lo * b_hi) % B64
    a128 = a_lo + B64 * a_hi
    b128 = b_lo + B64 * b_hi
    _assert_unsat(s, (mul_lo + B64 * mul_hi) == ((a128 * b128) % B128), "operator*")


def test_uint128_shifts_and_ub_z3() -> None:
    s = z3.Solver()
    a_hi, a_lo = z3.BitVecs("a_hi a_lo", 64)
    shift = z3.BitVec("shift", 32)
    a128 = _bv128(a_hi, a_lo)
    sh128 = z3.ZeroExt(96, shift)
    sh64 = z3.ZeroExt(32, shift)

    shl_impl = z3.If(
        z3.UGE(shift, 128),
        z3.BitVecVal(0, 128),
        z3.If(
            shift == 0,
            a128,
            z3.If(
                z3.UGE(shift, 64),
                _bv128(a_lo << (sh64 - 64), z3.BitVecVal(0, 64)),
                _bv128((a_hi << sh64) | z3.LShR(a_lo, 64 - sh64), a_lo << sh64),
            ),
        ),
    )
    shl_spec = z3.If(z3.UGE(shift, 128), z3.BitVecVal(0, 128), a128 << sh128)
    _assert_unsat(s, shl_impl == shl_spec, "operator<<")

    shr_impl = z3.If(
        z3.UGE(shift, 128),
        z3.BitVecVal(0, 128),
        z3.If(
            shift == 0,
            a128,
            z3.If(
                z3.UGE(shift, 64),
                _bv128(z3.BitVecVal(0, 64), z3.LShR(a_hi, sh64 - 64)),
                _bv128(z3.LShR(a_hi, sh64), z3.LShR(a_lo, sh64) | (a_hi << (64 - sh64))),
            ),
        ),
    )
    shr_spec = z3.If(z3.UGE(shift, 128), z3.BitVecVal(0, 128), z3.LShR(a128, sh128))
    _assert_unsat(s, shr_impl == shr_spec, "operator>>")

    ub_safe = z3.And(
        z3.Implies(z3.And(z3.UGE(shift, 64), z3.ULT(shift, 128)), z3.ULT(shift - 64, 64)),
        z3.Implies(z3.And(shift != 0, z3.ULT(shift, 64)), z3.And(z3.ULT(shift, 64), z3.ULT(64 - shift, 64))),
    )
    _assert_unsat(s, ub_safe, "shift UB freedom")


def test_uint128_div64_and_div128_step_invariants_z3() -> None:
    """Inductive single-step remainder & borrow invariants for 64-bit and 128-bit division."""
    s = z3.Solver()
    # 64-bit step: rem_hi == 0 && rem_lo < divisor => rem_hi' == 0 && rem_lo' < divisor
    rem_hi, rem_lo, divisor = z3.BitVecs("rem_hi rem_lo divisor", 64)
    bit_val = z3.BitVec("bit_val", 1)
    s.push()
    s.add(divisor != 0, rem_hi == 0, z3.ULT(rem_lo, divisor))
    rem_hi_1 = (rem_hi << 1) | z3.LShR(rem_lo, 63)
    rem_lo_1 = (rem_lo << 1) | z3.ZeroExt(63, bit_val)
    cond = z3.Or(rem_hi_1 != 0, z3.UGE(rem_lo_1, divisor))
    rem_hi_2 = z3.If(cond, rem_hi_1 - z3.If(z3.ULT(rem_lo_1, divisor), z3.BitVecVal(1, 64), z3.BitVecVal(0, 64)), rem_hi_1)
    rem_lo_2 = z3.If(cond, rem_lo_1 - divisor, rem_lo_1)
    _assert_unsat(s, rem_hi_2 == 0, "div64 rem_hi == 0")
    _assert_unsat(s, z3.ULT(rem_lo_2, divisor), "div64 rem_lo < divisor")
    s.pop()

    # 128-bit step: rem192 < d128 => carry == 0, ge equivalence, 3-limb borrow equivalence, rem192' < d128
    r0, r1, r2, d_hi, d_lo = z3.BitVecs("r0 r1 r2 d_hi d_lo", 64)
    d192 = z3.ZeroExt(64, _bv128(d_hi, d_lo))
    rem192 = z3.Concat(r2, r1, r0)
    s.add(d_hi != 0, z3.ULT(rem192, d192))

    _assert_unsat(s, z3.LShR(r2, 63) == 0, "div128 carry == 0")

    r2_s = (r2 << 1) | z3.LShR(r1, 63)
    r1_s = (r1 << 1) | z3.LShR(r0, 63)
    r0_s = (r0 << 1) | z3.ZeroExt(63, bit_val)
    rem192_s = z3.Concat(r2_s, r1_s, r0_s)

    ge = z3.Or(r2_s != 0, z3.UGT(r1_s, d_hi), z3.And(r1_s == d_hi, z3.UGE(r0_s, d_lo)))
    _assert_unsat(s, ge == z3.UGE(rem192_s, d192), "div128 ge equivalence")

    b0 = z3.If(z3.ULT(r0_s, d_lo), z3.BitVecVal(1, 64), z3.BitVecVal(0, 64))
    sub0 = r0_s - d_lo
    d_hi_b = d_hi + b0
    b1 = z3.If(z3.Or(z3.ULT(d_hi_b, b0), z3.ULT(r1_s, d_hi_b)), z3.BitVecVal(1, 64), z3.BitVecVal(0, 64))
    sub1 = r1_s - d_hi_b
    sub2 = r2_s - b1
    sub192 = z3.Concat(sub2, sub1, sub0)

    _assert_unsat(s, z3.Implies(ge, sub192 == (rem192_s - d192)), "div128 3-limb borrow equivalence")
    rem192_next = z3.If(ge, sub192, rem192_s)
    _assert_unsat(s, z3.ULT(rem192_next, d192), "div128 rem < divisor")
