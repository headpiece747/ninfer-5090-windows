"""Bounded Z3 state-machine proofs and bug-refutation checks (docs/maintainer/state-machines.md)."""
from __future__ import annotations

import z3  # type: ignore[import-untyped]


def test_execution_pool_invariants_z3() -> None:
    """Prove generation uniqueness & reservation/slot ownership across 6 bounded steps."""
    FREE, RESERVED, SUBMITTED = 0, 1, 2
    n_slots = 2
    n_handles = 2
    steps = 6

    slot_state = [[z3.Int(f"s_{t}_{i}") for i in range(n_slots)] for t in range(steps + 1)]
    slot_gen = [[z3.Int(f"g_{t}_{i}") for i in range(n_slots)] for t in range(steps + 1)]
    h_active = [[z3.Bool(f"ha_{t}_{j}") for j in range(n_handles)] for t in range(steps + 1)]
    h_slot = [[z3.Int(f"hs_{t}_{j}") for j in range(n_handles)] for t in range(steps + 1)]
    h_gen = [[z3.Int(f"hg_{t}_{j}") for j in range(n_handles)] for t in range(steps + 1)]

    s = z3.Solver()
    for i in range(n_slots):
        s.add(slot_state[0][i] == FREE, slot_gen[0][i] == 0)
    for j in range(n_handles):
        s.add(z3.Not(h_active[0][j]), h_slot[0][j] == 0, h_gen[0][j] == 0)

    for t in range(steps):
        def unchanged_slot(i: int) -> z3.BoolRef:
            return z3.And(
                slot_state[t + 1][i] == slot_state[t][i],
                slot_gen[t + 1][i] == slot_gen[t][i],
            )

        def unchanged_handle(j: int) -> z3.BoolRef:
            return z3.And(
                h_active[t + 1][j] == h_active[t][j],
                h_slot[t + 1][j] == h_slot[t][j],
                h_gen[t + 1][j] == h_gen[t][j],
            )

        choices: list[z3.BoolRef] = []
        for idx in range(n_slots):
            # retire(idx)
            choices.append(
                z3.And(
                    slot_state[t][idx] == SUBMITTED,
                    *[
                        z3.And(slot_state[t + 1][i] == FREE, slot_gen[t + 1][i] == slot_gen[t][i])
                        if i == idx
                        else unchanged_slot(i)
                        for i in range(n_slots)
                    ],
                    *[unchanged_handle(j) for j in range(n_handles)],
                )
            )
            for hid in range(n_handles):
                # try_reserve(idx -> hid)
                choices.append(
                    z3.And(
                        slot_state[t][idx] == FREE,
                        z3.Not(h_active[t][hid]),
                        *[
                            z3.And(
                                slot_state[t + 1][i] == RESERVED,
                                slot_gen[t + 1][i] == slot_gen[t][i] + 1,
                            )
                            if i == idx
                            else unchanged_slot(i)
                            for i in range(n_slots)
                        ],
                        *[
                            z3.And(
                                h_active[t + 1][j],
                                h_slot[t + 1][j] == idx,
                                h_gen[t + 1][j] == slot_gen[t][idx] + 1,
                            )
                            if j == hid
                            else unchanged_handle(j)
                            for j in range(n_handles)
                        ],
                    )
                )
                # accept(hid) on idx
                choices.append(
                    z3.And(
                        h_active[t][hid],
                        h_slot[t][hid] == idx,
                        slot_state[t][idx] == RESERVED,
                        slot_gen[t][idx] == h_gen[t][hid],
                        *[
                            z3.And(
                                slot_state[t + 1][i] == SUBMITTED,
                                slot_gen[t + 1][i] == slot_gen[t][i],
                            )
                            if i == idx
                            else unchanged_slot(i)
                            for i in range(n_slots)
                        ],
                        *[
                            z3.And(
                                z3.Not(h_active[t + 1][j]),
                                h_slot[t + 1][j] == h_slot[t][j],
                                h_gen[t + 1][j] == h_gen[t][j],
                            )
                            if j == hid
                            else unchanged_handle(j)
                            for j in range(n_handles)
                        ],
                    )
                )
                # release(hid)
                choices.append(
                    z3.And(
                        h_active[t][hid],
                        *[
                            z3.If(
                                z3.And(
                                    h_slot[t][hid] == i,
                                    slot_gen[t][i] == h_gen[t][hid],
                                    slot_state[t][i] == RESERVED,
                                ),
                                z3.And(slot_state[t + 1][i] == FREE, slot_gen[t + 1][i] == slot_gen[t][i]),
                                unchanged_slot(i),
                            )
                            for i in range(n_slots)
                        ],
                        *[
                            z3.And(
                                z3.Not(h_active[t + 1][j]),
                                h_slot[t + 1][j] == h_slot[t][j],
                                h_gen[t + 1][j] == h_gen[t][j],
                            )
                            if j == hid
                            else unchanged_handle(j)
                            for j in range(n_handles)
                        ],
                    )
                )
        s.add(z3.Or(*choices))

    bad_states: list[z3.BoolRef] = []
    for t in range(steps + 1):
        for i in range(n_slots):
            matches = z3.Sum(
                [
                    z3.If(z3.And(h_active[t][j], h_slot[t][j] == i, h_gen[t][j] == slot_gen[t][i]), 1, 0)
                    for j in range(n_handles)
                ]
            )
            bad_states.append(z3.And(slot_state[t][i] == FREE, matches != 0))
            bad_states.append(z3.And(slot_state[t][i] == SUBMITTED, matches != 0))
            bad_states.append(z3.And(slot_state[t][i] == RESERVED, matches != 1))

    s.add(z3.Or(*bad_states))
    assert s.check() == z3.unsat


def test_worker_loop_discard_decision_issue_2a_z3() -> None:
    """Refute unfixed WorkerLoop (Discarding -> Decision -> throw) and prove fix is unsat."""
    RUNNING, DECISION, RESULT, RETIRING, DISCARDING, EMPTY = 0, 1, 2, 3, 4, 5

    def check_model(fixed: bool) -> z3.CheckSatResult:
        s = z3.Solver()
        phase = [z3.Int(f"p_{t}") for t in range(4)]
        discarded = [z3.Bool(f"disc_{t}") for t in range(4)]
        threw = [z3.Bool(f"err_{t}") for t in range(4)]
        s.add(phase[0] == RUNNING, z3.Not(discarded[0]), z3.Not(threw[0]))
        for t in range(3):
            ev = z3.Int(f"ev_{t}")  # 0=Discard, 1=DecisionNeeded, 2=DeviceRetired (only after discard)
            s.add(ev >= 0, ev <= 2)
            t_discard = z3.And(
                ev == 0,
                z3.Or(phase[t] == RUNNING, phase[t] == DECISION, phase[t] == RESULT),
                phase[t + 1] == DISCARDING,
                discarded[t + 1],
                z3.Not(threw[t + 1]),
            )
            if fixed:
                t_dec = z3.And(
                    ev == 1,
                    z3.Or(phase[t] == RUNNING, phase[t] == DISCARDING),
                    discarded[t + 1] == discarded[t],
                    z3.If(
                        phase[t] == DISCARDING,
                        z3.And(phase[t + 1] == DISCARDING, z3.Not(threw[t + 1])),
                        z3.If(
                            phase[t] == RUNNING,
                            z3.And(phase[t + 1] == DECISION, z3.Not(threw[t + 1])),
                            z3.And(phase[t + 1] == phase[t], threw[t + 1]),
                        ),
                    ),
                )
            else:
                t_dec = z3.And(
                    ev == 1,
                    z3.Or(phase[t] == RUNNING, phase[t] == DISCARDING),
                    discarded[t + 1] == discarded[t],
                    phase[t + 1] == DECISION,
                    z3.Not(threw[t + 1]),
                )
            t_ret = z3.And(
                ev == 2,
                discarded[t],
                z3.Not(discarded[t + 1]),
                z3.If(
                    z3.Or(phase[t] == RETIRING, phase[t] == DISCARDING),
                    z3.And(phase[t + 1] == EMPTY, z3.Not(threw[t + 1])),
                    z3.And(phase[t + 1] == phase[t], threw[t + 1]),
                ),
            )
            s.add(z3.Or(t_discard, t_dec, t_ret))
        s.add(z3.Or(*threw))
        return s.check()

    assert check_model(fixed=False) == z3.sat, "Expected counterexample on unfixed WorkerLoop"
    assert check_model(fixed=True) == z3.unsat, "Fixed WorkerLoop should never throw"


def test_engine_replay_capture_issue_1a_z3() -> None:
    """Refute unfixed ReplayProgress(capture_ready & complete) and prove fix preserves resume_phase."""
    REPLAY, DECODE_READY = 0, 1

    def check_model(fixed: bool) -> z3.CheckSatResult:
        s = z3.Solver()
        capture_ready, complete = z3.Bools("capture_ready complete")
        s.add(capture_ready, complete)
        resume_phase = DECODE_READY

        if not fixed:
            post_capture_state = REPLAY
            model_state = resume_phase
            final_state = post_capture_state
        else:
            model_state = resume_phase
            post_capture_state = model_state
            final_state = post_capture_state

        s.add(final_state != resume_phase)
        return s.check()

    assert check_model(fixed=False) == z3.sat
    assert check_model(fixed=True) == z3.unsat


def test_distributed_multi_decision_issue_2b_z3() -> None:
    """Symbolic Z3 check: DecisionNeeded -> supply() -> DecisionConsumed -> DecisionNeeded."""
    RUNNING, DECISION = 0, 1

    def check_model(mode: str) -> z3.CheckSatResult:
        # mode == "reset_in_supply": breaks DecisionConsumed (Blocker #1)
        # mode == "never_reset": breaks second DecisionNeeded (Issue 2B)
        # mode == "reset_after_consumed": satisfies both DecisionConsumed and second DecisionNeeded
        s = z3.Solver()
        phase = [z3.Int(f"p_{t}") for t in range(5)]
        has_dec = [z3.Bool(f"hd_{t}") for t in range(5)]
        threw = [z3.Bool(f"err_{t}") for t in range(5)]
        s.add(phase[0] == RUNNING, z3.Not(has_dec[0]), z3.Not(threw[0]))

        # Step 0->1: DecisionNeeded #1
        s.add(phase[1] == DECISION, has_dec[1], z3.Not(threw[1]))
        # Step 1->2: supply()
        s.add(phase[2] == RUNNING)
        if mode == "reset_in_supply":
            s.add(z3.Not(has_dec[2]), z3.Not(threw[2]))
        else:
            s.add(has_dec[2] == has_dec[1], z3.Not(threw[2]))
        # Step 2->3: DecisionConsumed (requires has_dec[2]!)
        s.add(phase[3] == phase[2])
        if mode == "reset_after_consumed":
            s.add(z3.If(has_dec[2], z3.And(z3.Not(has_dec[3]), z3.Not(threw[3])), z3.And(has_dec[3] == has_dec[2], threw[3])))
        else:
            s.add(has_dec[3] == has_dec[2], threw[3] == z3.Not(has_dec[2]))
        # Step 3->4: DecisionNeeded #2 (requires phase[3] == RUNNING and not has_dec[3])
        s.add(
            z3.If(
                z3.And(phase[3] == RUNNING, z3.Not(has_dec[3])),
                z3.And(phase[4] == DECISION, has_dec[4], z3.Not(threw[4])),
                z3.And(phase[4] == phase[3], has_dec[4] == has_dec[3], threw[4]),
            )
        )
        s.add(z3.Or(*threw))
        return s.check()

    assert check_model("reset_in_supply") == z3.sat
    assert check_model("never_reset") == z3.sat
    assert check_model("reset_after_consumed") == z3.unsat
