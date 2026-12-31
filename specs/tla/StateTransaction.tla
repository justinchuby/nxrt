--------------------------- MODULE StateTransaction --------------------------
\* Two one-shot writers on a parent. Committed snapshots are immutable.
\* A child can bind either the initial or a later committed snapshot.
\* A rollback restores data but advances the generation to prevent ABA.
EXTENDS Integers

Writers == {1, 2}
Members == {"cache", "rng", "recurrent"}
Snapshot(v) == [m \in Members |-> v]
VARIABLES head, generation, phase, base, staged, provisional, visible,
          child, forkBase, rewound
vars == <<head, generation, phase, base, staged, provisional, visible,
          child, forkBase, rewound>>

Init ==
    /\ head = Snapshot(0) /\ visible = 0 /\ generation = 0
    /\ phase = [w \in Writers |-> "idle"]
    /\ base = [w \in Writers |-> 0]
    /\ staged = [w \in Writers |-> {}]
    /\ provisional = {}
    /\ child = Snapshot(0) /\ forkBase = -1
    /\ rewound = FALSE

Begin(w) ==
    /\ phase[w] = "idle"
    /\ phase' = [phase EXCEPT ![w] = "active"]
    /\ base' = [base EXCEPT ![w] = generation]
    /\ UNCHANGED <<staged, head, generation, provisional, visible, child, forkBase, rewound>>

Stage(w,m) ==
    /\ phase[w] = "active" /\ m \notin staged[w]
    /\ staged' = [staged EXCEPT ![w] = @ \cup {m}]
    /\ UNCHANGED <<phase, base, head, generation, provisional, visible, child, forkBase, rewound>>

Preview(w) ==
    /\ phase[w] = "active" /\ w \notin provisional
    /\ provisional' = provisional \cup {w}
    /\ UNCHANGED <<phase, base, staged, head, generation, visible, child, forkBase, rewound>>

Commit(w) ==
    /\ phase[w] = "active" /\ staged[w] = Members
    /\ base[w] = generation
    /\ head' = Snapshot(w) /\ visible' = w
    /\ generation' = generation + 1
    /\ phase' = [phase EXCEPT ![w] = "committed"]
    /\ provisional' = provisional \ {w}
    /\ UNCHANGED <<base, staged, child, forkBase, rewound>>

Abort(w) ==
    /\ phase[w] = "active"
    /\ phase' = [phase EXCEPT ![w] = "aborted"]
    /\ provisional' = provisional \ {w}
    /\ UNCHANGED <<head, generation, visible, base, staged, child, forkBase, rewound>>

Fork ==
    /\ forkBase = -1
    /\ forkBase' = head["cache"] /\ child' = head
    /\ UNCHANGED <<phase, base, staged, head, generation, provisional, visible, rewound>>

ChildWrite ==
    /\ forkBase # -1 /\ child # Snapshot(3)
    /\ child' = Snapshot(3)
    /\ UNCHANGED <<phase, base, staged, head, generation, provisional, visible, forkBase, rewound>>

\* Rewind the coupled state to a retained initial checkpoint. Previously
\* published output stays in the history. Only the next state changes.
Rewind ==
    /\ ~rewound /\ visible # 0
    /\ rewound' = TRUE /\ generation' = generation + 1
    /\ head' = Snapshot(0)
    /\ UNCHANGED <<phase, base, staged, provisional, visible, child, forkBase>>

Next ==
    \/ \E w \in Writers: Begin(w) \/ Preview(w) \/ Commit(w) \/ Abort(w)
                           \/ \E m \in Members: Stage(w,m)
    \/ Fork \/ ChildWrite \/ Rewind

Spec == Init /\ [][Next]_vars /\ \A w \in Writers: WF_vars(Abort(w) \/ Commit(w))

TypeOK ==
    /\ head \in [Members -> 0..2] /\ child \in [Members -> 0..3]
    /\ phase \in [Writers -> {"idle","active","aborted","committed"}]
    /\ staged \in [Writers -> SUBSET Members] /\ base \in [Writers -> 0..3]
    /\ provisional \subseteq Writers /\ generation \in 0..3
    /\ forkBase \in ({-1} \cup 0..2) /\ visible \in 0..2 /\ rewound \in BOOLEAN

NoLeakedPreview == \A w \in provisional: phase[w] = "active"
ChildIsolated == forkBase # -1 => child \in {Snapshot(forkBase), Snapshot(3)}
Published == {w \in Writers: phase[w] = "committed"}
AtomicStep ==
    [][\/ UNCHANGED <<head, visible, generation, Published, rewound>>
       \/ /\ ~rewound /\ rewound' /\ head' = Snapshot(0) /\ UNCHANGED Published
          /\ visible' = visible /\ generation' = generation + 1
       \/ \E w \in Writers:
            /\ phase[w] = "active" /\ phase'[w] = "committed"
            /\ base[w] = generation /\ staged[w] = Members
            /\ head' = Snapshot(w) /\ visible' = w /\ generation' = generation + 1]_vars
Resolve == \A w \in Writers: (phase[w] = "active") ~> (phase[w] \in {"committed","aborted"})
=============================================================================
