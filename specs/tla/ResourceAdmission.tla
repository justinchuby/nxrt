------------------------- MODULE ResourceAdmission -------------------------
\* Two requests acquire opposite device extents incrementally. A partial
\* holder needs one unit on the other device before it can release both.
\* A suspended request has checkpointed externally and returned its charges.
EXTENDS Naturals

Devices == {1,2}
Requests == {1,2}
Capacity(d) == IF d = 1 THEN 2 ELSE 3
Peak(r,d) == IF r = d THEN Capacity(d) ELSE 1
VARIABLES status, paused
vars == <<status, paused>>

Held(s,r,d) ==
    CASE s[r] = "ready" -> Peak(r,d)
      [] s[r] = "partial" /\ r = d -> Capacity(d)
      [] OTHER -> 0
Free(s,d) == Capacity(d) - Held(s,1,d) - Held(s,2,d)
CanFinish(s,r) ==
    \A d \in Devices: Peak(r,d) <= Free(s,d) + Held(s,r,d)

\* With two clients each able to fit alone, one feasible completion
\* suffices. A general planner must check the entire drain order.
Safe(s) == \E r \in Requests: s[r] # "done" /\ CanFinish(s,r)

Init == status = [r \in Requests |-> "waiting"] /\ paused = {}

Acquire(r) ==
    /\ status[r] \in {"waiting","partial"}
    /\ LET next == [status EXCEPT ![r] = IF @ = "waiting" THEN "partial" ELSE "ready"]
       IN /\ \A d \in Devices: Held(next,r,d) <= Free(status,d) + Held(status,r,d)
          /\ Safe(next)
          /\ status' = next
    /\ UNCHANGED paused

Finish(r) ==
    /\ status[r] = "ready"
    /\ status' = [status EXCEPT ![r] = "done"]
    /\ UNCHANGED paused

\* Limit preemption to once per request. Unbounded preemption could starve it.
Pause(r) ==
    /\ status[r] = "partial" /\ r \notin paused
    /\ paused' = paused \cup {r}
    /\ status' = [status EXCEPT ![r] = "waiting"]

Work == \E r \in Requests: Acquire(r) \/ Finish(r)
Next == Work \/ \E r \in Requests: Pause(r)
Spec == Init /\ [][Next]_vars /\ WF_vars(Work)
Done == \A r \in Requests: status[r] = "done"
CapacityRespected == \A d \in Devices: Free(status,d) >= 0
ProgressPossible == Done \/ ENABLED Work
Drains == <>Done
=============================================================================
