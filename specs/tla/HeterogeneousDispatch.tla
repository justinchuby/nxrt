----------------------- MODULE HeterogeneousDispatch -----------------------
\* One frozen epoch. Three routed contributions must each be combined once.
\* An eligible device has the implementation AND the matching weight replica.
\* Two small contributions compete with a wider one for execution lanes.
EXTENDS Naturals, FiniteSets

Devices == {"local","peer","remote"}
Jobs == 1..3
Width(j) == IF j = 3 THEN 2 ELSE 1
Lanes(d) == IF d = "local" THEN 1 ELSE 2
Supports(j,d) == j # 3 \/ d # "peer"
HasCopy(j,d) == j # 1 \/ d # "remote"

VARIABLES active, results, combined
vars == <<active, results, combined>>
Busy(j) == \E d \in Devices: <<j,d>> \in active
Used(d) == Cardinality({p \in Jobs \X (1..2): <<p[1],d>> \in active /\ p[2] <= Width(p[1])})

Init ==
    /\ active = {} /\ results = {}
    /\ combined = [j \in Jobs |-> 0]

Dispatch(j,d) ==
    /\ ~Busy(j) /\ j \notin results /\ combined[j] = 0
    /\ Supports(j,d) /\ HasCopy(j,d)
    /\ Used(d) + Width(j) <= Lanes(d)
    /\ active' = active \cup {<<j,d>>}
    /\ UNCHANGED <<results, combined>>

Finish(j,d) ==
    /\ <<j,d>> \in active
    /\ active' = active \ {<<j,d>>}
    /\ results' = results \cup {j}
    /\ UNCHANGED combined

Combine(j) ==
    /\ j \in results
    /\ results' = results \ {j}
    /\ combined' = [combined EXCEPT ![j] = @ + 1]
    /\ UNCHANGED active

Next ==
    \E j \in Jobs: Combine(j) \/ \E d \in Devices: Dispatch(j,d) \/ Finish(j,d)
Spec == Init /\ [][Next]_vars /\ WF_vars(Next)

Eligible == \A p \in active: Supports(p[1],p[2]) /\ HasCopy(p[1],p[2])
Capacity == \A d \in Devices: Used(d) <= Lanes(d)
UniqueOwner ==
    \A j \in Jobs:
        Cardinality({d \in Devices: <<j,d>> \in active})
        + (IF j \in results THEN 1 ELSE 0) + combined[j] <= 1
Done == \A j \in Jobs: combined[j] = 1
ProgressPossible == Done \/ ENABLED Next
Drains == <>Done
=============================================================================
