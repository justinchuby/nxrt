------------------------- MODULE PlacementMigration -------------------------
\* One immutable contribution, two legal destinations and two consumers.
\* A single speculative copy can be joined, cancelled, or fail. Cancellation
\* keeps both DMA leases until completion. Readers pin their own table epoch.
EXTENDS Naturals, FiniteSets

Users == {1,2}
VARIABLES route, fill, oldLive, spare, reader, returned
vars == <<route, fill, oldLive, spare, reader, returned>>
Waiting == {u \in Users: reader[u] = "joined"}
InFlight == fill \in {"copying","cancelling"}

Init ==
    /\ route = "old" /\ fill = "absent" /\ oldLive = TRUE
    /\ spare \in {0,1}
    /\ reader = [u \in Users |-> "idle"]
    /\ returned = [u \in Users |-> 0]

Prefetch ==
    /\ fill = "absent" /\ spare = 1
    /\ fill' = "copying"
    /\ UNCHANGED <<route, oldLive, spare, reader, returned>>

Request(u) ==
    /\ reader[u] = "idle"
    /\ reader' = [reader EXCEPT ![u] = IF fill = "copying" THEN "joined" ELSE route]
    /\ UNCHANGED <<route, fill, oldLive, spare, returned>>

Cancel ==
    /\ fill = "copying" /\ Waiting = {}
    /\ fill' = "cancelling"
    /\ UNCHANGED <<route, oldLive, spare, reader, returned>>

FinishCopy(ok) ==
    /\ InFlight
    /\ LET ready == ok /\ fill = "copying"
       IN /\ fill' = IF ready THEN "ready" ELSE "discarded"
          /\ reader' = [u \in Users |-> IF u \in Waiting
                       THEN (IF ready THEN "new" ELSE "old") ELSE reader[u]]
    /\ UNCHANGED <<route, oldLive, spare, returned>>

Publish ==
    /\ route = "old" /\ fill = "ready"
    /\ route' = "new"
    /\ UNCHANGED <<fill, oldLive, spare, reader, returned>>

Return(u) ==
    /\ reader[u] \in {"old","new"}
    /\ reader' = [reader EXCEPT ![u] = "done"]
    /\ returned' = [returned EXCEPT ![u] = @ + 1]
    /\ UNCHANGED <<route, fill, oldLive, spare>>

Retire ==
    /\ oldLive /\ route = "new"
    /\ \A u \in Users: reader[u] # "old"
    /\ oldLive' = FALSE
    /\ UNCHANGED <<route, fill, spare, reader, returned>>

Complete == \E ok \in BOOLEAN: FinishCopy(ok)
Next == Prefetch \/ Cancel \/ Complete \/ Publish \/ Retire
        \/ \E u \in Users: Request(u) \/ Return(u)
Spec ==
    /\ Init /\ [][Next]_vars
    /\ WF_vars(Complete) /\ WF_vars(Retire)
    /\ \A u \in Users: WF_vars(Return(u))

WithinBudget == (IF oldLive THEN 1 ELSE 0) + (IF InFlight \/ fill = "ready" THEN 1 ELSE 0) <= 1 + spare
ValidTable == IF route = "old" THEN oldLive ELSE fill = "ready"
LiveBindings ==
    /\ InFlight => oldLive
    /\ \A u \in Users:
        /\ reader[u] = "old" => oldLive
        /\ reader[u] = "new" => fill = "ready"
        /\ reader[u] = "joined" => fill = "copying"
SingleResult == \A u \in Users: returned[u] = IF reader[u] = "done" THEN 1 ELSE 0
Progress ==
    /\ \A u \in Users: (reader[u] # "idle") ~> (reader[u] = "done")
    /\ (route = "new") ~> (~oldLive)
    /\ InFlight ~> (~InFlight)
=============================================================================
