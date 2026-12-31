-------------------------- MODULE DistributedEpoch --------------------------
\* One failover. A partitioned rank can still finish DMA and send a result.
\* A healthy rank drains independently. The successor has disjoint storage
\* until the old epoch supplies completion or physical isolation evidence.
EXTENDS Naturals, FiniteSets

Ranks == {"survivor", "partitioned"}
VARIABLES phase, submitted, running, isolated, accepted, retired, retry, completed
vars == <<phase, submitted, running, isolated, accepted, retired, retry, completed>>

Init ==
    /\ phase = "open"
    /\ completed = {}
    /\ submitted = {}
    /\ running = {}
    /\ isolated = {}
    /\ accepted = {}
    /\ retired = FALSE
    /\ retry = "idle"

Submit(r) ==
    /\ phase = "open"
    /\ r \notin submitted
    /\ submitted' = submitted \cup {r}
    /\ running' = running \cup {r}
    /\ UNCHANGED <<phase, isolated, accepted, retired, retry, completed>>

Fence ==
    /\ phase = "open"
    /\ phase' = "fenced"
    /\ UNCHANGED <<submitted, running, isolated, accepted, retired, retry, completed>>

\* A result can arrive on either side of the fence. Only the coordinator
\* can publish. Finishing a local write is always legal until isolated.
Complete(r) ==
    /\ r \in running
    /\ running' = running \ {r}
    /\ accepted' = IF phase = "open" THEN accepted \cup {r} ELSE accepted
    /\ UNCHANGED <<phase, submitted, isolated, retired, retry>>
    /\ completed' = completed \cup {r}

Isolate ==
    /\ phase # "open"
    /\ "partitioned" \in running
    /\ isolated' = {"partitioned"}
    /\ running' = running \ {"partitioned"}
    /\ UNCHANGED <<phase, submitted, accepted, retired, retry, completed>>

\* A timeout may start a new epoch. It grants no right to reuse old memory.
Restart ==
    /\ phase = "fenced"
    /\ phase' = "successor"
    /\ retry' = IF accepted = Ranks THEN "unneeded" ELSE "active"
    /\ UNCHANGED <<submitted, running, isolated, accepted, retired, completed>>

PublishRetry ==
    /\ retry = "active"
    /\ retry' = "published"
    /\ UNCHANGED <<phase, submitted, running, isolated, accepted, retired, completed>>

Retire ==
    /\ phase # "open"
    /\ ~retired /\ running = {}
    /\ retired' = TRUE
    /\ UNCHANGED <<phase, submitted, running, isolated, accepted, retry, completed>>

Next ==
    \/ \E r \in Ranks: Submit(r) \/ Complete(r)
    \/ Fence \/ Restart \/ Isolate \/ Retire \/ PublishRetry

Spec ==
    /\ Init /\ [][Next]_vars
    /\ WF_vars(Restart) /\ WF_vars(Retire) /\ WF_vars(PublishRetry)
    /\ WF_vars(Complete("survivor")) /\ WF_vars(Isolate)

TypeOK ==
    /\ phase \in {"open","fenced","successor"}
    /\ accepted \subseteq submitted /\ submitted \subseteq Ranks
    /\ completed \subseteq submitted /\ running \subseteq submitted /\ isolated \subseteq {"partitioned"}
    /\ retired \in BOOLEAN /\ retry \in {"idle","active","unneeded","published"}

FenceHolds == [][phase # "open" => UNCHANGED <<submitted, accepted>>]_vars
SafeReuse == retired => running = {}
SinglePublication == ~(accepted = Ranks /\ retry = "published")
\* Every submitted rank must have actual completion or isolation evidence.
Settled == retired => submitted = completed \cup isolated /\ completed \cap isolated = {}
Drain == (phase # "open") ~> (retired /\ retry \in {"published", "unneeded"})
=============================================================================
