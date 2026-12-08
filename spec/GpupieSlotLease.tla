---- MODULE GpupieSlotLease ----
EXTENDS Naturals, FiniteSets

CONSTANTS Jobs, SlotLimit, MaxClock, FixEnabled

VARIABLES
    clock,
    jobState,
    slotOwner,
    slotAcquiredAt,
    slotHeartbeatAt,
    slotIsPending,
    remoteGpuActive,
    warmPool,
    providerRegistered,
    jobBorrowedLease,
    reapedJobs

vars == <<clock, jobState, slotOwner, slotAcquiredAt, slotHeartbeatAt,
          slotIsPending, remoteGpuActive, warmPool, providerRegistered,
          jobBorrowedLease, reapedJobs>>

States == {"queued", "slot_acquired", "launching", "running", "fetching",
           "returning_lease", "ok", "failed"}

Init ==
    /\ clock = 0
    /\ jobState = [j \in Jobs |-> "queued"]
    /\ slotOwner = {}
    /\ slotAcquiredAt = [j \in Jobs |-> 0]
    /\ slotHeartbeatAt = [j \in Jobs |-> 0]
    /\ slotIsPending = [j \in Jobs |-> FALSE]
    /\ remoteGpuActive = {}
    /\ warmPool = {}
    /\ providerRegistered = {}
    /\ jobBorrowedLease = [j \in Jobs |-> "none"]
    /\ reapedJobs = {}

Tick ==
    /\ clock < MaxClock
    /\ clock' = clock + 1
    /\ UNCHANGED <<jobState, slotOwner, slotAcquiredAt, slotHeartbeatAt,
                   slotIsPending, remoteGpuActive, warmPool, providerRegistered,
                   jobBorrowedLease, reapedJobs>>

AcquirePendingSlot(j) ==
    /\ jobState[j] = "queued"
    /\ Cardinality(slotOwner) < SlotLimit
    /\ slotOwner' = slotOwner \cup {j}
    /\ slotAcquiredAt' = [slotAcquiredAt EXCEPT ![j] = clock]
    /\ slotHeartbeatAt' = [slotHeartbeatAt EXCEPT ![j] = clock]
    /\ slotIsPending' = [slotIsPending EXCEPT ![j] = TRUE]
    /\ jobState' = [jobState EXCEPT ![j] = "slot_acquired"]
    /\ UNCHANGED <<clock, remoteGpuActive, warmPool, providerRegistered,
                   jobBorrowedLease, reapedJobs>>

LaunchStart(j) ==
    /\ jobState[j] = "slot_acquired"
    /\ remoteGpuActive' = remoteGpuActive \cup {j}
    /\ jobState' = [jobState EXCEPT ![j] = "launching"]
    /\ UNCHANGED <<clock, slotOwner, slotAcquiredAt, slotHeartbeatAt, slotIsPending,
                   warmPool, providerRegistered, jobBorrowedLease, reapedJobs>>

LaunchFinishUpdateSlot(j) ==
    /\ jobState[j] = "launching"
    /\ IF j \in slotOwner
       THEN
           /\ slotIsPending' = [slotIsPending EXCEPT ![j] = FALSE]
           /\ slotHeartbeatAt' = [slotHeartbeatAt EXCEPT ![j] = clock]
           /\ jobState' = [jobState EXCEPT ![j] = "running"]
           /\ UNCHANGED <<slotOwner, remoteGpuActive, reapedJobs>>
       ELSE IF FixEnabled
       THEN
           /\ remoteGpuActive' = remoteGpuActive \ {j}
           /\ jobState' = [jobState EXCEPT ![j] = "failed"]
           /\ UNCHANGED <<slotOwner, slotIsPending, slotHeartbeatAt, reapedJobs>>
       ELSE
           /\ IF Cardinality(slotOwner) < SlotLimit
              THEN /\ slotOwner' = slotOwner \cup {j}
                   /\ slotIsPending' = [slotIsPending EXCEPT ![j] = FALSE]
                   /\ slotHeartbeatAt' = [slotHeartbeatAt EXCEPT ![j] = clock]
              ELSE UNCHANGED <<slotOwner, slotIsPending, slotHeartbeatAt>>
           /\ jobState' = [jobState EXCEPT ![j] = "running"]
           /\ UNCHANGED <<remoteGpuActive, reapedJobs>>
    /\ UNCHANGED <<clock, slotAcquiredAt, warmPool, providerRegistered, jobBorrowedLease>>

ReapStaleSlot(j) ==
    /\ j \in slotOwner
    /\ (slotIsPending[j] /\ clock - slotAcquiredAt[j] >= 1)
       \/ (~slotIsPending[j] /\ clock - slotHeartbeatAt[j] >= 1)
    /\ slotOwner' = slotOwner \ {j}
    /\ reapedJobs' = reapedJobs \cup {j}
    /\ IF FixEnabled
       THEN /\ remoteGpuActive' = remoteGpuActive \ {j}
            /\ jobState' = [jobState EXCEPT ![j] = "failed"]
       ELSE UNCHANGED <<remoteGpuActive, jobState>>
    /\ UNCHANGED <<clock, slotAcquiredAt, slotHeartbeatAt, slotIsPending,
                   warmPool, providerRegistered, jobBorrowedLease>>

BeginFetchOutputs(j) ==
    /\ jobState[j] = "running"
    /\ IF FixEnabled
       THEN UNCHANGED slotOwner
       ELSE slotOwner' = slotOwner \ {j}
    /\ jobState' = [jobState EXCEPT ![j] = "fetching"]
    /\ UNCHANGED <<clock, slotAcquiredAt, slotHeartbeatAt, slotIsPending,
                   remoteGpuActive, warmPool, providerRegistered,
                   jobBorrowedLease, reapedJobs>>

CommitSuccess(j) ==
    /\ jobState[j] = "fetching"
    /\ remoteGpuActive' = remoteGpuActive \ {j}
    /\ slotOwner' = slotOwner \ {j}
    /\ jobState' = [jobState EXCEPT ![j] =
            IF FixEnabled /\ j \in reapedJobs THEN "failed" ELSE "ok"]
    /\ UNCHANGED <<clock, slotAcquiredAt, slotHeartbeatAt, slotIsPending,
                   warmPool, providerRegistered, jobBorrowedLease, reapedJobs>>

Next ==
    \/ Tick
    \/ \E j \in Jobs :
        \/ AcquirePendingSlot(j)
        \/ LaunchStart(j)
        \/ LaunchFinishUpdateSlot(j)
        \/ ReapStaleSlot(j)
        \/ BeginFetchOutputs(j)
        \/ CommitSuccess(j)

Spec == Init /\ [][Next]_vars

ActiveGpusWithinSlotLimit == Cardinality(remoteGpuActive) <= SlotLimit

NoReapedJobResurrectedAsOk ==
    \A j \in Jobs : (j \in reapedJobs) => jobState[j] /= "ok"

====
