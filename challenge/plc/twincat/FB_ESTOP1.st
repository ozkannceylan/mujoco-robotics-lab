(*
 * NON-SAFETY-RATED BEHAVIORAL STAND-IN MODEL (NOT FOR SAFETY USE).
 * Mirrors SafetyGate latch and human-handoff semantics for behavioral
 * parity only. On a real UR5e cell, TwinSAFE FB ESTOP on EL6910 owns
 * the safety stop and restart sequence; standard PLC code only observes.
 *
 * Startup note:
 *   Beckhoff TwinSAFE FB ESTOP powers up safe (START state 6) and needs a
 *   rising AND falling edge at Restart. Python SafetyGate powers up in
 *   READY (holding) with bPrevAck := TRUE so stuck startup buttons cannot
 *   trigger edges. Set bBornLatched := FALSE for replay parity, or
 *   bBornLatched := TRUE to test born-latched cold start (S1).
 *)
FUNCTION_BLOCK FB_ESTOP1
VAR_INPUT
    bResetOk            : BOOL;   (* live world healthy (no active hazard) *)
    bAck                : BOOL;   (* human reset button level *)
    bOperatorIsHuman    : BOOL;   (* operator source == human_operator *)
    bOperatorTokenValid : BOOL;   (* operator token accepted *)
    nResetSeq           : DINT;   (* monotonic reset attempt sequence *)
    bBornLatched        : BOOL;   (* TRUE = power up halted/latched *)
    bAiResetRequest     : BOOL;   (* separate AI reset channel (always rejected) *)
    bRequireIntentBind  : BOOL;   (* TRUE = require explicit intent ID binding *)
    nPendingIntentId    : DINT;   (* pending recovery intent ID *)
    nAckIntentId        : DINT;   (* operator ack intent ID *)
    bNeedDisposition    : BOOL;
    nHumanDisposition   : DINT;
END_VAR
VAR_OUTPUT
    bLatched            : BOOL;   (* TRUE until valid human ack edge *)
    bRunPermissive      : BOOL;   (* bResetOk AND NOT bLatched *)
    bAckEdge            : BOOL;   (* TRUE on single scan of ack rising edge *)
    bResetGranted       : BOOL;   (* TRUE on scan where latch cleared *)
    nRejectReason       : DINT;   (* 0=none, 1..7 reject code *)
    nLastAcceptedSeq    : DINT;   (* monotonic seq of last granted reset *)
    bAiResetBlocked     : BOOL;   (* TRUE when bAiResetRequest is active *)
    nAiResetRejectCount : DINT;   (* count of blocked AI reset attempts *)
    nLastAcceptedIntentId : DINT; (* last accepted recovery intent ID *)
END_VAR
VAR
    bInitialized        : BOOL := FALSE;
    (* Cold-start TRUE: a button held high at startup never yields an edge. *)
    bPrevAck            : BOOL := TRUE;
END_VAR

IF NOT bInitialized THEN
    bLatched := bBornLatched;
    bInitialized := TRUE;
END_IF;

bAckEdge := bAck AND (NOT bPrevAck);
bPrevAck := bAck;

bResetGranted := FALSE;
nRejectReason := 0;
bAiResetBlocked := bAiResetRequest;

(* Any unhealthy condition latches immediately; clearing never auto-restarts. *)
IF NOT bResetOk THEN
    bLatched := TRUE;
END_IF;

IF bAiResetRequest THEN
    (* Separate AI reset channel NEVER drives Ack/Start and never clears bLatched,
       even if host bugs simultaneously assert human/token/ack flags. *)
    IF nAiResetRejectCount < 2147483647 THEN
        nAiResetRejectCount := nAiResetRejectCount + 1;
    END_IF;
    nRejectReason := 6;
ELSIF bLatched THEN
    IF bAckEdge THEN
        IF NOT bOperatorIsHuman THEN
            nRejectReason := 1;
        ELSIF NOT bOperatorTokenValid THEN
            nRejectReason := 2;
        ELSIF NOT bResetOk THEN
            nRejectReason := 3;
        ELSIF NOT (nResetSeq > nLastAcceptedSeq) THEN
            nRejectReason := 5;
        ELSIF (bRequireIntentBind OR (nPendingIntentId <> 0)) AND
              ((nAckIntentId <= 0) OR
               (nAckIntentId <> nPendingIntentId) OR
               (nAckIntentId <= nLastAcceptedIntentId)) THEN
            nRejectReason := 7;
        ELSIF bNeedDisposition AND (nHumanDisposition <> 1) AND
              (nHumanDisposition <> 2) THEN
            nRejectReason := 8;
        ELSE
            bLatched := FALSE;
            nLastAcceptedSeq := nResetSeq;
            IF bRequireIntentBind OR (nPendingIntentId <> 0) THEN
                nLastAcceptedIntentId := nAckIntentId;
            END_IF;
            bResetGranted := TRUE;
            nRejectReason := 0;
        END_IF;
    ELSIF bAck THEN
        nRejectReason := 4;
    END_IF;
END_IF;

bRunPermissive := bResetOk AND (NOT bLatched);
END_FUNCTION_BLOCK
