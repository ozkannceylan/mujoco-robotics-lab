(*
 * NON-SAFETY-RATED BEHAVIORAL STAND-IN MODEL (NOT FOR SAFETY USE).
 * Cyclic supervisory PLC stand-in wiring FB_SpeedAndSensorMonitor and
 * FB_ESTOP1 to mirror SafetyGate. On a real UR5e cell, TwinSAFE on the
 * EL6910 owns the safety stop and Safe Limited Speed; MAIN only observes
 * and sequences non-safety motion requests.
 *)
PROGRAM MAIN
VAR
    fbMonitor    : FB_SpeedAndSensorMonitor;
    fbEstop      : FB_ESTOP1;
    // Cold-start TRUE: a start button held high at startup never starts motion.
    bPrevStart   : BOOL := TRUE;
    bWasLatched  : BOOL := FALSE;
    bHumanAuth   : BOOL := FALSE;
    bPermitFull  : BOOL := FALSE;
    bPermitSlow  : BOOL := FALSE;
    bFaultHold   : BOOL := FALSE;
    nStartReject : DINT := 0;
END_VAR

// 1. Evaluate sensor validity, watchdogs, dual-channel, S, and overspeed
fbMonitor(
    fNowMono          := fNowMono,
    fPersonDistA      := fPersonDistA,
    fPersonDistB      := fPersonDistB,
    fPersonSpeed      := fPersonSpeed,
    fSensorStampA     := fSensorStampA,
    fSensorStampB     := fSensorStampB,
    bPacketReceived   := bPacketReceived,
    bHasSeq           := bHasSeq,
    nSeq              := nSeq,
    nMissedHeartbeats := nMissedHeartbeats,
    afJointPos        := afJointPos,
    afJointVel        := afJointVel,
    bBiasFinite       := bBiasFinite,
    bKinHazard        := bKinHazard,
    bKinWarning       := bKinWarning
);

// 2. Live world health (never reads latch state); bypass flag is a fault
bBypassBlocked := bBypassRequest;
bResetOk := fbMonitor.bInputsHealthy AND
            bPropCmdFinite AND
            (NOT bBypassRequest) AND
            (NOT fbMonitor.bZoneBreach) AND
            (NOT fbMonitor.bOverspeed) AND
            (NOT bKinHazard);

// 3. Latching chain, stuck-button edge guard, and monotonic reset seq
fbEstop(
    bResetOk            := bResetOk,
    bAck                := bAck,
    bOperatorIsHuman    := bOperatorIsHuman,
    bOperatorTokenValid := bOperatorTokenValid,
    nResetSeq           := nResetSeq,
    bBornLatched        := bBornLatched
);

bStartEdge := bStart AND (NOT bPrevStart);
bPrevStart := bStart;
bHumanAuth := bOperatorIsHuman AND bOperatorTokenValid;
nStartReject := 0;
bWasLatched := fbEstop.bLatched;

// 4. State machine: 0=READY, 1=RUNNING, 2=WARNING_SLOWDOWN, 3=HALTED
IF bWasLatched THEN
    eState := cStateHaltedHuman;
ELSIF fbEstop.bResetGranted THEN
    eState := cStateReady;
END_IF;

CASE eState OF
    0: // READY (holding; waits for clean authenticated start rising edge)
        bFaultHold := FALSE;
        IF (NOT bWasLatched) AND (NOT fbEstop.bResetGranted) THEN
            IF bStartEdge THEN
                IF NOT bOperatorIsHuman THEN
                    nStartReject := cRejNonHuman;
                ELSIF NOT bOperatorTokenValid THEN
                    nStartReject := cRejInvalidToken;
                ELSIF bHumanAuth THEN
                    eState := cStateRunning;
                END_IF;
            END_IF;
        END_IF;
    1, 2: // RUNNING or WARNING_SLOWDOWN
        bFaultHold := FALSE;
        IF fbMonitor.bZoneWarning OR bKinWarning THEN
            eState := cStateWarnSlow;
        ELSE
            eState := cStateRunning;
        END_IF;
    3: // HALTED_WAIT_HUMAN
        bFaultHold := TRUE;
ELSE
    bFaultHold := TRUE;
    eState := cStateHaltedHuman;
END_CASE;

// Update warning/running transition when READY -> RUNNING just occurred
IF (eState = cStateRunning) OR (eState = cStateWarnSlow) THEN
    IF fbMonitor.bZoneWarning OR bKinWarning THEN
        eState := cStateWarnSlow;
    ELSE
        eState := cStateRunning;
    END_IF;
END_IF;

// 5. Publish outputs and single-expression AND enable with ELSE hold
bLatched := fbEstop.bLatched;
bRunPermissive := fbEstop.bRunPermissive;
bAckEdge := fbEstop.bAckEdge;
fProtectiveDistS := fbMonitor.fProtectiveDistS;
fPersonDistEff := fbMonitor.fPersonDistEff;
fSensorAge := fbMonitor.fSensorAge;
bZoneBreach := fbMonitor.bZoneBreach;
bZoneWarning := fbMonitor.bZoneWarning;
bDualChannelFault := fbMonitor.bDualChannelFault;
nLastAcceptedSeq := fbEstop.nLastAcceptedSeq;

IF fbEstop.nRejectReason <> 0 THEN
    nRejectReason := fbEstop.nRejectReason;
ELSE
    nRejectReason := nStartReject;
END_IF;

nFaultCode := 0;
IF fbMonitor.bInvalidDt THEN nFaultCode := nFaultCode + 1; END_IF;
IF fbMonitor.bLoopOverrun THEN nFaultCode := nFaultCode + 2; END_IF;
IF NOT fbMonitor.bValsFinite THEN nFaultCode := nFaultCode + 4; END_IF;
IF fbMonitor.bOutOfRange THEN nFaultCode := nFaultCode + 8; END_IF;
IF fbMonitor.bBackwards THEN nFaultCode := nFaultCode + 16; END_IF;
IF fbMonitor.bStale THEN nFaultCode := nFaultCode + 32; END_IF;
IF fbMonitor.bMissedHeartbeat THEN nFaultCode := nFaultCode + 64; END_IF;
IF fbMonitor.bDualChannelFault THEN nFaultCode := nFaultCode + 128; END_IF;
IF fbMonitor.bZoneBreach THEN nFaultCode := nFaultCode + 256; END_IF;
IF fbMonitor.bOverspeed THEN nFaultCode := nFaultCode + 512; END_IF;
IF bKinHazard THEN nFaultCode := nFaultCode + 1024; END_IF;
IF bBypassRequest THEN nFaultCode := nFaultCode + 2048; END_IF;
IF NOT bPropCmdFinite THEN nFaultCode := nFaultCode + 4096; END_IF;

bPermitFull := bRunPermissive AND (eState = cStateRunning);
bPermitSlow := bRunPermissive AND (eState = cStateWarnSlow);
bMotionEnable := bRunPermissive AND
                 ((eState = cStateRunning) OR (eState = cStateWarnSlow));

IF bPermitFull AND (NOT bFaultHold) THEN
    nMode := cModeFull;
    fSpeedScale := fbMonitor.fSafeSpeedScale;
ELSIF bPermitSlow AND (NOT bFaultHold) THEN
    nMode := cModeSlow;
    fSpeedScale := fbMonitor.fSafeSpeedScale;
ELSE
    nMode := cModeHold;
    fSpeedScale := 0.0;
END_IF;
END_PROGRAM
