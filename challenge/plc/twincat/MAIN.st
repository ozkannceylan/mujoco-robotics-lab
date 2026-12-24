(*
 * NON-SAFETY-RATED BEHAVIORAL STAND-IN MODEL (NOT FOR SAFETY USE).
 * Cyclic supervisory PLC stand-in wiring FB_SpeedAndSensorMonitor and
 * FB_ESTOP1 to mirror SafetyGate. On a real UR5e cell, TwinSAFE on the
 * EL6910 owns the safety stop and Safe Limited Speed; MAIN only observes
 * and sequences non-safety motion requests.
 *)
PROGRAM MAIN
VAR CONSTANT
    cFiniteBoundMain      : LREAL := 1.0E30;
    cManualTcpCap         : LREAL := 0.25;
    cAutoTcpMax           : LREAL := 1.50;
    cManualOverspeedTol   : LREAL := 0.01;
    cManualOverspeedTicks : DINT  := 25;
    cPlaneNormSqTol       : LREAL := 1.0E-3;
    cStandstillVelEps     : LREAL := 0.05;
END_VAR
VAR
    fbMonitor    : FB_SpeedAndSensorMonitor;
    fbEstop      : FB_ESTOP1;
    fbCommit     : FB_CommitGuard;
    (* Cold-start TRUE: a start button held high at startup never starts motion. *)
    bPrevStart   : BOOL := TRUE;
    bWasLatched  : BOOL := FALSE;
    bHumanAuth   : BOOL := FALSE;
    bPermitFull  : BOOL := FALSE;
    bPermitSlow  : BOOL := FALSE;
    bFaultHold   : BOOL := FALSE;
    nStartReject : DINT := 0;
    bResumeAfterNormalStop : BOOL := FALSE;
    nModeCount   : DINT := 0;
    nSelectedMode : DINT := 1;
    nPrevSelectedMode : DINT := 1;
    bHasPrevMode : BOOL := FALSE;
    bModeChanged : BOOL := FALSE;
    bModeChangeStop : BOOL := FALSE;
    bModeInvalid : BOOL := FALSE;
    bEnablingFault : BOOL := FALSE;
    bEstopChannelFault : BOOL := FALSE;
    bInvalidNewParam : BOOL := FALSE;
    bTcpFinite   : BOOL := FALSE;
    bPropTcpFinite : BOOL := FALSE;
    bPlaneFinite : BOOL := FALSE;
    bFsoeParamOk : BOOL := FALSE;
    fTcpSpeedEff : LREAL := 0.0;
    fPropTcpEff  : LREAL := 0.0;
    nManualOverspeedCnt : DINT := 0;
    bManualOverspeedFault : BOOL := FALSE;
    fDriftMaxEff : LREAL := 0.05;
    fStopEffMain : LREAL := 0.25;
    fUpstreamEffMain : LREAL := 0.0;
    fPlaneNormSq : LREAL := 1.0;
    fPlaneNdotV  : LREAL := 0.0;
    fPlaneApproach : LREAL := 0.0;
    fPlaneDPred  : LREAL := 10.0;
    bAtStandstill : BOOL := FALSE;
    bHasHoldPose : BOOL := FALSE;
    afHoldPose   : ARRAY[0..5] OF LREAL := [0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    nJIdx        : DINT := 0;
    fJointDrift  : LREAL := 0.0;
END_VAR

(* 1. Evaluate sensor validity, watchdogs, dual-channel, test-pulse, S, and overspeed *)
fbMonitor(
    fNowMono            := fNowMono,
    fPersonDistA        := fPersonDistA,
    fPersonDistB        := fPersonDistB,
    fPersonSpeed        := fPersonSpeed,
    fSensorStampA       := fSensorStampA,
    fSensorStampB       := fSensorStampB,
    bPacketReceived     := bPacketReceived,
    bHasSeq             := bHasSeq,
    nSeq                := nSeq,
    nMissedHeartbeats   := nMissedHeartbeats,
    afJointPos          := afJointPos,
    afJointVel          := afJointVel,
    bBiasFinite         := bBiasFinite,
    bKinHazard          := bKinHazard,
    bKinWarning         := bKinWarning,
    fStopTimeSec        := fStopTimeSec,
    fUpstreamDelaySec   := fUpstreamDelaySec,
    fEnvelopeOverrunM   := fEnvelopeOverrunM,
    fRobotApproachSpeed := fRobotApproachSpeed,
    bTestPulseEnabled   := bTestPulseEnabled,
    bTestPulseCmd       := bTestPulseCmd,
    bTestPulseEcho      := bTestPulseEcho
);

(* 1b. Evaluate Stage 3 + Stage 5 safety-function extensions *)
bInvalidNewParam := fbMonitor.bDynParamInvalid;

(* Mode selector (exactly 1 of 3 active) & 3-position enabling device *)
nModeCount := 0;
nSelectedMode := 0;
IF bModeAuto THEN
    nModeCount := nModeCount + 1;
    nSelectedMode := 1;
END_IF;
IF bModeManual THEN
    nModeCount := nModeCount + 1;
    nSelectedMode := 2;
END_IF;
IF bModeRemote THEN
    nModeCount := nModeCount + 1;
    nSelectedMode := 3;
END_IF;
bModeInvalid := (nModeCount <> 1);

bModeChanged := bHasPrevMode AND (NOT bModeInvalid) AND
                (nSelectedMode <> nPrevSelectedMode);
bModeChangeStop := bModeChanged AND bMotionEnable;
IF NOT bModeInvalid THEN
    nPrevSelectedMode := nSelectedMode;
    bHasPrevMode := TRUE;
END_IF;

IF (nEnablingPos < 0) OR (nEnablingPos > 2) THEN
    bInvalidNewParam := TRUE;
END_IF;
bEnablingFault := bModeManual AND (NOT bModeInvalid) AND (nEnablingPos <> 1);

bTcpFinite := (fTcpSpeed >= -cFiniteBoundMain) AND
              (fTcpSpeed <= cFiniteBoundMain);
IF (NOT bTcpFinite) OR (fTcpSpeed < 0.0) THEN
    bInvalidNewParam := TRUE;
    fTcpSpeedEff := 0.0;
ELSE
    fTcpSpeedEff := fTcpSpeed;
END_IF;

bPropTcpFinite := (fPropTcpSpeed >= -cFiniteBoundMain) AND
                  (fPropTcpSpeed <= cFiniteBoundMain);
IF (NOT bPropTcpFinite) OR (fPropTcpSpeed < 0.0) THEN
    bInvalidNewParam := TRUE;
    fPropTcpEff := 0.0;
ELSE
    fPropTcpEff := fPropTcpSpeed;
END_IF;

IF bModeManual AND (NOT bModeInvalid) AND
   bPropTcpFinite AND (fPropTcpEff > 0.0) AND
   (fPropTcpEff > cManualTcpCap) THEN
    fManualScale := MIN(1.0, cManualTcpCap / fPropTcpEff);
ELSE
    fManualScale := 1.0;
END_IF;

IF bModeManual AND (NOT bModeInvalid) AND bTcpFinite AND
   (fTcpSpeedEff > (cManualTcpCap + cManualOverspeedTol)) THEN
    IF nManualOverspeedCnt <= cManualOverspeedTicks THEN
        nManualOverspeedCnt := nManualOverspeedCnt + 1;
    END_IF;
ELSE
    nManualOverspeedCnt := 0;
END_IF;
bManualOverspeedFault := nManualOverspeedCnt > cManualOverspeedTicks;

(* Auto/remote mode TCP overspeed guard (strictly above nominal, below 2.0 m/s) *)
bAutoOverspeedFault := (NOT bModeManual) AND (NOT bModeInvalid) AND
                       ((bPropTcpFinite AND (fPropTcpEff > cAutoTcpMax)) OR
                        (bTcpFinite AND (fTcpSpeedEff > cAutoTcpMax)) OR
                        ((NOT fbMonitor.bDynParamInvalid) AND
                         (fRobotApproachSpeed > cAutoTcpMax)));

(* Separate stop channels: dual-channel E-stop A/B & standstill drift *)
bEstopChannelFault := (NOT bEstopChA) OR (NOT bEstopChB);

IF (fStandstillDriftMaxRad >= -cFiniteBoundMain) AND
   (fStandstillDriftMaxRad <= cFiniteBoundMain) AND
   (fStandstillDriftMaxRad >= 0.0) THEN
    fDriftMaxEff := fStandstillDriftMaxRad;
ELSE
    bInvalidNewParam := TRUE;
    fDriftMaxEff := 0.05;
END_IF;

bAtStandstill := FALSE;
IF fbMonitor.bValsFinite THEN
    bAtStandstill := TRUE;
    FOR nJIdx := 0 TO 5 DO
        IF ABS(afJointVel[nJIdx]) >= cStandstillVelEps THEN
            bAtStandstill := FALSE;
        END_IF;
    END_FOR;
END_IF;

bStandstillDriftFault := FALSE;
IF NOT bMonitorStandstill THEN
    bHasHoldPose := FALSE;
ELSIF bHasHoldPose AND fbMonitor.bValsFinite THEN
    FOR nJIdx := 0 TO 5 DO
        fJointDrift := ABS(afJointPos[nJIdx] - afHoldPose[nJIdx]);
        IF fJointDrift > fDriftMaxEff THEN
            bStandstillDriftFault := TRUE;
        END_IF;
    END_FOR;
    IF bStandstillDriftFault THEN
        bHasHoldPose := FALSE;
    END_IF;
END_IF;

(* Cartesian safety plane with stopping-distance look-ahead (safe side d > 0) *)
bPlaneFinite := (fTcpX >= -cFiniteBoundMain) AND
                (fTcpX <= cFiniteBoundMain) AND
                (fTcpY >= -cFiniteBoundMain) AND
                (fTcpY <= cFiniteBoundMain) AND
                (fTcpZ >= -cFiniteBoundMain) AND
                (fTcpZ <= cFiniteBoundMain) AND
                (fTcpVx >= -cFiniteBoundMain) AND
                (fTcpVx <= cFiniteBoundMain) AND
                (fTcpVy >= -cFiniteBoundMain) AND
                (fTcpVy <= cFiniteBoundMain) AND
                (fTcpVz >= -cFiniteBoundMain) AND
                (fTcpVz <= cFiniteBoundMain) AND
                (fPlaneNormalX >= -cFiniteBoundMain) AND
                (fPlaneNormalX <= cFiniteBoundMain) AND
                (fPlaneNormalY >= -cFiniteBoundMain) AND
                (fPlaneNormalY <= cFiniteBoundMain) AND
                (fPlaneNormalZ >= -cFiniteBoundMain) AND
                (fPlaneNormalZ <= cFiniteBoundMain) AND
                (fPlaneOffset >= -cFiniteBoundMain) AND
                (fPlaneOffset <= cFiniteBoundMain) AND
                (fPlaneMarginM >= -cFiniteBoundMain) AND
                (fPlaneMarginM <= cFiniteBoundMain);
IF NOT bPlaneFinite THEN
    bInvalidNewParam := TRUE;
END_IF;

IF bEnableSafetyPlanes AND bPlaneFinite THEN
    fPlaneNormSq := fPlaneNormalX * fPlaneNormalX +
                    fPlaneNormalY * fPlaneNormalY +
                    fPlaneNormalZ * fPlaneNormalZ;
    IF (ABS(fPlaneNormSq - 1.0) > cPlaneNormSqTol) OR
       (fPlaneMarginM < 0.0) THEN
        bInvalidNewParam := TRUE;
        bSafetyPlaneFault := FALSE;
        fPlaneSignedDistM := 0.0;
    ELSIF NOT fbMonitor.bDynParamInvalid THEN
        fStopEffMain := MAX(fStopTimeSec, 0.0);
        fUpstreamEffMain := MAX(fUpstreamDelaySec, 0.0);
        fPlaneSignedDistM := fPlaneNormalX * fTcpX +
                             fPlaneNormalY * fTcpY +
                             fPlaneNormalZ * fTcpZ -
                             fPlaneOffset;
        fPlaneNdotV := fPlaneNormalX * fTcpVx +
                       fPlaneNormalY * fTcpVy +
                       fPlaneNormalZ * fTcpVz;
        fPlaneApproach := MAX(-fPlaneNdotV, 0.0);
        fPlaneDPred := fPlaneSignedDistM -
                       fPlaneApproach * (fStopEffMain + fUpstreamEffMain);
        bSafetyPlaneFault := (fPlaneDPred <= fPlaneMarginM);
    ELSE
        bSafetyPlaneFault := FALSE;
        fPlaneSignedDistM := 0.0;
    END_IF;
ELSE
    bSafetyPlaneFault := FALSE;
    fPlaneSignedDistM := 10.0;
END_IF;

(* FSoE-style link supervision *)
bFsoeParamOk := (fFsoeWatchdogAge >= -cFiniteBoundMain) AND
                (fFsoeWatchdogAge <= cFiniteBoundMain) AND
                (fFsoeWatchdogMax >= -cFiniteBoundMain) AND
                (fFsoeWatchdogMax <= cFiniteBoundMain) AND
                (fFsoeWatchdogAge >= 0.0) AND
                (fFsoeWatchdogMax > 0.0);
IF NOT bFsoeParamOk THEN
    bInvalidNewParam := TRUE;
    bFsoeFault := (NOT bFsoeConnOk) OR (nFsoeComErr <> 0);
ELSE
    bFsoeFault := (NOT bFsoeConnOk) OR
                  (nFsoeComErr <> 0) OR
                  (fFsoeWatchdogAge > fFsoeWatchdogMax);
END_IF;

fbCommit(
    bEnable := bLabEnable, bCommitReq := bCommitReq,
    nCommitReqId := nCommitReqId, nCommitOutcome := nCommitOutcome,
    nResumeCommitId := nResumeCommitId, bResumeUncertain := bResumeUncertain,
    nBoundPoseEpoch := nBoundPoseEpoch, nSeenPoseEpoch := nSeenPoseEpoch,
    fPoseShiftM := fPoseShiftM, fPoseAgeSec := fPoseAgeSec,
    fTipX := fTcpX, fTipY := fTcpY, fAuthX := fAuthX, fAuthY := fAuthY,
    fTipZ := fTcpZ, fAuthZ := fAuthZ,
    bLiqPulseCmd := bLiqPulseCmd, bLiqPulseEcho := bLiqPulseEcho,
    bPrevMotionEnable := bMotionEnable,
    nLastIdIn := nLastCommitId, bOpenIn := bCommitOpen
);
nLastCommitId := fbCommit.nLastId;
bCommitOpen := fbCommit.bOpen;
IF fbCommit.bUncertainTrip THEN
    bCommitUncertain := TRUE;
END_IF;
IF fbCommit.bParamInvalid THEN
    bInvalidNewParam := TRUE;
END_IF;

(* 2. Live world health (never reads latch state); bypass flag is a fault *)
bBypassBlocked := bBypassRequest;
bResetOk := fbMonitor.bInputsHealthy AND
            bPropCmdFinite AND
            (NOT bBypassRequest) AND
            (NOT fbMonitor.bZoneBreach) AND
            (NOT fbMonitor.bOverspeed) AND
            (NOT bKinHazard) AND
            (NOT bEstopChannelFault) AND
            (NOT bProtectiveStop) AND
            (NOT bModeInvalid) AND
            (NOT bEnablingFault) AND
            (NOT bStandstillDriftFault) AND
            (NOT bSafetyPlaneFault) AND
            (NOT bFsoeFault) AND
            (NOT bInvalidNewParam) AND
            (NOT bManualOverspeedFault) AND
            (NOT bAutoOverspeedFault) AND
            (NOT fbCommit.bReplayFault) AND
            (NOT fbCommit.bUncertainTrip) AND
            (NOT fbCommit.bPoseFault) AND
            (NOT fbCommit.bTargetFault) AND
            (NOT fbCommit.bLiqPulseFault);

(* 3. Latching chain, stuck-button edge guard, AI reset isolation, intent bind *)
fbEstop(
    bResetOk            := bResetOk,
    bAck                := bAck,
    bOperatorIsHuman    := bOperatorIsHuman,
    bOperatorTokenValid := bOperatorTokenValid,
    nResetSeq           := nResetSeq,
    bBornLatched        := bBornLatched,
    bAiResetRequest     := bAiResetRequest,
    bRequireIntentBind  := bRequireIntentBind,
    nPendingIntentId    := nPendingIntentId,
    nAckIntentId        := nAckIntentId,
    bNeedDisposition    := bCommitUncertain,
    nHumanDisposition   := nHumanDisposition
);
IF fbEstop.bResetGranted THEN
    bCommitUncertain := FALSE;
END_IF;

bStartEdge := bStart AND (NOT bPrevStart);
bPrevStart := bStart;
bHumanAuth := bOperatorIsHuman AND bOperatorTokenValid;
nStartReject := 0;
bWasLatched := fbEstop.bLatched;

(* 4. State machine: 0=READY, 1=RUNNING, 2=WARNING_SLOWDOWN, 3=HALTED *)
IF bWasLatched THEN
    eState := cStateHaltedHuman;
    bResumeAfterNormalStop := FALSE;
ELSIF fbEstop.bResetGranted THEN
    eState := cStateReady;
    bResumeAfterNormalStop := FALSE;
ELSIF bModeChangeStop THEN
    eState := cStateReady;
    bResumeAfterNormalStop := FALSE;
ELSIF bNormalStop THEN
    IF (eState = cStateRunning) OR (eState = cStateWarnSlow) THEN
        bResumeAfterNormalStop := TRUE;
    END_IF;
    eState := cStateReady;
    IF bModeChanged THEN
        bResumeAfterNormalStop := FALSE;
    END_IF;
ELSIF bResumeAfterNormalStop THEN
    IF bModeChanged THEN
        bResumeAfterNormalStop := FALSE;
        eState := cStateReady;
    ELSE
        eState := cStateRunning;
        bResumeAfterNormalStop := FALSE;
    END_IF;
END_IF;

CASE eState OF
    0: (* READY (holding; waits for clean authenticated start rising edge) *)
        bFaultHold := FALSE;
        IF (NOT bWasLatched) AND (NOT fbEstop.bResetGranted) AND
           (NOT bNormalStop) AND (NOT bModeChangeStop) AND
           (NOT bAiResetRequest) THEN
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
    1, 2: (* RUNNING or WARNING_SLOWDOWN *)
        bFaultHold := FALSE;
        IF fbMonitor.bZoneWarning OR bKinWarning THEN
            eState := cStateWarnSlow;
        ELSE
            eState := cStateRunning;
        END_IF;
    3: (* HALTED_WAIT_HUMAN *)
        bFaultHold := TRUE;
ELSE
    bFaultHold := TRUE;
    eState := cStateHaltedHuman;
END_CASE;

(* Update warning/running transition when READY -> RUNNING just occurred *)
IF (eState = cStateRunning) OR (eState = cStateWarnSlow) THEN
    IF fbMonitor.bZoneWarning OR bKinWarning THEN
        eState := cStateWarnSlow;
    ELSE
        eState := cStateRunning;
    END_IF;
END_IF;

(* 5. Publish outputs and single-expression AND enable with ELSE hold *)
bLatched := fbEstop.bLatched;
bRunPermissive := fbEstop.bRunPermissive;
bAckEdge := fbEstop.bAckEdge;
fProtectiveDistS := fbMonitor.fProtectiveDistS;
fDynamicStopDistM := fbMonitor.fDynamicStopDistM;
fDynamicWarnDistM := fbMonitor.fDynamicWarnDistM;
fPersonDistEff := fbMonitor.fPersonDistEff;
fSensorAge := fbMonitor.fSensorAge;
bZoneBreach := fbMonitor.bZoneBreach;
bZoneWarning := fbMonitor.bZoneWarning;
bDualChannelFault := fbMonitor.bDualChannelFault;
bTestPulseFault := fbMonitor.bTestPulseFault;
nLastAcceptedSeq := fbEstop.nLastAcceptedSeq;
bAiResetBlocked := fbEstop.bAiResetBlocked;
nAiResetRejectCount := fbEstop.nAiResetRejectCount;
nLastAcceptedIntentId := fbEstop.nLastAcceptedIntentId;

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
IF bEstopChannelFault THEN nFaultCode := nFaultCode + 8192; END_IF;
IF bProtectiveStop THEN nFaultCode := nFaultCode + 16384; END_IF;
IF bModeInvalid THEN nFaultCode := nFaultCode + 32768; END_IF;
IF bEnablingFault THEN nFaultCode := nFaultCode + 65536; END_IF;
IF bStandstillDriftFault THEN nFaultCode := nFaultCode + 131072; END_IF;
IF bSafetyPlaneFault THEN nFaultCode := nFaultCode + 262144; END_IF;
IF bFsoeFault THEN nFaultCode := nFaultCode + 524288; END_IF;
IF bInvalidNewParam THEN nFaultCode := nFaultCode + 1048576; END_IF;
IF bManualOverspeedFault THEN nFaultCode := nFaultCode + 2097152; END_IF;
IF fbMonitor.bTestPulseFault THEN nFaultCode := nFaultCode + 4194304; END_IF;
IF bAutoOverspeedFault THEN nFaultCode := nFaultCode + 8388608; END_IF;
IF fbCommit.bReplayFault THEN nFaultCode := nFaultCode + 16777216; END_IF;
IF bCommitUncertain THEN nFaultCode := nFaultCode + 33554432; END_IF;
IF fbCommit.bPoseFault THEN nFaultCode := nFaultCode + 67108864; END_IF;
IF fbCommit.bTargetFault THEN nFaultCode := nFaultCode + 134217728; END_IF;
IF fbCommit.bLiqPulseFault THEN nFaultCode := nFaultCode + 268435456; END_IF;

bPermitFull := bRunPermissive AND (eState = cStateRunning);
bPermitSlow := bRunPermissive AND (eState = cStateWarnSlow);
bMotionEnable := bRunPermissive AND
                 ((eState = cStateRunning) OR (eState = cStateWarnSlow));

(* Burn the commit ID before the permit is published. *)
bCommitPermit := fbCommit.bCandidate AND bMotionEnable;
IF bCommitPermit THEN
    nLastCommitId := nCommitReqId;
    bCommitOpen := TRUE;
END_IF;

IF bPermitFull AND (NOT bFaultHold) THEN
    nMode := cModeFull;
    fSpeedScale := fbMonitor.fSafeSpeedScale * fManualScale;
ELSIF bPermitSlow AND (NOT bFaultHold) THEN
    nMode := cModeSlow;
    fSpeedScale := fbMonitor.fSafeSpeedScale * fManualScale;
ELSE
    nMode := cModeHold;
    fSpeedScale := 0.0;
END_IF;

IF fbEstop.bResetGranted THEN
    bHasHoldPose := FALSE;
END_IF;

IF (NOT bMonitorStandstill) OR bMotionEnable THEN
    bHasHoldPose := FALSE;
ELSIF (NOT bHasHoldPose) AND (NOT bLatched) AND
      fbMonitor.bValsFinite AND bAtStandstill THEN
    FOR nJIdx := 0 TO 5 DO
        afHoldPose[nJIdx] := afJointPos[nJIdx];
    END_FOR;
    bHasHoldPose := TRUE;
END_IF;
END_PROGRAM
