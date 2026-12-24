(*
 * NON-SAFETY-RATED BEHAVIORAL STAND-IN MODEL (NOT FOR SAFETY USE).
 * Mirrors SafetyGate sensor validation, watchdog, dual-channel check,
 * protective separation distance S, warning scale (0.35), and joint
 * velocity overspeed check. Uncertified demo FBs modeled after TwinSAFE
 * concepts (FB MON, FB COMPARE, FB LIMIT, FB SPEED); no certification claim.
 *)
FUNCTION_BLOCK FB_SpeedAndSensorMonitor
VAR_INPUT
    fNowMono          : LREAL;                  (* s, monotonic clock *)
    fPersonDistA      : LREAL;                  (* m, channel A distance *)
    fPersonDistB      : LREAL;                  (* m, channel B distance *)
    fPersonSpeed      : LREAL;                  (* m/s, person speed *)
    fSensorStampA     : LREAL;                  (* s, channel A stamp *)
    fSensorStampB     : LREAL;                  (* s, channel B stamp *)
    bPacketReceived   : BOOL;                   (* perception packet rx *)
    bHasSeq           : BOOL;                   (* TRUE if seq provided *)
    nSeq              : DINT;                   (* perception sequence *)
    nMissedHeartbeats : DINT;                   (* drive-bus missed beats *)
    afJointPos        : ARRAY[0..5] OF LREAL;   (* rad, measured joints *)
    afJointVel        : ARRAY[0..5] OF LREAL;   (* rad/s, measured vel *)
    bBiasFinite       : BOOL;                   (* bias vector finite *)
    bKinHazard        : BOOL;                   (* Python kinematics fault *)
    bKinWarning       : BOOL;                   (* Python kinematics warn *)
    fStopTimeSec      : LREAL;                  (* s, UR5e stopping time *)
    fUpstreamDelaySec : LREAL;                  (* s, extra upstream delay *)
    fEnvelopeOverrunM : LREAL;                  (* m, envelope overrun allow *)
    fRobotApproachSpeed : LREAL;                (* m/s, TCP approach speed *)
    bTestPulseEnabled : BOOL;                   (* TRUE = test-pulse check on *)
    bTestPulseCmd     : BOOL;                   (* challenge state to sensor *)
    bTestPulseEcho    : BOOL;                   (* echo state from sensor *)
END_VAR
VAR_OUTPUT
    bInputsHealthy    : BOOL;                   (* all input/watchdog OK *)
    bZoneBreach       : BOOL;                   (* person_dist <= S *)
    bZoneWarning      : BOOL;                   (* S < dist <= S + 0.50 *)
    bOverspeed        : BOOL;                   (* |qd| > 1.10 * limit *)
    bDualChannelFault : BOOL;                   (* channel A/B mismatch *)
    bTestPulseFault   : BOOL;                   (* test-pulse echo mismatch *)
    bInvalidDt        : BOOL;                   (* non-finite/non-mono t *)
    bLoopOverrun      : BOOL;                   (* dt > 0.01 s *)
    bValsFinite       : BOOL;                   (* no NaN/Inf in sensors *)
    bOutOfRange       : BOOL;                   (* sensor out of range *)
    bBackwards        : BOOL;                   (* stamp or seq went back *)
    bStale            : BOOL;                   (* sensor_age > 0.04 s *)
    bMissedHeartbeat  : BOOL;                   (* missed_heartbeats >= 2 *)
    fProtectiveDistS  : LREAL;                  (* m, computed S *)
    fPersonDistEff    : LREAL;                  (* m, conservative dist *)
    fSensorAge        : LREAL;                  (* s, age since rx *)
    fSafeSpeedScale   : LREAL;                  (* 0.0, 0.35, or 1.0 *)
    fDynamicStopDistM : LREAL;                  (* m, dynamic SSM Sp *)
    fDynamicWarnDistM : LREAL;                  (* m, dynamic Sp + 0.50 *)
    bDynParamInvalid  : BOOL;                   (* non-finite dyn SSM param *)
END_VAR
VAR CONSTANT
    cDtNominal        : LREAL := 0.002;         (* s, 500 Hz nominal step *)
    cMaxLoopDt        : LREAL := 0.01;          (* s, loop deadline *)
    cMaxSensorAge     : LREAL := 0.04;          (* s, watchdog limit *)
    cMaxMissedHb      : DINT  := 2;             (* count, drive-bus limit *)
    cVPersonMin       : LREAL := 1.6;           (* m/s, ISO 13855 floor *)
    cTDetect          : LREAL := 0.05;          (* s, worst detection age *)
    cTStop            : LREAL := 0.25;          (* s, assumed stop time *)
    cCIntrusion       : LREAL := 0.10;          (* m, reach allowance *)
    cZRobot           : LREAL := 0.15;          (* m, uncertainty allow *)
    cWarnBand         : LREAL := 0.50;          (* m, slowdown band *)
    cWarnVelScale     : LREAL := 0.35;          (* scale inside warn band *)
    cPersonDistMax    : LREAL := 50.0;          (* m, plausible max *)
    cPersonSpeedMax   : LREAL := 10.0;          (* m/s, plausible max *)
    cJointPosMax      : LREAL := 10.0;          (* rad, plausible max *)
    cJointVelMax      : LREAL := 50.0;          (* rad/s, plausible max *)
    cOverspeedFactor  : LREAL := 1.10;          (* overspeed multiplier *)
    cMaxDistDiscrep   : LREAL := 0.15;          (* m, dual-channel tol *)
    cMaxStampDiscrep  : LREAL := 0.02;          (* s, dual-channel tol *)
    cFiniteBound      : LREAL := 1.0E30;        (* finiteness ceiling *)
    cNoRxAge          : LREAL := 1.0E9;         (* s, age before first rx *)
    cKHigh            : LREAL := 2.0;           (* m/s, orthogonal S<=0.5m *)
    cSThresh          : LREAL := 0.500;         (* m, ISO 13855 K threshold *)
END_VAR
VAR
    bHasPrevNow       : BOOL  := FALSE;
    fPrevNowMono      : LREAL := 0.0;
    bHasLastRx        : BOOL  := FALSE;
    fLastSensorRxMono : LREAL := 0.0;
    bHasPrevStamp     : BOOL  := FALSE;
    fPrevSensorStamp  : LREAL := 0.0;
    bHasPrevSeq       : BOOL  := FALSE;
    nPrevSeq          : DINT  := 0;
    bHasLastPerson    : BOOL  := FALSE;
    fLastPersonDist   : LREAL := 0.0;
    fLastPersonSpeed  : LREAL := 1.6;
    afVelLimits       : ARRAY[0..5] OF LREAL := [3.14, 3.14, 3.14,
                                                 6.28, 6.28, 6.28];
    nIdx              : DINT  := 0;
    fDt               : LREAL := 0.002;
    bNowFinite        : BOOL  := FALSE;
    bDtValid          : BOOL  := FALSE;
    bJointsFinite     : BOOL  := FALSE;
    bJointsRangeOk    : BOOL  := FALSE;
    bJointsValid      : BOOL  := FALSE;
    bDistAFinite      : BOOL  := FALSE;
    bDistBFinite      : BOOL  := FALSE;
    bSpeedFinite      : BOOL  := FALSE;
    bStampAFinite     : BOOL  := FALSE;
    bStampBFinite     : BOOL  := FALSE;
    bPersonFinite     : BOOL  := FALSE;
    bPersonRangeOk    : BOOL  := FALSE;
    bPersonValid      : BOOL  := FALSE;
    bDistDiscrep      : BOOL  := FALSE;
    bStampDiscrep     : BOOL  := FALSE;
    bStampBack        : BOOL  := FALSE;
    bStampRep         : BOOL  := FALSE;
    bSeqBack          : BOOL  := FALSE;
    bSeqRep           : BOOL  := FALSE;
    bRepeated         : BOOL  := FALSE;
    fDistRaw          : LREAL := 0.0;
    fEffDist          : LREAL := 0.0;
    fEffSpeed         : LREAL := 1.6;
    fVPersonEff       : LREAL := 1.6;
    fStopEff          : LREAL := 0.25;
    fUpstreamEff      : LREAL := 0.0;
    fOverrunEff       : LREAL := 0.0;
    fRobotEff         : LREAL := 0.0;
    fDynTime          : LREAL := 0.30;
    fDynRobotPart     : LREAL := 0.0;
    fKHighEff         : LREAL := 2.0;
END_VAR

(* 1. Monotonic clock and loop deadline validation *)
fDt := cDtNominal;
bNowFinite := (fNowMono >= -cFiniteBound) AND (fNowMono <= cFiniteBound);
bDtValid := bNowFinite;
IF bDtValid AND bHasPrevNow THEN
    bDtValid := fNowMono > fPrevNowMono;
    IF bDtValid THEN
        fDt := fNowMono - fPrevNowMono;
    END_IF;
END_IF;
bInvalidDt := NOT bDtValid;
bLoopOverrun := fDt > cMaxLoopDt;
IF bLoopOverrun THEN
    fDt := cDtNominal;
END_IF;
IF bDtValid THEN
    fPrevNowMono := fNowMono;
    bHasPrevNow := TRUE;
END_IF;

(* 2. Sensor finiteness and plausibility range checks (no float equality) *)
bJointsFinite := TRUE;
bJointsRangeOk := TRUE;
FOR nIdx := 0 TO 5 DO
    IF NOT ((afJointPos[nIdx] >= -cFiniteBound) AND
            (afJointPos[nIdx] <= cFiniteBound)) THEN
        bJointsFinite := FALSE;
    ELSIF ABS(afJointPos[nIdx]) > cJointPosMax THEN
        bJointsRangeOk := FALSE;
    END_IF;
    IF NOT ((afJointVel[nIdx] >= -cFiniteBound) AND
            (afJointVel[nIdx] <= cFiniteBound)) THEN
        bJointsFinite := FALSE;
    ELSIF ABS(afJointVel[nIdx]) > cJointVelMax THEN
        bJointsRangeOk := FALSE;
    END_IF;
END_FOR;
bJointsValid := bJointsFinite AND bJointsRangeOk;

bDistAFinite := (fPersonDistA >= -cFiniteBound) AND
                (fPersonDistA <= cFiniteBound);
bDistBFinite := (fPersonDistB >= -cFiniteBound) AND
                (fPersonDistB <= cFiniteBound);
bSpeedFinite := (fPersonSpeed >= -cFiniteBound) AND
                (fPersonSpeed <= cFiniteBound);
bStampAFinite := (fSensorStampA >= -cFiniteBound) AND
                 (fSensorStampA <= cFiniteBound);
bStampBFinite := (fSensorStampB >= -cFiniteBound) AND
                 (fSensorStampB <= cFiniteBound);

bPersonFinite := bDistAFinite AND bDistBFinite AND bSpeedFinite AND
                 bStampAFinite AND bStampBFinite;
bValsFinite := bJointsFinite AND bPersonFinite AND bBiasFinite;

bPersonRangeOk := bPersonFinite AND
                  (fPersonDistA >= 0.0) AND
                  (fPersonDistA <= cPersonDistMax) AND
                  (fPersonDistB >= 0.0) AND
                  (fPersonDistB <= cPersonDistMax) AND
                  (fPersonSpeed >= 0.0) AND
                  (fPersonSpeed <= cPersonSpeedMax);
bPersonValid := bPersonFinite AND bPersonRangeOk;

bOutOfRange := (bJointsFinite AND (NOT bJointsRangeOk)) OR
               (bPersonFinite AND (NOT bPersonRangeOk));

(* 3. Dual-channel discrepancy and test-pulse liveness checks.
   Note: bTestPulseFault is a single-scan static equality check; the host or
   safety controller must periodically toggle bTestPulseCmd to detect an echo
   stuck at a constant matching level. *)
bDistDiscrep := bDistAFinite AND bDistBFinite AND
                (ABS(fPersonDistA - fPersonDistB) > cMaxDistDiscrep);
bStampDiscrep := bStampAFinite AND bStampBFinite AND
                 (ABS(fSensorStampA - fSensorStampB) > cMaxStampDiscrep);
bDualChannelFault := bDistDiscrep OR bStampDiscrep;
bTestPulseFault := bTestPulseEnabled AND (bTestPulseEcho <> bTestPulseCmd);

fDistRaw := MIN(fPersonDistA, fPersonDistB);

(* 4. Backwards, frozen (repeated) packet, and staleness watchdog *)
bStampBack := bHasPrevStamp AND (fSensorStampA < fPrevSensorStamp);
bStampRep := bHasPrevStamp AND
             (fSensorStampA <= fPrevSensorStamp) AND
             (fSensorStampA >= fPrevSensorStamp);
bSeqBack := bHasSeq AND bHasPrevSeq AND (nSeq < nPrevSeq);
bSeqRep := bHasSeq AND bHasPrevSeq AND (nSeq = nPrevSeq);

bBackwards := bPacketReceived AND bPersonFinite AND
              (bStampBack OR bSeqBack);
bRepeated := bStampRep OR bSeqRep;

IF bDtValid AND bPacketReceived AND bPersonValid AND
   (NOT bBackwards) AND (NOT bRepeated) AND
   (NOT bDualChannelFault) AND (NOT bTestPulseFault) THEN
    fLastSensorRxMono := fNowMono;
    bHasLastRx := TRUE;
    fPrevSensorStamp := fSensorStampA;
    bHasPrevStamp := TRUE;
    IF bHasSeq THEN
        nPrevSeq := nSeq;
        bHasPrevSeq := TRUE;
    END_IF;
    fLastPersonDist := fDistRaw;
    fLastPersonSpeed := fPersonSpeed;
    bHasLastPerson := TRUE;
END_IF;

IF (NOT bDtValid) OR (NOT bHasLastRx) THEN
    fSensorAge := cNoRxAge;
ELSE
    fSensorAge := fNowMono - fLastSensorRxMono;
    IF fSensorAge < 0.0 THEN
        fSensorAge := 0.0;
    END_IF;
END_IF;
bStale := fSensorAge > cMaxSensorAge;
bMissedHeartbeat := nMissedHeartbeats >= cMaxMissedHb;

bInputsHealthy := bDtValid AND (NOT bLoopOverrun) AND bValsFinite AND
                  bJointsValid AND bPersonValid AND (NOT bBackwards) AND
                  (NOT bStale) AND (NOT bMissedHeartbeat) AND
                  (NOT bDualChannelFault) AND (NOT bTestPulseFault);

(* 5. Conservative separation and ISO 13855 protective distance S *)
IF bHasLastPerson THEN
    fEffDist := fLastPersonDist;
    fEffSpeed := fLastPersonSpeed;
ELSE
    fEffDist := 0.0;
    fEffSpeed := cVPersonMin;
END_IF;
IF bPersonValid THEN
    IF fDistRaw < fEffDist THEN
        fEffDist := fDistRaw;
    END_IF;
    IF fPersonSpeed > fEffSpeed THEN
        fEffSpeed := fPersonSpeed;
    END_IF;
END_IF;
fPersonDistEff := fEffDist;

IF fEffSpeed < cVPersonMin THEN
    fVPersonEff := cVPersonMin;
ELSE
    fVPersonEff := fEffSpeed;
END_IF;

fProtectiveDistS := fVPersonEff * (cTDetect + cTStop) +
                    cCIntrusion + cZRobot;

(* Dynamic SSM formula (illustrative until physical stopping tests):
   Sp = K * (t_detect + t_stop + t_upstream)
        + max(v_robot, 0) * t_stop + C + Z + overrun
   where K = fPersonSpeed floored at 1.6 m/s; if Sp <= 0.500 m, recompute
   with K = max(K, 2.0) (ISO 13855:2024 orthogonal approach rule). *)
bDynParamInvalid := NOT (
    (fStopTimeSec >= -cFiniteBound) AND
    (fStopTimeSec <= cFiniteBound) AND
    (fUpstreamDelaySec >= -cFiniteBound) AND
    (fUpstreamDelaySec <= cFiniteBound) AND
    (fEnvelopeOverrunM >= -cFiniteBound) AND
    (fEnvelopeOverrunM <= cFiniteBound) AND
    (fRobotApproachSpeed >= -cFiniteBound) AND
    (fRobotApproachSpeed <= cFiniteBound)
);

IF NOT bDynParamInvalid THEN
    fStopEff := MAX(fStopTimeSec, 0.0);
    fUpstreamEff := MAX(fUpstreamDelaySec, 0.0);
    fOverrunEff := MAX(fEnvelopeOverrunM, 0.0);
    fRobotEff := MAX(fRobotApproachSpeed, 0.0);
ELSE
    fStopEff := cTStop;
    fUpstreamEff := 0.0;
    fOverrunEff := 0.0;
    fRobotEff := 0.0;
END_IF;

fDynTime := cTDetect + fStopEff + fUpstreamEff;
fDynRobotPart := fRobotEff * fStopEff;
fDynamicStopDistM := fVPersonEff * fDynTime +
                     fDynRobotPart +
                     cCIntrusion + cZRobot + fOverrunEff;
IF fDynamicStopDistM <= cSThresh THEN
    fKHighEff := MAX(fVPersonEff, cKHigh);
    fDynamicStopDistM := fKHighEff * fDynTime +
                         fDynRobotPart +
                         cCIntrusion + cZRobot + fOverrunEff;
END_IF;
fDynamicWarnDistM := fDynamicStopDistM + cWarnBand;

bZoneBreach := NOT (fEffDist > fDynamicStopDistM);
bZoneWarning := (NOT bZoneBreach) AND
                (fEffDist <= fDynamicWarnDistM);

(* 6. Joint velocity overspeed check *)
bOverspeed := FALSE;
IF bJointsValid THEN
    FOR nIdx := 0 TO 5 DO
        IF ABS(afJointVel[nIdx]) >
           (cOverspeedFactor * afVelLimits[nIdx]) THEN
            bOverspeed := TRUE;
        END_IF;
    END_FOR;
END_IF;

(* 7. Warning speed scale derived strictly inside this block *)
IF (NOT bInputsHealthy) OR bDynParamInvalid OR
   bZoneBreach OR bOverspeed OR bKinHazard THEN
    fSafeSpeedScale := 0.0;
ELSIF bZoneWarning OR bKinWarning THEN
    fSafeSpeedScale := cWarnVelScale;
ELSE
    fSafeSpeedScale := 1.0;
END_IF;
END_FUNCTION_BLOCK
