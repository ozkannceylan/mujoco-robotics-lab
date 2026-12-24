(*
 * NON-SAFETY-RATED BEHAVIORAL STAND-IN MODEL (NOT FOR SAFETY USE).
 * Checks one irreversible liquid commit: order, plate pose, tip target and
 * liquid-sensor liveness. No PL, Category, SIL, or PFH claim is made.
 *)
FUNCTION_BLOCK FB_CommitGuard
VAR CONSTANT
    cBound         : LREAL := 1.0E30;
    cPoseShiftMaxM : LREAL := 0.002;
    cPoseAgeMaxSec : LREAL := 10.0;
    cTipErrMaxM    : LREAL := 0.0015;
    cTipZErrMaxM   : LREAL := 0.003;
END_VAR
VAR_INPUT
    bEnable         : BOOL;
    bCommitReq      : BOOL;
    nCommitReqId    : DINT;
    nCommitOutcome  : DINT;
    nResumeCommitId : DINT;
    bResumeUncertain : BOOL;
    nBoundPoseEpoch : DINT;
    nSeenPoseEpoch  : DINT;
    fPoseShiftM     : LREAL;
    fPoseAgeSec     : LREAL;
    fTipX           : LREAL;
    fTipY           : LREAL;
    fAuthX          : LREAL;
    fAuthY          : LREAL;
    fTipZ           : LREAL;
    fAuthZ          : LREAL;
    bLiqPulseCmd    : BOOL;
    bLiqPulseEcho   : BOOL;
    bPrevMotionEnable : BOOL;
    nLastIdIn       : DINT;
    bOpenIn         : BOOL;
END_VAR
VAR_OUTPUT
    bCandidate      : BOOL;
    bReplayFault    : BOOL;
    bUncertainTrip  : BOOL;
    bPoseFault      : BOOL;
    bTargetFault    : BOOL;
    bLiqPulseFault  : BOOL;
    bParamInvalid   : BOOL;
    nLastId         : DINT;
    bOpen           : BOOL;
END_VAR
VAR
    bInitialized    : BOOL := FALSE;
    bPrevReq        : BOOL := TRUE;
    bSeenHigh       : BOOL := FALSE;
    bSeenLow        : BOOL := FALSE;
    bFinite         : BOOL := FALSE;
    bReqEdge        : BOOL := FALSE;
    fDx             : LREAL := 0.0;
    fDy             : LREAL := 0.0;
END_VAR

nLastId := nLastIdIn;
bOpen := bOpenIn;
bCandidate := FALSE;
bReplayFault := FALSE;
bUncertainTrip := FALSE;
bPoseFault := FALSE;
bTargetFault := FALSE;
bLiqPulseFault := FALSE;
bParamInvalid := FALSE;

IF bEnable THEN
    IF NOT bInitialized THEN
        nLastId := MAX(nResumeCommitId, 0);
        bUncertainTrip := bResumeUncertain;
        bInitialized := TRUE;
    END_IF;

    bFinite := (fPoseShiftM >= 0.0) AND (fPoseShiftM <= cBound) AND
               (fPoseAgeSec >= 0.0) AND (fPoseAgeSec <= cBound) AND
               (fTipX >= -cBound) AND (fTipX <= cBound) AND
               (fTipY >= -cBound) AND (fTipY <= cBound) AND
               (fAuthX >= -cBound) AND (fAuthX <= cBound) AND
               (fAuthY >= -cBound) AND (fAuthY <= cBound) AND
               (fTipZ >= -cBound) AND (fTipZ <= cBound) AND
               (fAuthZ >= -cBound) AND (fAuthZ <= cBound);
    bParamInvalid := (NOT bFinite) OR (nCommitOutcome < 0) OR (nCommitOutcome > 2);

    bLiqPulseFault := (bLiqPulseCmd <> bLiqPulseEcho);
    IF bLiqPulseFault THEN
        bSeenHigh := FALSE;
        bSeenLow := FALSE;
    ELSIF bLiqPulseEcho THEN
        bSeenHigh := TRUE;
    ELSE
        bSeenLow := TRUE;
    END_IF;

    IF bFinite THEN
        bPoseFault := (fPoseShiftM > cPoseShiftMaxM);
    END_IF;

    (* An open commit that loses motion permission has an unknown outcome. *)
    IF bOpen THEN
        IF (nCommitOutcome = 2) OR (NOT bPrevMotionEnable) THEN
            bUncertainTrip := TRUE;
            bOpen := FALSE;
        ELSIF nCommitOutcome = 1 THEN
            bOpen := FALSE;
        END_IF;
    END_IF;

    bReqEdge := bCommitReq AND (NOT bPrevReq);
    IF bReqEdge THEN
        IF bOpen OR (nCommitReqId <> nLastId + 1) THEN
            bReplayFault := TRUE;
        END_IF;
        IF bFinite THEN
            fDx := fTipX - fAuthX;
            fDy := fTipY - fAuthY;
            bTargetFault := ((fDx * fDx + fDy * fDy) > (cTipErrMaxM * cTipErrMaxM)) OR
                            (ABS(fTipZ - fAuthZ) > cTipZErrMaxM);
            IF (nSeenPoseEpoch <= 0) OR (nBoundPoseEpoch <> nSeenPoseEpoch) OR
               (fPoseAgeSec > cPoseAgeMaxSec) THEN
                bPoseFault := TRUE;
            END_IF;
        END_IF;
        IF NOT (bSeenHigh AND bSeenLow) THEN
            bLiqPulseFault := TRUE;
        END_IF;
        bCandidate := bFinite AND (NOT bParamInvalid) AND (NOT bReplayFault) AND
                      (NOT bTargetFault) AND (NOT bPoseFault) AND
                      (NOT bLiqPulseFault) AND (NOT bUncertainTrip);
        bSeenHigh := FALSE;
        bSeenLow := FALSE;
    END_IF;
    bPrevReq := bCommitReq;
END_IF;
END_FUNCTION_BLOCK
