(*
 * NON-SAFETY-RATED BEHAVIORAL STAND-IN MODEL (NOT FOR SAFETY USE).
 * On a real UR5e cell, TwinSAFE on the EL6910 owns every safety decision;
 * the standard PLC only observes and reacts.
 * No PL, Category, SIL, or PFH claim is made for this file.
 *)

(* TwinCAT hint: {attribute 'qualified_only'} omitted so plain IEC 61131-3
   compilers resolve GVL_IO tags cleanly across files without VAR_EXTERNAL
   inside FBs. ADS bridge maps these tags under GVL_IO.<tagName>. *)
VAR_GLOBAL CONSTANT
    cStateReady        : DINT := 0;
    cStateRunning      : DINT := 1;
    cStateWarnSlow     : DINT := 2;
    cStateHaltedHuman  : DINT := 3;

    cModeHold          : DINT := 0;
    cModeSlow          : DINT := 1;
    cModeFull          : DINT := 2;

    cRejNone             : DINT := 0;
    cRejNonHuman         : DINT := 1;
    cRejInvalidToken     : DINT := 2;
    cRejHazardActive     : DINT := 3;
    cRejStuckAck         : DINT := 4;
    cRejReplayOrNoSeq    : DINT := 5;
    cRejAiResetForbidden : DINT := 6;
    cRejIntentMismatch   : DINT := 7;
    cRejNoDisposition    : DINT := 8;
END_VAR

VAR_GLOBAL
    (* ---- Inputs written cyclically before MAIN scan ---- *)
    fNowMono            : LREAL := 0.0;      (* s, monotonic clock *)
    bBornLatched        : BOOL  := FALSE;    (* TRUE = safe power-up latch *)

    fPersonDistA        : LREAL := 2.5;      (* m, channel A separation *)
    fPersonDistB        : LREAL := 2.5;      (* m, channel B separation *)
    fPersonSpeed        : LREAL := 1.6;      (* m/s, approaching speed *)
    fSensorStampA       : LREAL := 0.0;      (* s, channel A packet stamp *)
    fSensorStampB       : LREAL := 0.0;      (* s, channel B packet stamp *)
    bPacketReceived     : BOOL  := TRUE;     (* packet arrived this scan *)
    bHasSeq             : BOOL  := TRUE;     (* TRUE when seq valid *)
    nSeq                : DINT  := 0;        (* perception packet seq *)
    nMissedHeartbeats   : DINT  := 0;        (* drive-bus missed beats *)

    afJointPos          : ARRAY[0..5] OF LREAL := [0.0, 0.0, 0.0,
                                                   0.0, 0.0, 0.0]; (* rad *)
    afJointVel          : ARRAY[0..5] OF LREAL := [0.0, 0.0, 0.0,
                                                   0.0, 0.0, 0.0]; (* rad/s *)
    bBiasFinite         : BOOL  := TRUE;     (* gravity bias vector finite *)
    bPropCmdFinite      : BOOL  := TRUE;     (* proposed cmd finite *)

    (* MuJoCo/Pinocchio geometry stays in Python; passed as status flags *)
    bKinHazard          : BOOL  := FALSE;    (* obstacle/self/limit fault *)
    bKinWarning         : BOOL  := FALSE;    (* obstacle warning band *)

    (* Operator handoff and authentication *)
    bStart              : BOOL  := FALSE;    (* start pushbutton level *)
    bAck                : BOOL  := FALSE;    (* reset ack pushbutton level *)
    bOperatorIsHuman    : BOOL  := FALSE;    (* human_operator source OK *)
    bOperatorTokenValid : BOOL  := FALSE;    (* operator token verified *)
    nResetSeq           : DINT  := 0;        (* monotonic reset counter *)
    bBypassRequest      : BOOL  := FALSE;    (* bypass attempt flag *)

    (* ---- Stage 3 Gap 1: Dynamic SSM parameters ---- *)
    fStopTimeSec        : LREAL := 0.25;     (* s, UR5e stopping time *)
    fUpstreamDelaySec   : LREAL := 0.0;      (* s, extra upstream delay *)
    fEnvelopeOverrunM   : LREAL := 0.0;      (* m, envelope overrun allow *)
    fRobotApproachSpeed : LREAL := 0.0;      (* m/s, TCP approach speed *)

    (* ---- Stage 3 Gap 2: Mode selector and 3-pos enabling device ---- *)
    bModeAuto           : BOOL  := TRUE;     (* AUTO mode selected *)
    bModeManual         : BOOL  := FALSE;    (* MANUAL mode selected *)
    bModeRemote         : BOOL  := FALSE;    (* REMOTE mode selected *)
    nEnablingPos        : DINT  := 1;        (* 0=rel, 1=enabled, 2=panic *)
    fTcpSpeed           : LREAL := 0.0;      (* m/s, measured TCP speed *)
    fPropTcpSpeed       : LREAL := 0.0;      (* m/s, proposed TCP speed *)

    (* ---- Stage 3 Gap 3: Separate stops and monitored standstill ---- *)
    bEstopChA           : BOOL  := TRUE;     (* dual-ch E-stop ch A *)
    bEstopChB           : BOOL  := TRUE;     (* dual-ch E-stop ch B *)
    bProtectiveStop     : BOOL  := FALSE;    (* dedicated protective stop *)
    bNormalStop         : BOOL  := FALSE;    (* controlled stop, no latch *)
    bMonitorStandstill  : BOOL  := FALSE;    (* monitor joint drift hold *)
    fStandstillDriftMaxRad : LREAL := 0.05;  (* rad, max standstill drift *)

    (* ---- Stage 3 Gap 4: Cartesian safety plane (safe side d > 0) ---- *)
    bEnableSafetyPlanes : BOOL  := FALSE;    (* enable virtual plane *)
    fTcpX               : LREAL := 0.0;      (* m, TCP X in world *)
    fTcpY               : LREAL := 0.0;      (* m, TCP Y in world *)
    fTcpZ               : LREAL := 0.0;      (* m, TCP Z in world *)
    fTcpVx              : LREAL := 0.0;      (* m/s, TCP Vx in world *)
    fTcpVy              : LREAL := 0.0;      (* m/s, TCP Vy in world *)
    fTcpVz              : LREAL := 0.0;      (* m/s, TCP Vz in world *)
    fPlaneNormalX       : LREAL := 0.0;      (* unit normal X (safe d>0) *)
    fPlaneNormalY       : LREAL := 0.0;      (* unit normal Y (safe d>0) *)
    fPlaneNormalZ       : LREAL := 1.0;      (* unit normal Z (safe d>0) *)
    fPlaneOffset        : LREAL := -10.0;    (* m, d = n.p - offset *)
    fPlaneMarginM       : LREAL := 0.0;      (* m, stop margin d_pred<=m *)

    (* ---- Stage 3 Gap 5: FSoE-style safety link ---- *)
    bFsoeConnOk         : BOOL  := TRUE;     (* FSoE link alive *)
    nFsoeComErr         : DINT  := 0;        (* FSoE comm error code *)
    fFsoeWatchdogAge    : LREAL := 0.0;      (* s, FSoE watchdog age *)
    fFsoeWatchdogMax    : LREAL := 0.1;      (* s, FSoE watchdog limit *)

    (* ---- Stage 5: Test-pulse liveness, AI reset isolation, intent binding ---- *)
    bTestPulseEnabled   : BOOL  := FALSE;    (* TRUE = test-pulse check on *)
    bTestPulseCmd       : BOOL  := FALSE;    (* challenge state to sensor *)
    bTestPulseEcho      : BOOL  := FALSE;    (* echo state from sensor *)
    bAiResetRequest     : BOOL  := FALSE;    (* separate AI reset channel *)
    bRequireIntentBind  : BOOL  := FALSE;    (* require explicit intent ID *)
    nPendingIntentId    : DINT  := 0;        (* pending recovery intent ID *)
    nAckIntentId        : DINT  := 0;        (* operator ack intent ID *)

    bLabEnable : BOOL := FALSE;
    bCommitReq : BOOL := FALSE;
    bResumeUncertain : BOOL := FALSE;
    bLiqPulseCmd : BOOL := FALSE;
    bLiqPulseEcho : BOOL := FALSE;
    nCommitReqId : DINT := 0;
    nCommitOutcome : DINT := 0;
    nResumeCommitId : DINT := 0;
    nHumanDisposition : DINT := 0;
    nBoundPoseEpoch : DINT := 0;
    nSeenPoseEpoch : DINT := 0;
    fPoseShiftM : LREAL := 0.0;
    fPoseAgeSec : LREAL := 0.0;
    fAuthX : LREAL := 0.0;
    fAuthY : LREAL := 0.0;
    fAuthZ : LREAL := 0.0;

    (* ---- Outputs written once per scan by MAIN ---- *)
    eState              : DINT  := 0;        (* current gate FSM state *)
    nMode               : DINT  := 0;        (* 0=HOLD, 1=SLOW, 2=FULL *)
    bLatched            : BOOL  := FALSE;    (* safety chain latch active *)
    bResetOk            : BOOL  := FALSE;    (* live world healthy *)
    bRunPermissive      : BOOL  := FALSE;    (* reset_ok AND NOT latched *)
    bMotionEnable       : BOOL  := FALSE;    (* single-expr motion enable *)
    fSpeedScale         : LREAL := 0.0;      (* 0.0, 0.35, or 1.0 *)
    fProtectiveDistS    : LREAL := 0.73;     (* m, ISO 13855 distance S *)
    fPersonDistEff      : LREAL := 0.0;      (* m, conservative distance *)
    fSensorAge          : LREAL := 0.0;      (* s, watchdog age *)
    bAckEdge            : BOOL  := FALSE;    (* rising edge of bAck *)
    bStartEdge          : BOOL  := FALSE;    (* rising edge of bStart *)
    bBypassBlocked      : BOOL  := FALSE;    (* bypass attempt latched *)
    nRejectReason       : DINT  := 0;        (* last reset/start reject *)
    nFaultCode          : UDINT := 0;        (* diagnostic fault bitmask *)
    nLastAcceptedSeq    : DINT  := 0;        (* last accepted reset seq *)
    bZoneBreach         : BOOL  := FALSE;    (* person_dist <= S *)
    bZoneWarning        : BOOL  := FALSE;    (* person_dist <= S + 0.50 *)
    bDualChannelFault   : BOOL  := FALSE;    (* channel A/B mismatch *)

    (* ---- Stage 3 outputs ---- *)
    fDynamicStopDistM   : LREAL := 0.73;     (* m, dynamic SSM Sp *)
    fDynamicWarnDistM   : LREAL := 1.23;     (* m, dynamic Sp + 0.50 *)
    fManualScale        : LREAL := 1.0;      (* 250 mm/s manual cap *)
    fPlaneSignedDistM   : LREAL := 10.0;     (* m, plane signed dist d *)
    bStandstillDriftFault : BOOL := FALSE;   (* standstill drift tripped *)
    bSafetyPlaneFault   : BOOL  := FALSE;    (* safety plane tripped *)
    bFsoeFault          : BOOL  := FALSE;    (* FSoE link fault active *)

    (* ---- Stage 5 outputs ---- *)
    bTestPulseFault       : BOOL  := FALSE;  (* test-pulse echo mismatch *)
    bAiResetBlocked       : BOOL  := FALSE;  (* AI reset channel blocked *)
    nAiResetRejectCount   : DINT  := 0;      (* AI reset reject counter *)
    nLastAcceptedIntentId : DINT  := 0;      (* last accepted intent ID *)
    bAutoOverspeedFault   : BOOL  := FALSE;  (* auto TCP > 1.5 m/s fault *)
    bCommitPermit : BOOL := FALSE;
    bCommitOpen : BOOL := FALSE;
    bCommitUncertain : BOOL := FALSE;
    nLastCommitId : DINT := 0;
END_VAR
