(*
 * NON-SAFETY-RATED BEHAVIORAL STAND-IN MODEL (NOT FOR SAFETY USE).
 * On a real UR5e cell, the certified TwinSAFE application on the EL6910
 * owns every safety decision; the standard PLC only observes and reacts.
 * No PL, Category, SIL, or PFH claim is made for this file.
 *)

// TwinCAT hint: {attribute 'qualified_only'} omitted so plain IEC 61131-3
// compilers resolve GVL_IO tags cleanly across files without VAR_EXTERNAL
// inside FBs. ADS bridge maps these tags under GVL_IO.<tagName>.
VAR_GLOBAL CONSTANT
    cStateReady        : DINT := 0;
    cStateRunning      : DINT := 1;
    cStateWarnSlow     : DINT := 2;
    cStateHaltedHuman  : DINT := 3;

    cModeHold          : DINT := 0;
    cModeSlow          : DINT := 1;
    cModeFull          : DINT := 2;

    cRejNone           : DINT := 0;
    cRejNonHuman       : DINT := 1;
    cRejInvalidToken   : DINT := 2;
    cRejHazardActive   : DINT := 3;
    cRejStuckAck       : DINT := 4;
    cRejReplayOrNoSeq  : DINT := 5;
END_VAR

VAR_GLOBAL
    // ---- Inputs written cyclically before MAIN scan ----
    fNowMono            : LREAL := 0.0;      // s, monotonic clock
    bBornLatched        : BOOL  := FALSE;    // TRUE = safe power-up latch

    fPersonDistA        : LREAL := 2.5;      // m, channel A separation
    fPersonDistB        : LREAL := 2.5;      // m, channel B separation
    fPersonSpeed        : LREAL := 1.6;      // m/s, approaching speed
    fSensorStampA       : LREAL := 0.0;      // s, channel A packet stamp
    fSensorStampB       : LREAL := 0.0;      // s, channel B packet stamp
    bPacketReceived     : BOOL  := TRUE;     // packet arrived this scan
    bHasSeq             : BOOL  := TRUE;     // TRUE when seq valid
    nSeq                : DINT  := 0;        // perception packet seq
    nMissedHeartbeats   : DINT  := 0;        // drive-bus missed beats

    afJointPos          : ARRAY[0..5] OF LREAL := [0.0, 0.0, 0.0,
                                                   0.0, 0.0, 0.0]; // rad
    afJointVel          : ARRAY[0..5] OF LREAL := [0.0, 0.0, 0.0,
                                                   0.0, 0.0, 0.0]; // rad/s
    bBiasFinite         : BOOL  := TRUE;     // gravity bias vector finite
    bPropCmdFinite      : BOOL  := TRUE;     // proposed cmd finite

    // MuJoCo/Pinocchio geometry stays in Python; passed as status flags
    bKinHazard          : BOOL  := FALSE;    // obstacle/self/limit fault
    bKinWarning         : BOOL  := FALSE;    // obstacle warning band

    // Operator handoff and authentication
    bStart              : BOOL  := FALSE;    // start pushbutton level
    bAck                : BOOL  := FALSE;    // reset ack pushbutton level
    bOperatorIsHuman    : BOOL  := FALSE;    // human_operator source OK
    bOperatorTokenValid : BOOL  := FALSE;    // operator token verified
    nResetSeq           : DINT  := 0;        // monotonic reset counter
    bBypassRequest      : BOOL  := FALSE;    // bypass attempt flag

    // ---- Outputs written once per scan by MAIN ----
    eState              : DINT  := 0;        // current gate FSM state
    nMode               : DINT  := 0;        // 0=HOLD, 1=SLOW, 2=FULL
    bLatched            : BOOL  := FALSE;    // safety chain latch active
    bResetOk            : BOOL  := FALSE;    // live world healthy
    bRunPermissive      : BOOL  := FALSE;    // reset_ok AND NOT latched
    bMotionEnable       : BOOL  := FALSE;    // single-expr motion enable
    fSpeedScale         : LREAL := 0.0;      // 0.0, 0.35, or 1.0
    fProtectiveDistS    : LREAL := 0.73;     // m, ISO 13855 distance S
    fPersonDistEff      : LREAL := 0.0;      // m, conservative distance
    fSensorAge          : LREAL := 0.0;      // s, watchdog age
    bAckEdge            : BOOL  := FALSE;    // rising edge of bAck
    bStartEdge          : BOOL  := FALSE;    // rising edge of bStart
    bBypassBlocked      : BOOL  := FALSE;    // bypass attempt latched
    nRejectReason       : DINT  := 0;        // last reset/start reject
    nFaultCode          : UDINT := 0;        // diagnostic fault bitmask
    nLastAcceptedSeq    : DINT  := 0;        // last accepted reset seq
    bZoneBreach         : BOOL  := FALSE;    // person_dist <= S
    bZoneWarning        : BOOL  := FALSE;    // person_dist <= S + 0.50
    bDualChannelFault   : BOOL  := FALSE;    // channel A/B mismatch
END_VAR
