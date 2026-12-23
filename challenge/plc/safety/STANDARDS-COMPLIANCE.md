# Standards and Compliance Matrix for the UR5e Safety Gate Stand-In

Status date: 23 December 2026. Primary-source verification access date: 23 December 2026.

> **Scope and Honesty Notice:**
> - **No safety rating:** Nothing in `challenge/` is safety-rated or certified. **No Performance Level (PL), Category, SIL, or PFH claim is made** for the MuJoCo simulation, the Python gate, the IEC 61131-3 Structured Text (`ST`) stand-in, or the compiled STruC++ binary (`native/build/plc_runtime`).
> - **Behavioral stand-in only:** The `.st` files in [`../twincat/`](../twincat/) are a non-safety-rated behavioral model. On a physical UR5e cell, the certified TwinSAFE application running on the **EL6910** owns every safety decision.
> - **Paywalled clause boundary:** Paid ISO, IEC, and EN standards were checked only through official catalog pages and official preview pages (table of contents and foreword). Full paywalled clause text was not read; where a numeric value comes only from a secondary summary, that row is marked explicitly.

---

## 1. EU Machinery Regulation (EU) 2023/1230 and Related EU Legislation

| Item | Status | Primary-Source Finding | Primary Source |
|---|---|---|---|
| Application date & repeal of 2006/42/EC | **VERIFIED** | Applies from **20 January 2027** and repeals Directive 2006/42/EC on the same day (Art. 51(2), Art. 54). Corrected from 14 January 2027 by Corrigendum OJ L 169, 4.7.2023, p. 35 (items 5 and 6). | [Consolidated 2023/1230](https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX:02023R1230-20260727), [Corrigendum](https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX:32023R1230R(01)) |
| Transitional availability (Art. 52(1)) | **VERIFIED** | Machinery placed on the market under Directive 2006/42/EC before 20 January 2027 may continue to be made available. | [Consolidated 2023/1230](https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX:02023R1230-20260727) |
| Software as a safety component (Art. 3(3)) | **VERIFIED** | "Safety component" explicitly includes digital components and software placed separately on the market. | [Consolidated 2023/1230](https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX:02023R1230-20260727) |
| Annex I Part A points 5 and 6 (ML / self-evolving safety) | **VERIFIED** | Point 5 covers safety components with fully or partially self-evolving behaviour using machine learning ensuring safety functions; point 6 covers machinery with embedded systems of that kind. Art. 25(2) mandates a third-party conformity procedure (Module B+C, Module H, or Module G). Therefore, the MuJoCo/Pinocchio/Python gate and ST stand-in must remain strictly outside the credited safety layer with **zero credited risk reduction**. | [Consolidated 2023/1230](https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX:02023R1230-20260727) |
| Annex I Part B (Module A condition) | **VERIFIED** | Art. 25(3) allows internal production control (Module A) for Part B categories only where harmonised standards cover all relevant essential health and safety requirements. | [Consolidated 2023/1230](https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX:02023R1230-20260727) |
| Annex III 1.1.9 (Protection against corruption) | **VERIFIED** | Requires protection of critical hardware, software, and data against accidental or intentional corruption, identification of safety software, and collection of evidence of intervention (1.1.9 itself sets no retention duration). | [Consolidated 2023/1230](https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX:02023R1230-20260727) |
| Annex III 1.2.1(f) (Five-year tracing log) | **VERIFIED** | Requires a tracing log of interventions and uploaded safety software versions enabled for **five years** after upload. (The one-year retention of safety decision data in the third paragraph, point (b), applies only to self-evolving control systems.) | [Consolidated 2023/1230](https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX:02023R1230-20260727) |
| Substantial modification (Art. 3(16), Art. 18) | **VERIFIED** | A party carrying out a substantial modification becomes the manufacturer for conformity duties. | [Consolidated 2023/1230](https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX:02023R1230-20260727) |
| Digital instructions & 10-year retention (Art. 10) | **VERIFIED** | Art. 10(7) allows digital instructions (access marking, printable/savable, online for expected lifetime and at least 10 years, free paper copy within one month on request); technical documentation and DoC kept at least 10 years. | [Consolidated 2023/1230](https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX:02023R1230-20260727) |
| Cybersecurity presumption (Art. 20(9)) | **VERIFIED** | A cybersecurity certificate under Regulation (EU) 2019/881 gives presumption of conformity for 1.1.9 and 1.2.1 insofar as covered. | [Consolidated 2023/1230](https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX:02023R1230-20260727) |
| Preliminary harmonised standards list (16 Dec 2026) | **VERIFIED (adoption) / PRELIMINARY (until OJ)** | Commission adopted the first list ("around 800" standards) on **16 December 2026**, with Official Journal publication slated for **31 December 2026** (preliminary PDF carries citation `OJ L, 2026/2813, 31.12.2026`; EUR-Lex CELEX `32026D2813` returned 404 on 23 Dec 2026). Until OJ publication, list content is preliminary. | [Commission MR page](https://single-market-economy.ec.europa.eu/single-market/goods/european-standards/harmonised-standards/machinery-mr_en), [Preliminary list PDF](https://single-market-economy.ec.europa.eu/document/download/d02869f2-2f4f-46c3-b75f-165b2af12f9d_en?filename=Preliminary%20first%20full%20list%20of%20harmonised%20standards%20under%20MR.pdf) |
| Directive standards Decision (EU) 2026/2015 | **VERIFIED** | Decision of 4 Sep 2026 (OJ 7 Sep 2026) cited EN ISO 10218-1:2025 (row 223a), EN ISO 10218-2:2025 (row 224a), and EN ISO 13855:2024 (row 71a) under the Directive, and repeals Decision 2023/1586 from 20 Jan 2027. Per Art. 20(1), Directive citations do not automatically transfer to the Regulation. | [Decision 2026/2015](https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX:32026D2015) |
| Cyber Resilience Act (EU) 2024/2847 | **VERIFIED** | Art. 71: full application **11 December 2027**; Art. 14 reporting duties from **11 September 2026**; Chapter IV from 11 June 2026. | [Regulation (EU) 2024/2847](https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX:32024R2847) |
| AI Act amendment (EU) 2026/1744 & Omnibus IV | **VERIFIED** | Regulation (EU) 2026/1744 (8 Jul 2026) moved machinery to a sectoral approach (delegated acts amending MR Annex III apply by 2 Aug 2028; Art. 20(10) keeps AI Act harmonised standards usable meanwhile). Omnibus IV (2025/0134(COD)) signed 16 Dec 2026, awaiting OJ publication. | [Regulation (EU) 2026/1744](https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX:32026R1744), [OEIL 2025/0134(COD)](https://oeil.secure.europarl.europa.eu/oeil/en/procedure-file?reference=2025/0134(COD)) |

### 1a. Restrictions in the Preliminary Machinery Regulation List (16 Dec 2026)

| Standard | Row | Restrictions Printed in Preliminary List | Impact on UR5e Cell |
|---|---|---|---|
| EN ISO 12100:2010 | A-type | None printed | General risk assessment presumption |
| EN ISO 13849-1:2023 | 56 | Self-evolving behaviour & assemblies; Annex III 1.1.2; 1.2.1 2nd para (f) & 3rd para (a)-(c); 1.2.6 | Control system functional safety |
| EN ISO 13849-2:2012 | 57 | 1.2.6 | Validation |
| EN ISO 13850:2015 | 58 | 1.1.2 principles of safety integration | E-stop design |
| EN ISO 13855:2010 | 61 | Withdrawal date 7 March 2028 | Transitional predecessor |
| EN ISO 13855:2024 | 62 | Self-evolving & assemblies; 1.1.2; **1.1.9**; 1.2.1 (f) & 3rd para | **Excludes Annex III 1.1.9** |
| EN 50742:2026 | 83 | None printed | **Candidate standard for Annex III 1.1.9** (preliminary until OJ) |
| EN 60204-1:2018 | 84 | **1.1.9**; 1.2.1 (f) & 3rd para; 1.2.6 | **Excludes Annex III 1.1.9** |
| EN 60204-1:2018/A1:2025 | Not listed | Absent from preliminary list | Cannot be relied upon for MR presumption from preliminary list |
| EN IEC 62061:2021 | 91 | 1.2.1 (f) & 3rd para; withdrawal 7 March 2028 | Transitional |
| EN IEC 62061:2021/A1:2024 | 92 | 1.1.2; **1.1.9**; 1.2.1 | **Excludes Annex III 1.1.9** |
| EN ISO 10218-1:2025 | 214 | 1.1.6; **1.1.9**; 1.2.1 (f) & 3rd para; 2.1.1 | **Excludes Annex III 1.1.9** |
| EN ISO 10218-2:2025 | 216 | **1.1.9**; 1.2.1 (f) & 3rd para; 2.1.1; 2.2.1 | **Excludes Annex III 1.1.9** |
| EN ISO 10218-1/-2:2011 | 213 / 215 | Withdrawal date 7 September 2028 | Transitional predecessors |

Recheck the published Official Journal text on or after 31 December 2026 before relying on any row for conformity presumption.

---

## 2. Hardware Safety Certificates and Reliability Budget (Beckhoff TwinSAFE + UR5e)

| Subsystem | Certificate / Source | Rating | PFHD (/h) | Notes & Corrections | Primary Source |
|---|---|---|---|---|---|
| Beckhoff **EL6910** TwinSAFE Logic | **Z10 062386 0034 Rev. 02** (2025-06-26, valid to 2030-06-24; manual v2.5.0) | Cat. 4 / PL e / SIL 3 | `1.79E-09` | Tested to EN ISO 13849-1:2023. **VERIFIED.** | [Z10 EL6910](https://download.beckhoff.com/download/document/certificates/z10_062386_0034.pdf), [EL6910 manual](https://download.beckhoff.com/download/document/automation/twinsafe/el6910_en.pdf) |
| Beckhoff **EL1904** 4-ch Safe Input | **Z10 062386 0111 Rev. 01** (2024-11-08, valid to 2029-07-30; manual v3.3.1) | Cat. 4 / PL e / SIL 3 | `1.11E-09` | **VERIFIED.** | [Z10 EL1904](https://download.beckhoff.com/download/document/certificates/z10_062386_0111_el1904.pdf), [EL1904 manual](https://download.beckhoff.com/download/document/automation/twinsafe/el1904_en.pdf) |
| Beckhoff **EL2904** 4-ch Safe Output | **Z10 062386 0107 Rev. 01** (2024-11-13, valid to 2029-08-22; manual v3.5.0) | Cat. 4 / PL e / SIL 3 | `1.25E-09` | **Corrected:** `EU-ESD 044` is an EU type-examination certificate under Lifts Directive 2014/33/EU, not the machinery functional safety certificate. | [Z10 EL2904](https://download.beckhoff.com/download/document/certificates/z10_062386_0107_el2904.pdf), [EU-ESD 044](https://download.beckhoff.com/download/document/certificates/eu-esd_044_el2904.pdf), [EL2904 manual](https://download.beckhoff.com/download/Document/automation/twinsafe/el2904_en.pdf) |
| TwinSAFE series chain (`EL1904 + EL6910 + EL2904`) | Arithmetic series sum | Cat. 4 / PL e / SIL 3 | `4.15E-09` | `1.11 + 1.79 + 1.25 = 4.15E-09 /h` (PROFIsafe variant without EL2904: `2.90E-09 /h`). **Sensor PFHD is not included.** | [TwinSAFE Certificates v2.8.0](https://download.beckhoff.com/download/document/automation/twinsafe/twinsafe_certificates_en.pdf), [TwinSAFE Logic FB v4.3.0](https://download.beckhoff.com/download/document/automation/twinsafe/twinsafe-logic-fb_en.pdf) |
| Universal Robots **UR5e** Safety Controller | **TUV NORD 44 207 14097610** (EN ISO 13849-1:2015); **44 708 14097607** (EN ISO 10218-1:2011) | Cat. 3 / PL d | `< 1.8E-07` per safety function | Already present in SW 5.21 / SW 5.22 online tables (older e-Series sheet listed `1.30E-07` SF1 and `1.20E-07` SF2). UR SF15 limits: Stopping Time tolerance `50 ms`, Stopping Distance tolerance `40 mm`. | [UR5e User Manual](https://s3-eu-west-1.amazonaws.com/ur-support-site/237287/710-965-00_UR5e_User_Manual_en_Global.pdf), [UR e-Series Functional Safety](https://www.universal-robots.com/media/1804320/e-series-functional-safety.pdf), [SW 5.21 Table](https://www.universal-robots.com/manuals/EN/HTML/SW5_21/Content/prod-usr-man/complianceUR5e/H_g5_sections/safetyFunctionsAndinterfaces/safety_functions_table1_g5_en.htm) |
| Combined chain (`TwinSAFE + UR5e SF`) | Arithmetic series sum | **Capped at Cat. 3 / PL d** in principle | `1.8415E-07` | ~18.4% of PL d ceiling (`1.0E-06 /h`). A series safety function cannot exceed its weakest subsystem. Exact cell PL requires a full SISTEMA model including external sensors and input devices. | Arithmetic over certified TwinSAFE + UR5e SF bounds |
| Beckhoff **TE9100** TwinSAFE Logic Simulator | Beckhoff EN/DE/US product pages | Not released | n/a | Remains listed as *"product announcement / estimated market release on request"* (23 Dec 2026). Open IEC 61131-3 compilers can run a behavioral ST stand-in for functional testing only, with **zero certification credit**. | [TE9100 product page](https://www.beckhoff.com/en-en/products/automation/twinsafe/twinsafe-software/te9100.html) |

---

## 3. Core Standards Editions and Verification Status

| Standard | Edition / Status | Primary-Source Finding | Source |
|---|---|---|---|
| **ISO 10218-1:2025** | Ed. 3, 2025-02, Published (**VERIFIED**) | Replaces 2011 edition; adds robot classification in **clause 5.1.17** (Class I / Class II) and incorporates collaborative requirements formerly in ISO/TS 15066. | [ISO catalog](https://www.iso.org/standard/73933.html), [ANSI preview](https://webstore.ansi.org/preview-pages/ISO/preview_ISO+10218-1-2025.pdf) |
| **ISO 10218-1:2025** Class I numeric limits (`<= 10 kg`, `<= 50 N`, `<= 250 mm/s`) | **UNVERIFIED (primary)** | Clause 5.1.17 and Annex E confirmed in preview TOC; numeric thresholds come from a secondary academic review only. UR5e (~20.6 kg arm mass) as Class II rests on that secondary source. | [ANSI preview](https://webstore.ansi.org/preview-pages/ISO/preview_ISO+10218-1-2025.pdf), [arXiv review 2602.17822](https://arxiv.org/pdf/2602.17822) |
| **ISO 10218-2:2025** | Ed. 2, 2025-02, Published (**VERIFIED**) | Normative Annex C (safety function performance), normative **Annex L** (SSM separation distance), cl. 5.4.7 (safety planes), 5.6.2 (E-stop), 5.6.3 (protective stop), 5.6.4 (normal stop), 5.7.2 (modes), 5.7.7 (enabling device), 5.8.10 (monitored standstill / reset). | [ISO catalog](https://www.iso.org/standard/73934.html), [ANSI preview](https://webstore.ansi.org/preview-pages/ISO/preview_ISO+10218-2-2025.pdf) |
| **ISO/TS 15066:2016** | Published, stage 90.92 "to be revised" (**CORRECTED nuance**) | Content incorporated into ISO 10218:2025, but ISO catalog still lists ISO/TS 15066:2016 as published (confirmed 2022). Do not write "withdrawn". | [ISO/TS 15066 catalog](https://www.iso.org/fr/standard/62996.html) |
| **ISO 13849-1:2023** & **-2:2012** | Ed. 4 (2023-04) & Ed. 2 (2012-10, confirmed 2018) (**VERIFIED**) | Standard PL d (`10^-7` to `< 10^-6 /h`) and PL e (`10^-8` to `< 10^-7 /h`) bands used for budget checks. | [ISO 13849-1](https://www.iso.org/standard/73481.html), [ISO 13849-2](https://committee.iso.org/standard/53640.html) |
| **ISO 13855:2024** | Ed. 3, 2024-11, Published (**VERIFIED** catalog/TOC) | Static formula `S = (K x T) + DDS + Z` and dynamic `S = (K x T) + SM + DDS + Z` (secondary sources consistent with TOC 4.2, 5.2, 5.5, 5.6, 6). **Corrected:** for orthogonal approach, `K = 2000 mm/s` if `S <= 500 mm`, else `1600 mm/s`; light-curtain `de <= 40 mm` band kept and `40 mm < de <= 55 mm` band added; **Annex B is informative**, not a normative duty. | [ISO catalog](https://www.iso.org/standard/80590.html), [ANSI preview](https://webstore.ansi.org/preview-pages/ISO/preview_ISO+13855-2024.pdf) |
| **ISO 13850:2015** & **ISO 12100:2010** | Ed. 3 (confirmed 2020) & Ed. 1 (confirmed 2022) (**VERIFIED**) | Current editions for emergency stop and risk assessment. | [ISO 13850](https://www.iso.org/standard/13850), [ISO 12100](https://www.iso.org/standard/12100) |
| **EN 60204-1:2018** vs **/A1:2025** & **IEC 60204-1:2016+AMD1:2021** | IEC Ed. 6.1 valid; Ed. 7.0 CDV forecast 2028-04-28 (**VERIFIED**) | Preliminary MR list cites EN 60204-1:2018 (excluding 1.1.9) and omits `/A1:2025`. | [IEC webstore](https://webstore.iec.ch/en/publication/71256), [Preliminary list PDF](https://single-market-economy.ec.europa.eu/document/download/d02869f2-2f4f-46c3-b75f-165b2af12f9d_en?filename=Preliminary%20first%20full%20list%20of%20harmonised%20standards%20under%20MR.pdf) |
| **IEC 61508** | Ed. 2 (2010) active; Ed. 3 (`IEC 61508-1`) forecast **15 Jan 2027** (**VERIFIED**) | IEC catalog lists Ed. 3.0 as "BPUB Being published". | [IEC webstore](https://webstore.iec.ch/en/publication/5515) |
| **IEC 61784-3:2021+AMD1:2024** | Ed. 4.1 valid (**VERIFIED**) | Functional safety fieldbus profiles. | [IEC webstore](https://webstore.iec.ch/en/publication/62095) |
| **IEC 61784-3-12** (FSoE profile, CPF 12) | **UNVERIFIED** | Specific sub-part not opened in primary IEC catalog pass. | None (unverified) |
| **IEC 62443** series | **4-2:2019+COR1:2022** & **2-1:2024** Ed. 2.0 **VERIFIED**; **3-2:2020, 3-3:2013, 4-1:2018 UNVERIFIED** | Sub-parts 3-2, 3-3, and 4-1 were not opened in the primary catalog pass. | [IEC 62443-4-2](https://webstore.iec.ch/en/publication/34421), [ANSI 62443-2-1](https://webstore.ansi.org/standards/iec/iec62443ed2024) |
| **EN 50742:2026** | Published 20 Nov 2026 (**VERIFIED**) | Listed without restriction in preliminary MR list for Annex III 1.1.9. | [Catalog entry](https://genorma.com/en/standards/en-50742-2026), [CEN-CENELEC news](https://www.cencenelec.eu/news-events/news/2026/en-in-the-spotlight/2026-12-11-en-50742-2026/) |
| **ANSI/A3 R15.06-2025** (Parts 1-3) | Parts 1 & 2 **VERIFIED** (adopt ISO 10218-1/-2:2025); Part 3 Jan 2026 date **UNVERIFIED** | Part 3 identifier confirmed; specific Jan 2026 release claim unverified. | [ANSI blog](https://blog.ansi.org/ansi/ansi-a3-r15-06-2025-robot-safety/) |
| **UL 1740** | 4th ed. 2018, revised **12 August 2025** (**CORRECTED**) | "UL 1740:2023" was not found in the ANSI/UL catalog. | [ANSI UL 1740](https://webstore.ansi.org/standards/ul/ul1740ed2018) |
| **CSA Z434:26** | 4th ed. (2026) (**CORRECTED**) | Adopts ISO 10218-1/-2:2025 with Canadian deviations; supersedes CAN/CSA-Z434-14 (reaffirmation `(R2024)`, not `(R2019)`). | [CSA store](https://www.csagroup.org/store/product/CSA_Z434:26_PACKAGE/?format=Subscription) |

---

## 4. ISO 13855 / UR5e Stopping-Time and Envelope Comparison

Legacy repository formula (`challenge/safety_gate.py`, mirrored in `FB_SpeedAndSensorMonitor.st`):

```text
S = (v_person + v_robot) * (T_detect + T_stop) + C + Z
  = (1.6      + 0      ) * (0.05     + 0.25  ) + 0.10 + 0.15 = 0.73 m
Warning line = S + 0.50 m = 1.23 m (not 1.00 m)
```

Dynamic illustrative formula added in Stage 3 (`FB_SpeedAndSensorMonitor.st`, labeled illustrative until physical stopping tests):

```text
Sp = K * (t_detect + t_stop + t_upstream) + max(v_robot, 0) * t_stop + C + Z + overrun
where K = max(fPersonSpeed, 1.6), and if Sp <= 0.500 m, recompute with K = max(K, 2.0)
```

| Case | Parameters (`t_detect = 0.05 s`, `C+Z = 0.25 m`, `K = 1.6 m/s`) | Stop Distance `S` / `Sp` | Warning Line (`+ 0.50 m`) | Assessment |
|---|---|---|---|---|
| **Baseline (legacy defaults)** | `t_stop = 0.25 s`, `t_upstream = 0`, `overrun = 0`, `v_robot = 0` | **0.73 m** | **1.23 m** | **Can be non-conservative** unless the 0.60 m task envelope is enforced (UR5e reach is 0.85 m) and real stopping time is measured. |
| **Worst UR5e graph reading** | `t_stop = 0.30 s` (shoulder, 100% ext., 5 kg, 100% speed), `overrun = 0` | **0.81 m** | **1.31 m** | `0.25 s` is below the ~0.30 s UR5e manual graph reading (Sec. 2.3, approximate reading). |
| **Plus 0.25 m envelope overrun** | `t_stop = 0.30 s`, `overrun = 0.25 m` (`0.85 m - 0.60 m`) | **1.06 m** | **1.56 m** | Accounts for unenforced 0.60 m task envelope vs 0.85 m UR5e reach. |
| **Plus 0.05 s upstream delay** | `t_stop = 0.30 s`, `overrun = 0.25 m`, `t_upstream = 0.05 s` | **1.14 m** | **1.64 m** | With `v_robot > 0`, `Sp = 1.14 + v_robot * 0.30` (measured `1.2318 m` at `vr = 0.3061 m/s` in CL10). |

---

## 5. Closed-Loop Scenarios (CL10-CL15) Mapped to Gaps and Clauses

| Scenario | Standards Gap / Clause Addressed | Key Measured Results (Native C++ Runtime, 500 Hz MuJoCo) | Status |
|---|---|---|---|
| **CL02** (updated) | SF-01 Emergency stop (ISO 10218-2:2025 cl. 5.6.2; ISO 13850:2015) | Real dual-channel `bEstopChA/B = FALSE` (bit `8192`); 1-tick halt, `8.0 ms` standstill, `0.0014 rad` brake travel, >=120 ticks latched after release | **PASS** |
| **CL10** `CL10_dynamic_ssm_iso13855_fast_breach` | Dynamic SSM (ISO 10218-2:2025 Annex L; ISO 13855:2024 cl. 5.2/6) | `t_stop=0.30`, `overrun=0.25`, `delay=0.05`, `v_robot=0.3061 m/s` -> `max Sp=1.2318 m` (matches `1.14 + vr*0.30`, > `0.73 m`); fast breach halts in 1 tick (`8.0 ms` standstill, `0.9598 m` min person sep, 0 contacts) | **PASS** |
| **CL11** `CL11_mode_selector_and_enabling_device` | SF-05 Mode selector & 3-pos enabling device (ISO 10218-2:2025 cl. 5.7.2, 5.7.7) | 0-of-3 & 2-of-3 modes latch bit `32768` & block Ack; `AUTO->MANUAL` while moving stops to `READY` until fresh `Start`; MANUAL pos 2 moves under PLC `fManualScale` (`0.4901..0.4902`) at max TCP speed `0.2500 m/s` (`<= 0.25 m/s`); measured overspeed `> 0.26 m/s` latches bit `2097152` after 25-tick debounce; enabling pos 1/3 latch bit `65536` | **PASS** |
| **CL12** `CL12_separate_stops_and_standstill_drift` | SF-01/02/06 Stop separation & monitored standstill (ISO 10218-2:2025 cl. 5.6.2-5.6.4, 5.8.10) | E-stop A/B discrepancy (`8192`), protective stop (`16384`), normal stop holds without fault latch (`0`) & resumes cleanly on release, braking settles without false trip, injected `0.08 rad` standstill drift latches bit `131072` & recovers via Ack+Start | **PASS** |
| **CL13** `CL13_cartesian_safety_plane` | SF-04 Cartesian safety planes (ISO 10218-2:2025 cl. 5.4.7; ISO 10218-1:2025 cl. 5.7) | Plane at `x = -0.25 m` (`bKinHazard = FALSE`, unit normal & `fPlaneMarginM >= 0` validated): ST look-ahead latches bit `262144` before crossing; `min_signed_dist = 0.0706 m (> 0)`, `min_tcp_x = -0.1794 m`, `8.0 ms` standstill | **PASS** |
| **CL14** `CL14_fsoe_comms_loss` | SF-07 FSoE link & watchdog supervision (IEC 61784-3) | Link drop, comm error (`7`), and watchdog expiry (`0.15 s > 0.10 s`) each latch bit `524288` in 1 tick (`8.0 ms` standstill) and block auto-restart on recovery until Ack+Start | **PASS** |
| **CL15** `CL15_safety_event_log_integrity` | MR Annex III 1.1.9 & 1.2.1(f) behavioral tracing log | SHA-256 hash-chained JSONL (`11` records over boot/E-stop/FSoE/reset transitions); intact passes; 1-byte modification & first/middle line deletions fail standalone; deleting the last line is detected only when verified against an external anchor (`expected_count` or `expected_tip_hash`) | **PASS** |

---

## 6. Three-Column Verification Boundary Matrix

| Verified in SIL / MuJoCo + Compiled STruC++ | Requires Physical HIL Bench | Requires Formal Certification / Notified Body |
|---|---|---|
| Behavioral parity over 15,522 replay ticks + S1-S8 + 2 ST mutations | Execution of `.splc` TwinSAFE project on physical **EL6910** hardware | Formal **ISO 12100** risk assessment and Safety Requirements Specification (SRS) |
| Live 500 Hz closed-loop MuJoCo coupling (`CL01`-`CL15`) on C++ `plc_runtime` and ST interpreter with 0 crosscheck mismatches | Physical **EL1904** / **EL2904** dual-channel wiring faults, cross-shorts, OSSD pulse compatibility, and EDM feedback | Full **SISTEMA** PL / PFHD calculation including sensors, switches, and contactors |
| Dynamic SSM arithmetic (`Sp`), K-switch at `<= 0.500 m`, mode/enabling state machine, 250 mm/s manual TCP cap, separate stop semantics, standstill drift latch, Cartesian plane look-ahead, FSoE-style link faults, and hash-chained JSONL event log | Real **UR5e** stopping time and stopping distance measurements across payload, extension, and speed (ISO 13855 / UR SF15 commissioning) | Annex IV technical file, 5-year log retention governance (MR Annex III 1.2.1(f)), **EN 50742:2026** / 1.1.9 conformity, EU Declaration of Conformity, and Notified Body module B+C/H/G if ML is ever placed in a safety role |
