# Serial dilution across row A of a 96-well plate

**Example protocol for this demonstration.** The section layout (materials, warnings, numbered steps, expected result) follows the public protocols.io convention as a formatting example only. The wording below was written for this demo. It is not copied from protocols.io or from any other published protocol.

## Materials

- One single-channel 1000 µL pipette on a 6-DoF arm, with a modelled tip
- Tip rack position T1 (1000 µL tip)
- One source reservoir of stock solution, concentration C = 1 (arbitrary units), volume 50 mL
- A 96-well plate prepared before the run:
  - A1 empty
  - A2, A3, A4, A5, and A6 each contain 100 µL of diluent at concentration 0
  - every other well empty and unused
- Fixtures: tip rack, reservoir, and plate on the bench. Their XY positions may shift by up to 12 mm between trials

## Warnings

- Do not aspirate or dispense without a tip.
- Do not put more than 1000 µL in the tip.
- Do not aspirate more liquid than a well or the reservoir currently holds.
- Hold the tip above the well rim. Transferred volume is tracked in the ledger; the tip does not submerge.
- Stay inside the bench workspace. The safety supervisor refuses a command that would push translational force past 18 N.

## Steps

1. Pick a tip from rack position T1.
2. Move above the source reservoir.
3. Aspirate 200 µL of stock from the reservoir.
4. Move above well A1 and dispense 200 µL into A1.
5. Aspirate 100 µL from A1 and dispense 100 µL into A2.
6. Aspirate 100 µL from A2 and dispense 100 µL into A3.
7. Aspirate 100 µL from A3 and dispense 100 µL into A4.
8. Aspirate 100 µL from A4 and dispense 100 µL into A5.
9. Aspirate 100 µL from A5 and dispense 100 µL into A6.
10. Move to the tip-drop pose beside the rack and drop the tip.

## Expected result

Each transfer donates half of the current 200 µL well into the next well, which already holds 100 µL of diluent. A6 is not volume-normalized.

| Well | Volume (µL) | Concentration (× C) |
|------|-------------|---------------------|
| A1 | 100 | 1 |
| A2 | 100 | 1/2 |
| A3 | 100 | 1/4 |
| A4 | 100 | 1/8 |
| A5 | 100 | 1/16 |
| A6 | 200 | 1/32 |

Reservoir volume decreases by 200 µL. The tip is empty and has been dropped.
