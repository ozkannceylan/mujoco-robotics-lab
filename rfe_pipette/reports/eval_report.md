# Serial dilution evaluation

- Trials: 20 (seed 0, labware XY noise ±12 mm)
- Git: `373880c`

The git field is the parent revision. This report was written before the commit that contains it.

| Metric | Result | Target | |
|---|---:|---:|:---:|
| Correct steps | 100.0% (340/340) | ≥ 90% | pass |
| Collisions | 0 | 0 | pass |
| Peak applied force | 4.57 N | < 18 N | pass |

Peak demand before the 18 N clamp: 4.57 N. Largest well-volume error against the protocol table: 0.000 µL.

## Well volumes

Per-trial final volumes versus the protocol table. A missed step leaves the remaining wells at their earlier fill.

| Trial | A1 µL | A2 µL | A3 µL | A4 µL | A5 µL | A6 µL |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 200.0 |
| 1 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 200.0 |
| 2 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 200.0 |
| 3 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 200.0 |
| 4 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 200.0 |
| 5 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 200.0 |
| 6 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 200.0 |
| 7 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 200.0 |
| 8 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 200.0 |
| 9 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 200.0 |
| 10 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 200.0 |
| 11 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 200.0 |
| 12 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 200.0 |
| 13 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 200.0 |
| 14 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 200.0 |
| 15 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 200.0 |
| 16 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 200.0 |
| 17 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 200.0 |
| 18 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 200.0 |
| 19 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 200.0 |
| expected | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 200.0 |

Every scored step reached its pose with no collision.

All three numeric targets passed.
