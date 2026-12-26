# Density on a narrow pressure strip parallel to a phase boundary

Use the Case 2 gas and liquid densities of 1 and 1000 kg/m³. In a Cartesian cell of unit height the liquid below a flat interface occupies the interval [0, f]. A centred strip of transverse width w covers [(1−w)/2, (1+w)/2]. Its exact liquid fraction is the overlap length divided by w. A zero-width line coincident with the interface uses the symmetric half-liquid convention. The reference driver computes this intersection with rational arithmetic on the represented inputs.

Test the solver's interior MAC face masses for both coordinate directions and both phase orientations. Include a centred cut and representably distinct quarter-strip offsets. A strip fully bisected by the interface must give a density of 500.5 kg/m³ for every width.

| Strip width / cell width | Previous maximum density error (kg/m³) | Corrected maximum density error (kg/m³) |
|---:|---:|---:|
| 1 | 0 | 0 |
| 1/8 | 0 | 0 |
| 10⁻¹² | 0.0110498 | 0 |
| 2⁻⁵⁶ | 499.5 | 0 |
| 0 | 0 | 0 |

For the 2⁻⁵⁶ strip, forming the transverse starting coordinate in floating point collapsed it onto the cell centre. The revised parallel-cut formula subtracts the centre before scaling by width. All 44 represented combinations reproduce the independent density exactly. This is a local geometry and projection-coefficient verification. The physical transient with a full-cell-wide strip is documented separately in [the Hysing pressure study](HYSING-INITIAL-BUOYANCY.md).

```bash
export PYTHONPATH=.:src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
d=docs/GAP-FVM-TWOPHASE/artifacts/leg_hysing
python scripts/verify_pressure_strip_center.py --check-against "$d/centered_pressure_strip_after.json"
python -m pytest -q tests/test_hysing_cut_link_projection.py tests/test_plic_link_pressure.py tests/test_two_phase_adjoint_projection.py tests/test_vof_plic_interface.py
```

The same driver generated the baseline using the solver at commit `e4c1fbb8`. [Original coefficients](artifacts/leg_hysing/centered_pressure_strip_before.json) · [Corrected coefficients and analytic densities](artifacts/leg_hysing/centered_pressure_strip_after.json)
