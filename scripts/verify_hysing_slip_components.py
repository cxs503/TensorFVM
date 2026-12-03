"""Replace selected phase velocities by their mixture value for a Hysing control."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

from tensorfvm import material_momentum

if __package__:
    from .check_hysing_centroid_feedback import compare as check
    from .compare_hysing_shape_units import summarize
    from .verify_hysing_units import compare
    from .verify_shear_material_contact import run as shear_contact
else:
    from check_hysing_centroid_feedback import compare as check
    from compare_hysing_shape_units import summarize
    from verify_hysing_units import compare
    from verify_shear_material_contact import run as shear_contact


def mixture(velocity, gas_mass_fraction, **kwargs):
    return velocity, velocity


def contacts():
    def cases():
        return [shear_contact(16, axis, 1000., opposed=True) for axis in (0, 1)]
    fitted = cases()
    with patch.object(material_momentum, 'phase_velocities', mixture):
        return dict(fitted=fitted, common=cases())


def run(directory, cpd, components):
    native = material_momentum.phase_increment

    def selected(field, component, *args, **kwargs):
        if ('u' if component == 1 else 'v') in components:
            with patch.object(material_momentum, 'phase_velocities', mixture):
                return native(field, component, *args, **kwargs)
        return native(field, component, *args, **kwargs)

    with patch.object(material_momentum, 'phase_increment', selected):
        row = compare(1, cpd, 3., 'plic', exact_disc=True, material_momentum=True,
                      conservative_stress=True, harmonic_vertex=True, curvature='height_parabola',
                      symmetry_half_domain=True, right_angle_sidewalls=True, plic_reflect_x_walls=True,
                      material_right_symmetry=True, audit_fields=True, continue_on_step_mismatch=True)
    report = dict(runs=[row], passed=row['passed'], exact_disc=True, vof_scheme='plic')
    return dict(common_components=components, unit_pair=row,
                references=summarize(report, directory, include_failed=True))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference_directory', type=Path)
    parser.add_argument('--cpd', type=int, choices=(8, 16), default=8)
    parser.add_argument('--components', choices=('none', 'u', 'v', 'uv'), default='none')
    parser.add_argument('--contact', action='store_true')
    parser.add_argument('--check-against', type=Path)
    args = parser.parse_args()
    result = contacts() if args.contact else run(args.reference_directory, args.cpd, args.components)
    if args.check_against:
        archive = json.loads(args.check_against.read_text())
        expected = archive['contact'] if args.contact else archive['hysing'][f'{args.cpd}/{args.components}']
        check(result, expected)
    print(json.dumps(result, indent=2, allow_nan=False))
