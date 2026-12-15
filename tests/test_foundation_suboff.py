"""Small ASCII fixtures for the parity gates; no Foundation install required."""
import numpy as np
import pytest

from tensorfvm.foundation_suboff import INPUTS, LOG, compare, difference, stage


def put(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def make_case(reference):
    for name in INPUTS:
        put(reference/name, 'fixture')
    put(reference/'system/controlDict', 'solver incompressibleFluid; startTime 0; endTime 200; '
        'deltaT 1; Aref 2; magUInf 1; rhoInf 1;')
    put(reference/'system/fvSolution', 'consistent yes; nNonOrthogonalCorrectors 2;')
    put(reference/'constant/momentumTransport', 'model kOmegaSST;')
    put(reference/'0/p', 'wall { type zeroGradient; }')
    put(reference/'0/U', 'internalField uniform (1 0 0);')
    put(reference/'constant/polyMesh/owner', 'nCells:2 nInternalFaces:1\n2\n(\n0\n1\n)')
    put(reference/'constant/polyMesh/boundary', 'wall { nFaces 1; startFace 1; }')


def output(root, candidate=False, residual=1e-8):
    log = 'Build  : 12-build\nnProcs : 1\nCreate mesh for time = 0\n'
    log += 'TensorFVM Foundation12 steady SIMPLEC\n' if candidate else 'Exec : foamRun -case reference\n'
    for t in range(1, 201):
        log += f'Time = {t}s\n'
        for f in ('Ux', 'Uy', 'Uz', 'p', 'p', 'p', 'k', 'omega'):
            log += f'Solving for {f}, Initial residual = {residual}, Final residual = 1e-12\n'
        log += 'time step continuity errors : sum local = 1e-11, global = 1e-13\n'
        if candidate:
            log += 'TensorFVM pressureSolves=3\n'
    put(root/(LOG if candidate else 'log.foamRun'), log+'End\n')
    put(root/'postProcessing/forces/0/forces.dat',
        ''.join(f'{t} .02 0 0 .08 0 0\n' for t in range(201)))
    put(root/'postProcessing/forceCoeffs/0/forceCoeffs.dat',
        ''.join(f'{t} 0 .10\n' for t in range(201)))
    for field in ('p', 'k', 'omega', 'nut'):
        put(root/'200'/field, 'internalField nonuniform List<scalar> 2 (1 2); boundaryField{}')
    put(root/'200/U', 'internalField nonuniform List<vector> 2 ((1 0 0)(2 0 0)); boundaryField{}')
    put(root/'200/phi', 'internalField nonuniform List<scalar> 1 (1); boundaryField{}')
    put(root/'200/yPlus', 'wall { value nonuniform List<scalar> 1 (21); }')


@pytest.fixture
def pair(tmp_path):
    ref, case = tmp_path/'reference', tmp_path/'candidate'
    make_case(ref)
    output(ref)
    stage(ref, case, 2)
    return ref, case


def test_cold_start_does_not_copy_reference_outputs(pair):
    ref, case = pair
    assert not (case/'200').exists()
    assert not (case/'postProcessing').exists()
    assert not (case/'log.foamRun').exists()
    assert 'numberOfSubdomains 2;' in (case/'system/decomposeParDict').read_text()
    with pytest.raises(FileExistsError):
        stage(ref, case, 1)
    output(case, True)
    audit = compare(ref, case)
    assert audit['shared_library_parity_passed']
    assert not audit['native_python_verified'] and not audit['physical_benchmark_passed']


def test_drag_agreement_cannot_hide_bad_fields_or_residuals(pair):
    ref, case = pair
    output(case, True, residual=.01)
    put(case/'200/p', 'internalField nonuniform List<scalar> 2 (1 2.4); boundaryField{}')
    audit = compare(ref, case)
    assert set(audit['failed']) == {'p', 'wall_Cp', 'tensorfvm_convergence'}
    assert not audit['shared_library_parity_passed']


def test_constant_total_does_not_hide_wrong_drag_components(pair):
    ref, case = pair
    output(case, True)
    put(case/'postProcessing/forces/0/forces.dat',
        ''.join(f'{t} .024 0 0 .076 0 0\n' for t in range(201)))
    report = compare(ref, case)
    assert set(report['failed']) == {'pressure', 'viscous'}
    assert report['drag_error_percent']['pressure'] == pytest.approx(20)


@pytest.mark.parametrize('name,old,new', [
    ('0/U', '(1 0 0)', '(1 0 0) '), ('constant/polyMesh/points', 'fixture', 'different'),
    (LOG, 'pressureSolves=3', 'pressureSolves=2'), (LOG, 'End', 'truncated'),
    (LOG, 'time = 0', 'time = 10'), (LOG, '12-build', '12-other'),
    ('200/yPlus', '(21)', '(nan)'), ('200/U', '2 0 0', 'nan 0 0'),
])
def test_mismatched_cases_fail_closed(pair, name, old, new):
    ref, case = pair
    output(case, True)
    path = case/name
    path.write_text(path.read_text().replace(old, new, 1))
    with pytest.raises(ValueError):
        compare(ref, case)


def test_norm_is_not_pointwise_relative_error():
    stats = difference(np.array([0., 100.]), np.array([3., 100.]))
    assert stats['relative_l2_percent'] == 3
    with pytest.raises(ValueError):
        difference([0.], [0.])
