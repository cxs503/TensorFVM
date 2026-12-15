// SPDX-License-Identifier: GPL-3.0-or-later
// TensorFVM steady, fixed-mesh, incompressible backend. Pressure algorithm
// adapted from OpenFOAM Foundation 12 incompressibleFluid/correctPressure.C
// and momentumPredictor.C (Copyright 2022-2023 OpenFOAM Foundation).
// Uses the Foundation discretisation, linear solver and transport libraries;
// does not load the incompressibleFluid module or execute foamRun.
#include "argList.H"
#include "Time.H"
#include "fvMesh.H"
#include "simpleControl.H"
#include "viscosityModel.H"
#include "incompressibleMomentumTransportModel.H"
#include "linear.H"
#include "fvmDiv.H"
#include "fvmLaplacian.H"
#include "fvcDiv.H"
#include "fvcFlux.H"
#include "fvcGrad.H"
#include "fvcSnGrad.H"
#include "constrainHbyA.H"
#include "constrainPressure.H"

using namespace Foam;

static void advanceFlow
(
    simpleControl& control,
    incompressible::momentumTransportModel& transport,
    volVectorField& U,
    volScalarField& p,
    surfaceScalarField& phi
)
{
    const fvMesh& mesh = U.mesh();
    fvVectorMatrix momentum(fvm::div(phi, U) + transport.divDevSigma(U));
    momentum.relax();
    solve(momentum == -fvc::grad(p));

    // H1 includes coupled MPI faces. Compute both mobilities AFTER equation
    // relaxation. Interpolate their difference, not a velocity correction.
    const volScalarField inverse(1.0/momentum.A());
    const volScalarField mobility
    (
        1.0/max(1.0/inverse - momentum.H1(), 0.1/inverse)
    );
    volVectorField predictor(constrainHbyA(inverse*momentum.H(), U, p));
    surfaceScalarField predictedFlux("phiHbyA", fvc::flux(predictor));
    predictedFlux += fvc::interpolate(mobility - inverse)*fvc::snGrad(p)*mesh.magSf();
    predictor -= (inverse - mobility)*fvc::grad(p);

    constrainPressure(p, U, predictedFlux, mobility);
    label solves = 0;
    while (control.correctNonOrthogonal())
    {
        fvScalarMatrix pressure(fvm::laplacian(mobility, p) == fvc::div(predictedFlux));
        pressure.solve();
        ++solves;
        if (control.finalNonOrthogonalIter())
        {
            // The conservative flux must use the unrelaxed pressure equation
            // including its deferred non-orthogonal contribution.
            phi = predictedFlux - pressure.flux();
        }
    }
    p.relax();
    U = predictor - mobility*fvc::grad(p);
    U.correctBoundaryConditions();
    Info<< "TensorFVM pressureSolves=" << solves
        << " maxAbsDivPhi=" << gMax(mag(fvc::div(phi)().primitiveField()))
        << " maxSpeed=" << gMax(mag(U.primitiveField())) << endl;
}

int main(int argc, char *argv[])
{
    #include "setRootCase.H"
    #include "createTime.H"
    #include "createMesh.H"

    simpleControl control(mesh);
    const auto field = [&](const word& name)
    {
        return IOobject(name, runTime.name(), mesh, IOobject::MUST_READ, IOobject::AUTO_WRITE);
    };
    volScalarField p(field("p"), mesh);
    volVectorField U(field("U"), mesh);
    if (!mesh.schemes().steady() || mesh.dynamic() || p.needReference()
        || !control.consistent() || !control.momentumPredictor())
    {
        FatalErrorInFunction << "Requires stationary steady SIMPLEC, momentum predictor "
            << "and pressure outlet" << exit(FatalError);
    }
    surfaceScalarField phi
    (
        IOobject("phi", runTime.name(), mesh, IOobject::READ_IF_PRESENT, IOobject::AUTO_WRITE),
        linearInterpolate(U) & mesh.Sf()
    );
    autoPtr<viscosityModel> viscosity(viscosityModel::New(mesh));
    autoPtr<incompressible::momentumTransportModel> model
    (
        incompressible::momentumTransportModel::New(U, phi, viscosity)
    );
    mesh.schemes().setFluxRequired(p.name());
    model->validate();
    scalar cumulativeContErr = 0;
    Info<< "TensorFVM Foundation12 steady SIMPLEC" << endl;
    while (control.loop(runTime))
    {
        Info<< "Time = " << runTime.userTimeName() << nl << endl;
        model->predict();
        advanceFlow(control, model(), U, p, phi);
        #include "continuityErrs.H"
        viscosity->correct();
        model->correct();
        runTime.write();
        Info<< "TensorFVM elapsed=" << runTime.elapsedClockTime() << endl;
    }
    Info<< "End" << endl;
    return 0;
}
