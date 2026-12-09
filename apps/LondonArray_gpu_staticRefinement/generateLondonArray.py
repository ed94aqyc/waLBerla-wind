#!/usr/bin/env python3
"""
Generates the parameter files of the London Array wind farm for LondonArray_gpu_static_refinement:

    londonArray_uniform.prm      uniform grid
    londonArray_refined_1.prm    1 refinement level
    londonArray_refined_2.prm    2 refinement levels

All three cases use the same physical domain and the same turbine resolution (diamLU cells per rotor diameter on
the finest level), so they can be compared directly. Lattice units of the parameter files always refer to the
FINEST level (positions, diameter_LU, length_LU, ...). Time steps (timesteps, output frequencies) are counted on the
COARSEST level, i.e. one time step of the time loop corresponds to 2^numLevels fine time steps.

Bottom wall: NoSlip (the wall-function bounce is not level aware and would force the whole ground onto the finest
level). This allows coarsening around the farm down to the ground.

Refinement strategy (numLevels = L, dx = finest spacing):

  * Farm region: farm footprint + farmMargin* is on the finest level up to farmRefinementHeight (480 m).
  * Halo (L = 2 only): farm region + haloMargin* is on level 1 over the full height.
  * Everything else (including the ground away from the farm) is on level 0.
  The 2:1 balance of the octree adds transition layers automatically.

Modes:

  * default (benchmark): 100 coarse time steps, all output disabled (no VTK, no Welford averaging, no turbine output,
    no stability check, no remaining-time logger), so that the run only measures the performance of the code (e.g. strong scaling).
  * --production: 30 h of simulated time with VTK slices, Welford mean velocity and stability checks.

Usage:  python3 generateLondonArray.py [--production] [--benchmarkSteps 100] [--diamLU 15] [--outDir .]
"""

import argparse
import os

import numpy as np

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--diamLU", type=int, default=15, help="cells per rotor diameter on the finest level")
parser.add_argument("--outDir", default=os.path.dirname(os.path.abspath(__file__)), help="output directory")
parser.add_argument("--layout", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "London_Array_layout.dat"))
parser.add_argument("--production", action="store_true",
                    help="write the 30 h production setup with output instead of the output-free benchmark setup")
parser.add_argument("--benchmarkSteps", type=int, default=100, help="coarse time steps of the benchmark setup")
args = parser.parse_args()

# ======================================================================================================================
# USER INPUTS
# ======================================================================================================================

diamLU = args.diamLU                # cells per diameter (finest level)

diamSI = 120.0                      # London Array: Siemens SWT-3.6-120
hubHeightSI = 87.0
windSI = 8.0                        # m/s
windCompassDirection = 270.0        # wind from the west -> layout is rotated such that the flow is in +x direction
viscositySI = 1.82e-05              # dynamic viscosity (converted to kinematic viscosity in the application)
densitySI = 1.225
z0SI = 1e-5                         # roughness length (m)
machNumber = 0.1

# spacing around the farm (in rotor diameters); the domain is rounded to the nearest multiple of the coarse block size
inflowSpaceD = 30.0
outflowSpaceD = 300.0
lateralSpaceD = 150.0
domainHeightD = 8.0

# refinement region around the farm (in rotor diameters)
farmMarginUpstreamD = 5.0
farmMarginDownstreamD = 20.0
farmMarginLateralD = 5.0
farmRefinementHeightD = 4.0         # finest level up to this height above the farm

# intermediate level (only for 2 refinement levels): farm region extended by these margins (in rotor diameters)
haloMarginUpstreamD = 10.0
haloMarginDownstreamD = 60.0
haloMarginLateralD = 15.0

# turbine model (actuator disk)
Ct = 0.80
omegaSI = 0.6                       # rad/s
turbineModel = "londonArray"

# time
simulationTimeSI = 30.0 * 3600.0    # 30 h
vtkIntervalSI = 10.0 * 3600.0       # VTK output and averaging window
powerOutputIntervalSI = 0.0         # turbine power/thrust output (0 = off). Power/thrust are only evaluated for
                                    # blade components, i.e. they are always 0 for aeroModel rotorDisk
stabilityCheckIntervalSI = 600.0

# block sizes (cells per block, in the cells of each block's own level)
cellsPerBlockUniform = (128, 128, 120)
cellsPerBlockRefined = (128, 128, 30)
maxLevels = 2

# ======================================================================================================================
# DERIVED QUANTITIES
# ======================================================================================================================

dxSI = diamSI / diamLU
uLB = machNumber / np.sqrt(3.0)
C_t = dxSI / (windSI / uLB)               # finest-level time step in seconds

hubHeightLU = hubHeightSI / dxSI
domainHeightLU = int(round(domainHeightD * diamLU))
samplingHeightLU = int(2.0 * hubHeightLU / 3.0)
roughnessLengthRatio = z0SI / hubHeightSI  # the application uses z0 = roughnessLengthRatio * referenceHeight_LU

# --- layout -----------------------------------------------------------------------------------------------------------
layout = np.genfromtxt(args.layout, skip_header=1)
x = layout[:, 0] - layout[:, 0].mean()
y = layout[:, 1] - layout[:, 1].mean()
nTurbines = len(layout)

angle = np.radians(windCompassDirection + 90.0)
xRot = np.cos(angle) * x - np.sin(angle) * y
yRot = np.sin(angle) * x + np.cos(angle) * y
xRot = (xRot - xRot.min()) / dxSI
yRot = (yRot - yRot.min()) / dxSI
farmLengthLU, farmWidthLU = xRot.max(), yRot.max()

# --- domain: identical for all cases, multiple of the coarse block size of the most refined case --------------------
coarseBlock = np.array(cellsPerBlockRefined) * 2**maxLevels


def round_to_multiple(value, multiple):
    return int(max(1, round(value / multiple)) * multiple)


inflowLU = inflowSpaceD * diamLU
domainSize = [
    round_to_multiple(farmLengthLU + inflowLU + outflowSpaceD * diamLU, coarseBlock[0]),
    round_to_multiple(farmWidthLU + 2 * lateralSpaceD * diamLU, coarseBlock[1]),
    domainHeightLU,
]
assert domainSize[2] % coarseBlock[2] == 0, f"domain height {domainSize[2]} must be a multiple of {coarseBlock[2]}"
assert domainSize[2] % cellsPerBlockUniform[2] == 0
for d in range(2):
    assert domainSize[d] % cellsPerBlockUniform[d] == 0

lateralLU = 0.5 * (domainSize[1] - farmWidthLU)
outflowLU = domainSize[0] - inflowLU - farmLengthLU

turbineX = inflowLU + xRot
turbineY = lateralLU + yRot

farmCenterY = lateralLU + 0.5 * farmWidthLU

farmRegion = {
    "xmin": inflowLU - farmMarginUpstreamD * diamLU,
    "xmax": inflowLU + farmLengthLU + farmMarginDownstreamD * diamLU,
    "ymin": lateralLU - farmMarginLateralD * diamLU,
    "ymax": lateralLU + farmWidthLU + farmMarginLateralD * diamLU,
}

haloRegion = {
    "xmin": farmRegion["xmin"] - haloMarginUpstreamD * diamLU,
    "xmax": farmRegion["xmax"] + haloMarginDownstreamD * diamLU,
    "ymin": farmRegion["ymin"] - haloMarginLateralD * diamLU,
    "ymax": farmRegion["ymax"] + haloMarginLateralD * diamLU,
}

# rotor disk: thrust coefficient -> disk based drag coefficient
induction = 0.5 * (1.0 - np.sqrt(1.0 - Ct))
rotorDrag = Ct / (1.0 - induction) ** 2

# ======================================================================================================================
# TEMPLATES
# ======================================================================================================================


def turbine_block(index, px, py):
    return f"""    Turbine{index}
    {{
        basePoint             <{px:.4f}, {py:.4f}, 0>;
        diameter_LU           {diamLU};
        hubRotationalVelocity <0, 0, {omegaSI}>;
        towerDescription      {turbineModel}.tower;
        bladeDescription      {turbineModel}.blade;
        towerEffect     0;
        nacelleEffect   0;
        tipLoss         0;
        nPointsBlades   5;
        nPointsTower    2;
        nBlades         3;
        nacelleYaw      0.0;
        hubRadius_SI    0.0;
        hubDeport_SI    0.0;
        hubTilt         0.0;
        bladePitch      0.0;
        bladePrecone    0.0;
        aeroModel       rotorDisk;
        rotorDrag       {rotorDrag:.10f};
        bladeController None;
        hubController   None;
        towerController None;
    }}
"""


def refinement_block(numLevels):
    if numLevels == 0:
        return ""

    regions = [("FarmFinest", farmRegion, numLevels, farmRefinementHeightD * diamLU)]
    if numLevels >= 2:
        regions.append(("FarmHalo", haloRegion, numLevels - 1, domainSize[2]))

    lines = []
    for name, r, level, top in regions:
        lines.append(f"""                {name} {{
                    min <{r['xmin']:.1f}, {r['ymin']:.1f}, 0>;
                    max <{r['xmax']:.1f}, {r['ymax']:.1f}, {top:.1f}>;
                    level {level};
                }}""")
    aabbText = "\n".join(lines)

    return f"""
    Refinement {{
        numLevels     {numLevels};
        BoundaryLayer 0;   // NoSlip ground: no forced refinement at the wall

        AABB {{
            global {{
{aabbText}
            }}
        }}
    }}"""


def prm(numLevels):
    cpb = cellsPerBlockUniform if numLevels == 0 else cellsPerBlockRefined
    stepsPerCoarse = 2**numLevels

    def coarse_steps(seconds):
        return max(1, int(round(seconds / C_t / stepsPerCoarse)))

    if args.production:
        timesteps = coarse_steps(simulationTimeSI)
        timestepsComment = f"{simulationTimeSI / 3600:.1f} h"
        stabilityCheckFrequency = coarse_steps(stabilityCheckIntervalSI)
        powerOutputFrequency = coarse_steps(powerOutputIntervalSI) if powerOutputIntervalSI > 0 else 0
        remainingTimeLoggerFrequency = 60
    else:
        timesteps = args.benchmarkSteps
        timestepsComment = f"benchmark: {timesteps * stepsPerCoarse} fine time steps = {timesteps * stepsPerCoarse * C_t:.0f} s"
        stabilityCheckFrequency = 0
        powerOutputFrequency = 0
        remainingTimeLoggerFrequency = 0
    vtkFrequency = coarse_steps(vtkIntervalSI)
    sliceDistance = max(0.5, 0.5 * 2**numLevels)  # at least one cell layer on the coarsest level (several on finer ones)

    turbines = "".join(turbine_block(i + 1, turbineX[i], turbineY[i]) for i in range(nTurbines))

    if args.production:
        windFarmOutput = f"""    outputFolder          turbine_output_level{numLevels};
    powerOutputFrequency  {powerOutputFrequency};   // coarse time steps, 0 = off
"""
        outputBlock = f"""Output
{{
    welfordStart    0;
    welfordInterval {vtkFrequency};   // averaging window: {vtkIntervalSI / 3600:.1f} h

    VTK
    {{
        writeFrequency  {vtkFrequency};
        ghostLayers     0;
        baseFolder      vtk_hub_level{numLevels};
        executionFolder simulation_step;

        fields {{
            velocity;
            meanVelocity;
        }}

        inclusion_filters {{
            Plane {{
                point       <0, 0, {hubHeightLU}>;
                normal      <0, 0, 1>;
                maxDistance {sliceDistance};
            }}
        }}
    }}

    VTK
    {{
        writeFrequency  {vtkFrequency};
        ghostLayers     0;
        baseFolder      vtk_xz_level{numLevels};
        executionFolder simulation_step;

        fields {{
            velocity;
            meanVelocity;
        }}

        inclusion_filters {{
            Plane {{
                point       <0, {farmCenterY:.1f}, 0>;
                normal      <0, 1, 0>;
                maxDistance {sliceDistance};
            }}
        }}
    }}

    VTK
    {{
        writeFrequency  {timesteps + 10};   // only at t = 0
        baseFolder      vtk_domain_level{numLevels};
        writeDomainDecomposition 1;
    }}
}}
"""
    else:
        # no outputFolder -> no turbine output; no VTK blocks -> no VTK output; welfordStart > timesteps -> no averaging
        windFarmOutput = """    // benchmark: no outputFolder -> no turbine output
"""
        outputBlock = f"""Output
{{
    // benchmark: Welford averaging starts after the last time step, no VTK blocks -> no output
    welfordStart    {timesteps + 10};
    welfordInterval 0;
}}
"""

    return f"""// London Array wind farm, {nTurbines} turbines, D = {diamSI} m = {diamLU} cells (finest level), dx = {dxSI} m
// Generated by generateLondonArray.py -- numLevels = {numLevels}
// Lattice quantities refer to the FINEST level; time steps are counted on the COARSEST level
// (1 time step = {stepsPerCoarse} fine time steps = {C_t * stepsPerCoarse:.4f} s).

DomainSetup
{{
    domainSize    <{domainSize[0]}, {domainSize[1]}, {domainSize[2]}>;   // {domainSize[0] * dxSI / 1000:.2f} km x {domainSize[1] * dxSI / 1000:.2f} km x {domainSize[2] * dxSI:.0f} m
    cellsPerBlock <{cpb[0]}, {cpb[1]}, {cpb[2]}>;

    outputSetupForest 0;   // 1: only build the block forest, print the cell count and exit
{refinement_block(numLevels)}
}}

Parameters
{{
    timesteps              {timesteps};   // {timestepsComment}
    remainingTimeLoggerFrequency {remainingTimeLoggerFrequency}; // in seconds, 0 = off
    stabilityCheckFrequency {stabilityCheckFrequency};   // coarse time steps, 0 = off
    cudaEnabledMPI         1;   // set to 0 if the MPI library is not CUDA-aware

    length_SI              {diamSI};
    length_LU              {diamLU};

    velocity_SI            {windSI};
    velocity_LU            {uLB};

    viscosity_SI           {viscositySI};
    density_SI             {densitySI};

    driverType             pressure;
    windDirectionDegrees   0;

    // used for the initial log-law profile and the driving pressure gradient (u_tau); the NoSlip wall itself has no z0
    referenceHeight_LU     {hubHeightLU};
    samplingHeight_LU      {samplingHeightLU};
    roughnessLengthRatio   {roughnessLengthRatio:.6e};   // z0 / referenceHeight, z0 = {z0SI} m
    kappa                  0.42;
    velocityFilterWidth    0.001;
}}

Initialisation {{
    type asmuth;
    initialVelocity <{uLB}, 0, 0>;
}}

Boundaries
{{
    setup                   Open;

    inflowType              Periodic;
    outflowType             Periodic;

    wallType                NoSlip;
}}

WindFarm
{{
{windFarmOutput}
{turbines}}}

{outputBlock}"""


# ======================================================================================================================
# WRITE
# ======================================================================================================================

names = {0: "londonArray_uniform.prm", 1: "londonArray_refined_1.prm", 2: "londonArray_refined_2.prm"}
for numLevels, name in names.items():
    path = os.path.join(args.outDir, name)
    with open(path, "w") as f:
        f.write(prm(numLevels))
    print("written", path)

print(f"\nturbines:            {nTurbines}, D = {diamSI} m = {diamLU} cells, hub height {hubHeightSI} m = {hubHeightLU} cells")
print(f"finest dx:           {dxSI} m, dt_fine = {C_t:.5f} s")
print(f"domain:              {domainSize} cells = {domainSize[0] * dxSI / 1e3:.2f} x {domainSize[1] * dxSI / 1e3:.2f} km x {domainSize[2] * dxSI:.0f} m")
print(f"spacing (D):         inflow {inflowLU / diamLU:.1f}, farm {farmLengthLU / diamLU:.1f} x {farmWidthLU / diamLU:.1f}, "
      f"outflow {outflowLU / diamLU:.1f}, lateral {lateralLU / diamLU:.1f}")
print(f"uniform grid:        {np.prod(domainSize) / 1e9:.3f} billion cells")
print(f"farm region (cells): x [{farmRegion['xmin']:.0f}, {farmRegion['xmax']:.0f}], y [{farmRegion['ymin']:.0f}, {farmRegion['ymax']:.0f}], "
      f"finest up to z = {farmRefinementHeightD * diamLU:.0f}")
print(f"halo region (cells): x [{haloRegion['xmin']:.0f}, {haloRegion['xmax']:.0f}], y [{haloRegion['ymin']:.0f}, {haloRegion['ymax']:.0f}], "
      f"level 1 for numLevels = 2")
