//======================================================================================================================
//
//  London Array wind farm on statically refined grids (GPU).
//
//  Follows the structure of BenchmarkApp_gpu_staticRefinement (but with pull streaming, see LBMGeneration.py).
//  Additions for the wind-farm production runs:
//   - turbine callbacks run on the finest level only (all rotors are located there, see checkTurbinesOnFinestLevel)
//   - Welford mean velocity, evaluated once per coarse time step
//   - VTK output (TurbineOutput) and turbine power/thrust output
//   - lightweight GPU stability check
//
//  Parameter files are created by generateLondonArray.py (uniform, 1 and 2 refinement levels).
//
//======================================================================================================================

#include <iostream>
#include <cmath>
#include <vector>
#include <functional>
#include <blockforest/Initialization.h>
#include <core/all.h>
#include <core/Environment.h>
#include <core/mpi/all.h>
#include <domain_decomposition/all.h>
#include <field/all.h>
#include <geometry/all.h>
#include <lbm/all.h>
#include <lbm/vtk/all.h>
#include <lbm_generated/field/AddToStorage.h>
#include <timeloop/all.h>
#include <gpu/FieldCopy.h>

#include "conversion/Conversion.h"
#include "domain/BoundaryHandling.h"
#include "domain/BoundarySetter.h"
#include "domain/BoundarySetup.h"
#include "domain/DomainInitialiser.h"
#include "domain/DomainSetup.h"
#include "farm_creator/WindFarm.h"
#include "farm_creator/ConfigTurbineCreator.h"
#include "output/Logging.h"
#include "output/TurbineOutput.h"
#include "walberla_helper/field/all.h"
#include "wind_turbine_core/ProjectDefines.h"
#include "gpu/DeviceSelectMPI.h"
#include "waLBerlaWind_KernelInfo.h"
#include "waLBerlaWind_WelfordMeanVelocity.h"

namespace turbine_core {

    static const uint_t fieldGhostLayers =  2 ;

    // define different interpolators and distributors

    template<class Kernel_T>
    using KernelFieldInterpolator_T = projectors::KernelFieldInterpolator<field::Field<real_t>, Kernel_T>;

    template<class Kernel_T>
    using KernelDistributor_T = projectors::KernelFieldDistributor<field::Field<real_t>, Kernel_T>;

    using InterpolationKernel_T = projectors::SmoothedDiracDeltaKernel;
    using DistributionKernel_T = projectors::SmoothedDiracDeltaKernel;

    using WindFarm_T = WindFarm<topology::gpu::Tree, creator::ConfigTurbineCreator,
            ScalarField_T, VectorField_T, VectorField_T,
            KernelFieldInterpolator_T<InterpolationKernel_T>,
            KernelDistributor_T<DistributionKernel_T>>;

    using TurbineOutput_T = output::TurbineOutput<
            FlagField_T, ScalarField_T, VectorField_T, SecondOrderTensorField_T, ThirdOrderTensorField_T,
            PdfField_T, Stencil_T, StorageSpecification_T::zeroCenteredPDFs, StorageSpecification_T::compressible
    >;

    template<typename Type_T>
    using GPUField_T = walberla::gpu::GPUField<Type_T>;

    /// Logs number of blocks and cells per refinement level (and their share of the work per coarse time step).
    void logLevelStatistics( const std::shared_ptr<walberla::StructuredBlockForest> & blocks, const Vector3<uint_t> & cellsPerBlock ) {

        const uint_t numLevels = blocks->getDepth() + 1;
        const uint_t cellsPerBlockTotal = cellsPerBlock[0] * cellsPerBlock[1] * cellsPerBlock[2];

        std::vector<uint_t> blocksPerLevel(numLevels, 0);
        for( auto & block : *blocks ) {
            ++blocksPerLevel[blocks->getLevel(block)];
        }
        walberla::mpi::reduceInplace(blocksPerLevel, walberla::mpi::SUM);

        WALBERLA_ROOT_SECTION() {
            uint_t totalCells{0};
            uint_t totalCellUpdates{0}; // per coarse time step
            std::ostringstream os;
            os << "Grid statistics (level: blocks / cells / cell updates per coarse time step):";
            for( uint_t l = 0; l < numLevels; ++l ) {
                const uint_t cells = blocksPerLevel[l] * cellsPerBlockTotal;
                const uint_t updates = cells * (uint_t(1) << l);
                totalCells += cells;
                totalCellUpdates += updates;
                os << "\n    level " << l << ": " << blocksPerLevel[l] << " / " << cells << " / " << updates;
            }
            const uint_t finestCellsUniform = blocks->getDomainCellBB(blocks->getDepth()).numCells();
            os << "\n    total:   " << totalCells << " cells, " << totalCellUpdates << " cell updates per coarse time step"
               << "\n    uniform grid at finest resolution: " << finestCellsUniform << " cells, "
               << finestCellsUniform * (uint_t(1) << blocks->getDepth()) << " cell updates per coarse time step";
            WALBERLA_LOG_INFO(os.str())
        }
    }

    /// All turbine forces are computed and spread on the finest level only. Make sure that every block touched by a
    /// turbine (rotor and tower incl. the interpolation/spreading kernel) actually is on the finest level.
    /// The turbine AABBs of the farm are conservative cubes (half width = R + hub radius + tower height) and are always
    /// refined to the finest level by the StaticRefinementHandler; here only the region that actually carries forces is
    /// checked: hub +- (rotorExtent + margin) in all directions, extended down to the ground for the tower.
    template<typename Farm_T>
    void checkTurbinesOnFinestLevel( const std::shared_ptr<walberla::StructuredBlockForest> & blocks, Farm_T & farm,
                                     const real_t rotorExtent, const real_t margin ) {

        const uint_t finestLevel = blocks->getDepth();
        uint_t violations{0};

        for( auto & block : *blocks ) {
            if( blocks->getLevel(block) == finestLevel ) continue;
            for( const auto & turbineAABB : farm.getTurbineAABBs() ) {
                const auto hub = turbineAABB.center();
                const real_t r = rotorExtent + margin;
                walberla::AABB aabb{hub[0] - r, hub[1] - r, real_t(0), hub[0] + r, hub[1] + r, hub[2] + r};
                if( aabb.intersects(block.getAABB()) ) {
                    ++violations;
                    break;
                }
            }
        }
        walberla::mpi::allReduceInplace(violations, walberla::mpi::SUM);
        WALBERLA_CHECK_EQUAL(violations, uint_t(0), "Turbines (incl. force spreading kernel) are touching " << violations << " blocks that are not on the finest level. "
                                                     "Extend the refinement region around the turbines.")
    }

    int main(int argc, char** argv) {

        walberla::Environment walberlaEnv(argc, argv);
        walberla::gpu::selectDeviceBasedOnMpiRank();

        size_t heapSize;
        cudaDeviceGetLimit(&heapSize, cudaLimitMallocHeapSize);
        cudaDeviceSetLimit(cudaLimitMallocHeapSize, heapSize * 20);

        walberla::logging::Logging::instance()->setLogLevel(walberla::logging::Logging::INFO);

        /// general simulation parameters
        auto globalConfig = walberlaEnv.config();
        auto parameters = globalConfig->getOneBlock("Parameters");

        // NOTE: time steps are counted on the coarsest level (one coarse step = 2^numLevels fine steps)
        uint_t timesteps = parameters.getParameter<uint_t>("timesteps", uint_t(10)); ++timesteps;
        const real_t remainingTimeLoggerFrequency = parameters.getParameter<real_t>("remainingTimeLoggerFrequency", real_t(3.0)); // in seconds
        const uint_t stabilityCheckFrequency = parameters.getParameter<uint_t>("stabilityCheckFrequency", uint_t(0));

        // conversion factors refer to the FINEST level
        const real_t length_SI = parameters.getParameter<real_t>("length_SI");
        const real_t length_LU = parameters.getParameter<real_t>("length_LU");
        const real_t velocity_SI = parameters.getParameter<real_t>("velocity_SI");
        const real_t velocity_LU = parameters.getParameter<real_t>("velocity_LU");
        const real_t viscosity_SI = parameters.getParameter<real_t>("viscosity_SI");
        const real_t density_SI = parameters.getParameter<real_t>("density_SI");

        Conversion::calculateConversionFactors(length_SI, length_LU, velocity_SI, velocity_LU, density_SI);
        Conversion::print();

        /// parameter conversion
        real_t viscosity_LU = (viscosity_SI / density_SI) * Conversion::C_t() / Conversion::C_l() / Conversion::C_l();

        WALBERLA_CHECK_GREATER(viscosity_LU, real_t(0.0), "Negative LU velocity - Did you calculate the conversion factors?")

        // calculate omega on coarsest level
        const real_t omega = walberla::lbm::collision_model::omegaFromViscosity(viscosity_LU);
        WALBERLA_LOG_INFO_ON_ROOT("omega = " << omega)

        /// TURBINE

        auto windFarmConfig = globalConfig->getBlock("WindFarm");

        const std::string turbineOutputDirectory = windFarmConfig.getParameter<std::string>("outputFolder", "");
        const uint_t powerOutputFrequency = windFarmConfig.getParameter<uint_t>("powerOutputFrequency", uint_t(0)); // in coarse time steps

        WindFarm_T farm(turbineOutputDirectory, windFarmConfig);
        farm.createGeometry();
        farm.calculateTurbineAABBs();

        /// BLOCKFOREST

        WALBERLA_LOG_INFO_ON_ROOT("Creating blockforest...")

        auto boundariesConfig = globalConfig->getOneBlock( "Boundaries" );
        domain::BoundarySetup boundarySetup(boundariesConfig);

        domain::DomainSetup domainSetup ( globalConfig, boundarySetup.periodicity() );

        WALBERLA_CHECK(!domainSetup.snapshotHandler_->loadSnapshot, "Restart is currently not supported for non-uniform grids.")

        auto domainConfig = globalConfig->getOneBlock( "DomainSetup" );

        // The generated wall-function bounce is not level aware (z0 is given in finest-level units, the sampling
        // height in cells of the local level). Hence, the whole bottom wall must be resolved on the finest level.
        if(boundarySetup.wallType() == WallSetup::WFB && domainSetup.numLevels_ > 0) {
            const uint_t boundaryLayerLevel = domainConfig.getOneBlock("Refinement").getParameter<uint_t>("BoundaryLayer", uint_t(0));
            WALBERLA_CHECK_EQUAL(boundaryLayerLevel, domainSetup.numLevels_,
                                 "Wall-function bounce requires the bottom wall on the finest level: set Refinement { BoundaryLayer = numLevels; }")
        }

        refinement::StaticRefinementHandler<WindFarm_T> staticRefinementHandler{ domainConfig, &farm, boundarySetup.environmentSetup() };
        auto blocks = domainSetup.createStructuredBlockForest(staticRefinementHandler, fieldGhostLayers);

        WALBERLA_LOG_INFO_ON_ROOT("Initialize Windfarm...")

        farm.setBlockForest(blocks);
        farm.initialiseForceAndControlModel();

        const bool outputSetupForest = domainConfig.getParameter<bool>("outputSetupForest", false);
        const Vector3<uint_t> cellsPerBlock = domainSetup.cellsPerBlock_;

        logLevelStatistics(blocks, cellsPerBlock);

        uint_t maxKernelWidth = 1;
        if constexpr (std::is_same_v<WindFarm_T::Interpolator, KernelFieldInterpolator_T<InterpolationKernel_T>>) {
            maxKernelWidth = std::max({maxKernelWidth, InterpolationKernel_T::xWidth, InterpolationKernel_T::yWidth, InterpolationKernel_T::zWidth});
        }
        if constexpr (std::is_same_v<WindFarm_T::Distributor, KernelDistributor_T<DistributionKernel_T >>) {
            maxKernelWidth = std::max({maxKernelWidth, DistributionKernel_T::xWidth, DistributionKernel_T::yWidth, DistributionKernel_T::zWidth});
        }
        {
            // rotor extent around the hub (finest-level cells): radius + hub radius + hub deport
            walberla::Config::Blocks turbineConfigs{};
            windFarmConfig.getBlocks(turbineConfigs);
            real_t rotorExtent{0};
            for( auto & tc : turbineConfigs ) {
                const real_t extent = tc.getParameter<real_t>("diameter_LU") / real_t(2)
                                      + (tc.getParameter<real_t>("hubRadius_SI", real_t(0)) + std::abs(tc.getParameter<real_t>("hubDeport_SI", real_t(0)))) / Conversion::C_l();
                rotorExtent = std::max(rotorExtent, extent);
            }
            checkTurbinesOnFinestLevel(blocks, farm, rotorExtent, real_t(maxKernelWidth + 1));
        }

        if (outputSetupForest) {
            uint_t numBlocks = blocks->getNumberOfBlocks();
            walberla::mpi::reduceInplace(numBlocks, walberla::mpi::SUM);
            const uint_t numCells = cellsPerBlock[0] * cellsPerBlock[1] * cellsPerBlock[2] * numBlocks;
            // GPU: 2 x 27 PDFs (pull) + density + velocity + force + mean velocity; CPU mirrors these fields (pinned host memory)
            const real_t bytesPerCell = real_t((2 * 27 + 1 + 3 + 3 + 3) * sizeof(real_t));
            WALBERLA_LOG_INFO_ON_ROOT("Created Forest with " << numBlocks << " Blocks and " << numCells << " cells.")
            WALBERLA_LOG_INFO_ON_ROOT("Expected GPU memory consumption is " << real_t(numCells) * bytesPerCell / real_t(1e9) << " GB (without ghost layers)")
            return EXIT_SUCCESS;
        }

        /// FIELDS

        WALBERLA_LOG_INFO_ON_ROOT("Creating fields...")

        //layout - DO NOT CHANGE
        auto layout = codegen::KernelInfo::layout;
        const StorageSpecification_T storageSpec{};

        std::map<output::Fields::Types, BlockDataID> fieldMap {};

        auto allocator = std::make_shared< walberla::gpu::HostFieldAllocator<real_t> >(); // use pinned memory allocator for faster CPU-GPU memory transfers
        BlockDataID densityFieldCpuID = walberla::field::addToStorage<ScalarField_T>(blocks, "density field CPU", real_t(1), layout, fieldGhostLayers, allocator);
        BlockDataID flagFieldID = walberla::field::addFlagFieldToStorage<FlagField_T>(blocks, "flag field", fieldGhostLayers);
        BlockDataID forceFieldCpuID = walberla::field::addToStorage<VectorField_T>(blocks, "force field CPU", real_t(0), layout, fieldGhostLayers, allocator);
        BlockDataID pdfFieldCpuID = walberla::lbm_generated::addPdfFieldToStorage(blocks, "pdf field CPU", storageSpec, fieldGhostLayers, layout, walberla::Set<walberla::SUID>::emptySet(), walberla::Set<walberla::SUID>::emptySet(), allocator);
        BlockDataID velocityFieldCpuID = walberla::field::addToStorage<VectorField_T>(blocks, "velocity field CPU", real_t(0), layout, fieldGhostLayers, allocator);
        BlockDataID meanVelocityFieldCpuID = walberla::field::addToStorage<VectorField_T>(blocks, "mean velocity field CPU", real_t(0), layout, fieldGhostLayers, allocator);

        fieldMap[output::Fields::DENSITY] = densityFieldCpuID;
        fieldMap[output::Fields::FLAG] = flagFieldID;
        fieldMap[output::Fields::FORCE] = forceFieldCpuID;
        fieldMap[output::Fields::PDF] = pdfFieldCpuID;
        fieldMap[output::Fields::VELOCITY] = velocityFieldCpuID;
        fieldMap[output::Fields::MEAN_VELOCITY] = meanVelocityFieldCpuID;

        /// ABL calculations

        auto initParams = globalConfig->getOneBlock("Initialisation");
        const auto initType = domain::DomainInitialisation::toType(initParams.getParameter<std::string>("type"));
        const Vector3<real_t> initialVelocity = initParams.getParameter<Vector3<real_t>>("initialVelocity");

        const real_t kappa = parameters.getParameter<real_t>("kappa", real_t(0.42));
        const real_t B = parameters.getParameter<real_t>("B", real_t(5.5));
        const real_t roughnessLengthRatio = parameters.getParameter<real_t>("roughnessLengthRatio", real_t(1e-4));
        const real_t referenceHeight = parameters.getParameter<real_t>("referenceHeight_LU", real_t(-1));
        const uint32_t samplingHeight = parameters.getParameter<uint32_t>("samplingHeight_LU");
        const real_t velocityFilterWidth = parameters.getParameter<real_t>("velocityFilterWidth");
        const real_t roughnessLength = roughnessLengthRatio * referenceHeight;

        // uTau from MOST
        const real_t uTau = kappa * initialVelocity[0] / std::log(real_t(1) / roughnessLengthRatio);

        /// DOMAIN INITIALISATION

        WALBERLA_LOG_INFO_ON_ROOT("Initialise domain...")

            const real_t flowDirection = atan(initialVelocity[1] / initialVelocity[0]);
            std::unique_ptr<domain::DomainInitialisation> initialiser{};
            if (initType == domain::DomainInitialisation::UNIFORM) {
                initialiser = std::make_unique<domain::UniformInitialisation>(blocks, initialVelocity);
            } else if (initType == domain::DomainInitialisation::ASMUTH) {
                initialiser = std::make_unique<domain::AsmuthInitialisation>(blocks, flowDirection, uTau, roughnessLength, kappa, B,
                                                                             viscosity_LU, domainSetup.domainSize_, true);
            } else if (initType == domain::DomainInitialisation::LOG_LAW) {
                // asmuth without perturbation velocities
                initialiser = std::make_unique<domain::AsmuthInitialisation>(blocks, flowDirection, uTau, roughnessLength, kappa, B,
                                                                             viscosity_LU, domainSetup.domainSize_, false);
            }
            using PdfSetter_T = walberla::pystencils::waLBerlaWind_PdfSetter;
            PdfSetter_T setter(densityFieldCpuID, forceFieldCpuID, pdfFieldCpuID, velocityFieldCpuID);
            initialiser->setViaVelocityField<VectorField_T, PdfSetter_T>(velocityFieldCpuID, setter);


        WALBERLA_LOG_INFO_ON_ROOT("Add GPU fields...")

        BlockDataID densityFieldGpuID = walberla::gpu::addGPUFieldToStorage<ScalarField_T>( blocks, densityFieldCpuID, "density field GPU", true );
        BlockDataID forceFieldGpuID = walberla::gpu::addGPUFieldToStorage<VectorField_T>( blocks, forceFieldCpuID, "force field GPU", true );
        BlockDataID pdfFieldGpuID = walberla::lbm_generated::addGPUPdfFieldToStorage<PdfField_T, StorageSpecification_T >(blocks, pdfFieldCpuID, storageSpec, "pdf field GPU");
        BlockDataID velocityFieldGpuID = walberla::gpu::addGPUFieldToStorage<VectorField_T>( blocks, velocityFieldCpuID, "velocity field GPU", true );
        BlockDataID meanVelocityFieldGpuID = walberla::gpu::addGPUFieldToStorage<VectorField_T>( blocks, meanVelocityFieldCpuID, "mean velocity field GPU", true );
        SweepCollection_T sweepCollection( blocks, densityFieldGpuID, forceFieldGpuID,
                                           pdfFieldGpuID, velocityFieldGpuID, omega );

        WALBERLA_MPI_BARRIER()
        WALBERLA_LOG_INFO_ON_ROOT("Initialisation done")

        /// BOUNDARIES

        WALBERLA_LOG_INFO_ON_ROOT("Setting up boundaries...")

        boundarySetup.fillFlagFieldFromConfig<FlagField_T>(blocks, flagFieldID, FluidFlagUID,
                                                           NoSlipFlagUID, WFBFlagUID, SymmetryFlagUID, UniformInflowFlagUID,
                                                           LogLawInflowFlagUID, OutflowFlagUID);

        if(boundarySetup.wallType() == WallSetup::WFB){
            WALBERLA_CHECK(referenceHeight > real_t(0), "Reference height must be given in the parameter file for wall function boundary conditions.")
            WALBERLA_CHECK(boundarySetup.environmentSetup() != EnvironmentSetup::Tunnel,
                           "Wall-function bounce is currently not supported for the tunnel environment")
            WALBERLA_CHECK(samplingHeight >= uint_t(0), "Sampling height for wall function boundary conditions must be a positive integer.")
            WALBERLA_CHECK(samplingHeight < domainSetup.cellsPerBlock_[2], "Sampling height must be smaller than block height.")
        }


        const auto& inflowVelocity = boundarySetup.inflowVelocity();
        auto velocityInit = boundary::velocityInit(roughnessLength, kappa, uTau);
        BoundaryCollection_T boundaryCollection(
        	blocks, flagFieldID, pdfFieldGpuID, FluidFlagUID, velocityFieldGpuID,
        	samplingHeight, velocityFilterWidth,  roughnessLengthRatio * referenceHeight,
        	inflowVelocity[0], inflowVelocity[1], inflowVelocity[2],velocityFieldCpuID,  velocityInit,
        	pdfFieldCpuID
        );

        /// set IDs for farm
        farm.setFieldIDs(densityFieldGpuID, velocityFieldGpuID, forceFieldGpuID);

        /// COMMUNICATION

        WALBERLA_LOG_INFO_ON_ROOT("Set up communication...")

        // create communication for fields
        bool cudaEnabledMPI = parameters.getParameter<bool>( "cudaEnabledMPI", true );
        if(walberla::mpi::MPIManager::instance()->numProcesses() == 1)
            cudaEnabledMPI = false;

        auto communication = std::make_shared<walberla::gpu::communication::NonUniformGPUScheme<CommunicationStencil_T>>(blocks, cudaEnabledMPI);
        auto pdfPackInfo = walberla::lbm_generated::setupNonuniformGPUPdfCommunication<PdfGPUField_T>(blocks, pdfFieldGpuID);
        communication->addPackInfo( pdfPackInfo );
        auto densityPackInfo = std::make_shared<walberla::GeneratedNonUniformGPUFieldPackInfo<GPUField_T<real_t>, walberla::pystencils::waLBerlaWind_DensityPackInfo>>(densityFieldGpuID);
        communication->addPackInfo( densityPackInfo );
        auto velocityPackInfo = std::make_shared<walberla::GeneratedNonUniformGPUFieldPackInfo<GPUField_T<real_t>, walberla::pystencils::waLBerlaWind_VelocityPackInfo>>(velocityFieldGpuID);
        communication->addPackInfo( velocityPackInfo );

        /// TIMELOOP

        WALBERLA_LOG_INFO_ON_ROOT("Creating time loop...")
        using TimingPolicy_T = walberla::timing::DeviceSynchronizePolicy;
        // create time loop
        auto timeloop = walberla::timeloop::SweepTimeloop<TimingPolicy_T>(blocks->getBlockStorage(), timesteps);

        farm.setTimeloop(&timeloop);

        /// driving forces
        walberla::wind::FlowDriverCollection flowDriver(blocks, &timeloop, globalConfig, domainSetup, forceFieldGpuID, velocityFieldGpuID, fieldGhostLayers);
        for(auto & block : *blocks) { flowDriver(&block); }

        walberla::Config::Blocks turbineBlocks{};
        windFarmConfig.getBlocks(turbineBlocks);
        uint_t diameter = 0;
        for (auto & turbineConfig : turbineBlocks) {
            const std::string aeroModel = turbineConfig.getParameter<std::string>( "aeroModel" );
            if(aeroModel == "rotorDisk") {
                diameter = math::max(diameter, turbineConfig.getParameter<uint_t>("diameter_LU"));
            }
        }

        /// OUTPUT

        auto outputConfig = globalConfig->getOneBlock("Output");
        const uint_t welfordStart = outputConfig.getParameter<uint_t>("welfordStart", uint_t(0));        // in coarse time steps
        const uint_t welfordInterval = outputConfig.getParameter<uint_t>("welfordInterval", uint_t(0));  // 0 -> never reset the mean

        walberla::pystencils::waLBerlaWind_WelfordMeanVelocity welfordMeanVelocity(meanVelocityFieldGpuID, velocityFieldGpuID, real_t(0));

        TurbineOutput_T turbineOutput{ blocks, &timeloop, outputConfig, FluidFlagUID, fieldMap };
        turbineOutput.addMacroscopicFieldCalculator( [&]() {
            walberla::gpu::fieldCpy<ScalarField_T, GPUField_T<real_t>>( blocks, densityFieldCpuID, densityFieldGpuID );
            walberla::gpu::fieldCpy<VectorField_T, GPUField_T<real_t>>( blocks, velocityFieldCpuID, velocityFieldGpuID );
            walberla::gpu::fieldCpy<VectorField_T, GPUField_T<real_t>>( blocks, forceFieldCpuID, forceFieldGpuID );
            walberla::gpu::fieldCpy<VectorField_T, GPUField_T<real_t>>( blocks, meanVelocityFieldCpuID, meanVelocityFieldGpuID );
            gpuDeviceSynchronize();
        });

        /// REFINED TIME STEP

        // All turbines live on the finest level (checked above), so the turbine callbacks are only executed in the
        // sub-cycles of the finest level: 2^numLevels times per coarse time step, i.e., once per fine time step.
        const uint_t finestLevel = blocks->getDepth();

        walberla::lbm_generated::BasicRecursiveTimeStepGPU<PdfGPUField_T, SweepCollection_T, BoundaryCollection_T, walberla::timeloop::SweepTimeloop<TimingPolicy_T>> recursiveTimestep (
        	blocks, pdfFieldGpuID, sweepCollection, boundaryCollection, communication, pdfPackInfo );

        recursiveTimestep.addPostCollisionFunction([&](uint_t level) { if(level != 0) return; turbineOutput.write(); }, "VTK output");

        recursiveTimestep.addPostCollisionFunction([&](uint_t level) {
            if(level != finestLevel) return;
            farm.callback(Component::Function::UPDATE_DISCRETISATION);
        }, "Update Discretisation");
        recursiveTimestep.addPostCollisionFunction([&](uint_t level) {
            if(level != finestLevel) return;
            std::vector<walberla::Block* > blocksOnLevel;
            blocks->getBlocks(blocksOnLevel, level);
            for (auto block: blocksOnLevel) {
                farm.evaluateDensityAndVelocity(block);
        }}, "Evaluate Density/Velocity");

        recursiveTimestep.addPostCollisionFunction([&](uint_t level) {
            if(level != finestLevel) return;
            farm.syncNextNeighbour(mpi::SYNC_MACRO, 1, false);
        }, "Sync Turbine Neighbours");

        recursiveTimestep.addPostCollisionFunction([&](uint_t level) {
            std::vector<walberla::Block* > blocksOnLevel;
            blocks->getBlocks(blocksOnLevel, level);
            for (auto block: blocksOnLevel) {
                flowDriver(block);
        }}, "Flow Driver");

        recursiveTimestep.addPostCollisionFunction([&](uint_t level) {
            if(level != finestLevel) return;
            farm.callback( Component::Function::CALCULATE_FORCES );
        }, "Calculate Forces");
        recursiveTimestep.addPostCollisionFunction([&](uint_t level) {
            if(level != finestLevel) return;
            farm.syncNextNeighbour(mpi::SYNC_FORCE, maxKernelWidth+uint_t(real_t(diameter)/real_t(2.0)), false);
        }, "Sync Forces");
        recursiveTimestep.addPostCollisionFunction([&](uint_t level) {
            if(level != finestLevel) return;
            std::vector<walberla::Block* > blocksOnLevel;
            blocks->getBlocks(blocksOnLevel, level);
            for (auto block: blocksOnLevel) {
                farm.spreadForces(block);
            }
        }, "Spread Forces");

        recursiveTimestep.addPostCollisionFunction([&](uint_t level) {
            if(level != finestLevel) return;
            farm.callback(Component::Function::RESET_COMMUNICATION_DATA);
        }, "Reset Communication Data");

        recursiveTimestep.addRefinementToTimeLoop( timeloop );

        // Welford mean velocity: once per coarse time step on all levels
        timeloop.addFuncAfterTimeStep( [&]() {
            if(timeloop.getCurrentTimeStep() < welfordStart) return;
            if(welfordInterval && (uint_t(welfordMeanVelocity.getCounter()) % welfordInterval == 0)) {
                welfordMeanVelocity.setCounter(real_t(1)); // restart averaging: mean = current velocity
            } else {
                welfordMeanVelocity.setCounter(welfordMeanVelocity.getCounter() + real_t(1));
            }
            for( auto & block : *blocks ) {
                welfordMeanVelocity(&block);
            }
        }, "Welford Mean Velocity" );

        // turbine power and thrust
        if(powerOutputFrequency > 0 && !turbineOutputDirectory.empty()) {
            timeloop.addFuncAfterTimeStep( [&]() {
                if(timeloop.getCurrentTimeStep() % powerOutputFrequency != 0) return;
                farm.writeTurbinePowerAndThrust();
            }, "Turbine Power Output" );
        }

        // stability check: copy the (small) velocity field to the host and look for NaNs / unphysical velocities
        if(stabilityCheckFrequency > 0) {
            timeloop.addFuncAfterTimeStep( [&]() {
                if(timeloop.getCurrentTimeStep() % stabilityCheckFrequency != 0) return;
                walberla::gpu::fieldCpy<VectorField_T, GPUField_T<real_t>>( blocks, velocityFieldCpuID, velocityFieldGpuID );
                uint_t unstable{0};
                for( auto & block : *blocks ) {
                    auto velocity = block.getData<VectorField_T>(velocityFieldCpuID);
                    WALBERLA_FOR_ALL_CELLS_XYZ(velocity,
                        const real_t u = velocity->get(x,y,z,0);
                        const real_t v = velocity->get(x,y,z,1);
                        const real_t w = velocity->get(x,y,z,2);
                        const real_t mag2 = u*u + v*v + w*w;
                        if(!std::isfinite(mag2) || mag2 > real_t(0.25)) ++unstable;
                    )
                }
                walberla::mpi::allReduceInplace(unstable, walberla::mpi::SUM);
                WALBERLA_CHECK_EQUAL(unstable, uint_t(0), "Simulation became unstable in time step " << timeloop.getCurrentTimeStep()
                                                          << ": " << unstable << " cells with NaN or |u| > 0.5.")
            }, "Stability Check" );
        }

        // log remaining time
        if(remainingTimeLoggerFrequency > real_t(0)) // 0 -> off (a frequency of 0 would log every time step)
            timeloop.addFuncAfterTimeStep( walberla::timing::RemainingTimeLogger( timeloop.getNrOfTimeSteps(), remainingTimeLoggerFrequency ), "Remaining time logger" );

        WALBERLA_MPI_WORLD_BARRIER()
        WALBERLA_LOG_INFO_ON_ROOT("Running timeloop...")

        walberla::timing::TimingPool<TimingPolicy_T> timing;

        walberla::WcTimer timer;
        timer.start();
        for( uint_t i = 0; i < timesteps; ++i ) {
            timeloop.singleStep(timing);
        }
        timer.end();

        double time = timer.max();
        walberla::mpi::reduceInplace(time, walberla::mpi::MAX);

        const auto timeloopTiming = timing.getReduced();
        WALBERLA_LOG_INFO_ON_ROOT("Timeloop timing:\n" << *timeloopTiming)

        walberla::lbm::PerformanceEvaluation<FlagField_T> performance(blocks, flagFieldID, FluidFlagUID);
        performance.logResultOnRoot(timesteps, time);

        farm.calculatePowerAndThrust();

        logging::WindTurbineApplicationLogger<domain::DomainSetup, domain::BoundarySetup, codegen::KernelInfo, TimingPolicy_T> logger {
            domainSetup, boundarySetup, windFarmConfig, &timing, performance.loggingString(timesteps, time)
        };

        return EXIT_SUCCESS;

    } // main

} // namespace turbine_core

int main(int argc, char** argv) {
    return turbine_core::main(argc, argv);
}
