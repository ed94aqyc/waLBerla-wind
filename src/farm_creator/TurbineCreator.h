
#pragma once

#ifndef TURBINECORE_TURBINECREATOR_H
#define TURBINECORE_TURBINECREATOR_H

#include <vector>

#include "wind_turbine_core/ProjectDefines.h"

#include "component/Component.h"

namespace turbine_core {

    namespace creator {

        template <typename Topology_T>
        class TurbineCreator {

        public:

            HOST_PREFIX TurbineCreator() {}

            HOST_PREFIX void createGeometry( std::vector<std::shared_ptr<Topology_T>> & turbines) const {
                doCreateGeometry(turbines);
            }

            HOST_PREFIX void initialiseForceAndControlModel( std::vector<std::shared_ptr<Topology_T>> & turbines, const std::vector<AABB> & turbineAABBs,
                                                             const std::shared_ptr<domain::TurbineDomain> & domain,
                                                             std::vector<bool> &isControlled,
                                                             std::vector <uint_t> &nPointsComponents,
                                                             std::vector <uint_t> &nComponents,
                                                             std::vector <uint_t> &nPointsComponentsForSpread) const {
                doInitialiseForceAndControlModel(turbines, turbineAABBs, domain, isControlled, nPointsComponents,
                                                 nComponents, nPointsComponentsForSpread);
            }

            HOST_PREFIX ~TurbineCreator() {}

            //! Keep every turbine on every process, instead of only on the processes whose blocks intersect the
            //! turbine at start-up. Needed if blocks can migrate between processes later (load balancing in a
            //! blockforest refresh). Processes without turbine blocks then update the turbine geometry redundantly
            //! but do not take part in the turbine communication.
            HOST_PREFIX void keepTurbinesOnAllProcesses( const bool keep ) { keepTurbinesOnAllProcesses_ = keep; }

        protected:

            bool keepTurbinesOnAllProcesses_{false};

        private:

            HOST_PREFIX virtual void doCreateGeometry( std::vector<std::shared_ptr<Topology_T>> & turbines)  const = 0;
            HOST_PREFIX virtual void doInitialiseForceAndControlModel( std::vector<std::shared_ptr<Topology_T>> & turbines,
                                                                       const std::vector<AABB> & turbineAABBs,
                                                                       const std::shared_ptr<domain::TurbineDomain> & domain,
                                                                       std::vector<bool> &isControlled,
                                                                       std::vector <uint_t> &nPointsComponents,
                                                                       std::vector <uint_t> &nComponents,
                                                                       std::vector <uint_t> &nPointsComponentsForSpread) const = 0;

        };

    } // namespace creator

} // namespace turbine_core

#endif //TURBINECORE_TURBINECREATOR_H
