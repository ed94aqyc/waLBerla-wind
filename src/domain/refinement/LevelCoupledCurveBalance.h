//======================================================================================================================
//
//  This file is part of waLBerla. waLBerla is free software: you can
//  redistribute it and/or modify it under the terms of the GNU General Public
//  License as published by the Free Software Foundation, either version 3 of
//  the License, or (at your option) any later version.
//
//  waLBerla is distributed in the hope that it will be useful, but WITHOUT
//  ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or
//  FITNESS FOR A PARTICULAR PURPOSE.  See the GNU General Public License
//  for more details.
//
//  You should have received a copy of the GNU General Public License along
//  with waLBerla (see COPYING.txt). If not, see <http://www.gnu.org/licenses/>.
//
//! \file LevelCoupledCurveBalance.h
//
//======================================================================================================================

#pragma once

#include <algorithm>
#include <numeric>
#include <set>
#include <utility>
#include <vector>

#include <blockforest/BlockID.h>
#include <blockforest/PhantomBlock.h>
#include <blockforest/PhantomBlockForest.h>
#include <blockforest/loadbalancing/DynamicCurve.h>
#include <blockforest/loadbalancing/NoPhantomData.h>
#include <core/DataTypes.h>
#include <core/debug/CheckFunctions.h>
#include <core/mpi/BufferDataTypeExtensions.h>
#include <core/mpi/Gatherv.h>
#include <core/mpi/MPIManager.h>
#include <core/mpi/RecvBuffer.h>
#include <core/mpi/SendBuffer.h>

namespace turbine_core {

    namespace refinement {

        //! Levelwise Hilbert curve load balancing for `BlockForest::refresh()` that also balances the total work.
        //!
        //! Like `DynamicCurveBalance<NoPhantomData>(hilbert = true, allGather = true, levelwise = true)`, every process
        //! gets floor(n_l / P) or floor(n_l / P) + 1 of the n_l blocks of level l, and consecutive blocks along the
        //! Hilbert curve of a level stay on the same process. DynamicCurveBalance gives the extra blocks of every level
        //! to processes 0, 1, 2, ..., so the processes with an extra coarse block are the same as those with an extra
        //! fine block. Here, the levels are handled from the finest to the coarsest, and the extra blocks of a level
        //! go to the processes with the smallest work so far, counting a block of level l as 2^l (the number of its
        //! updates per coarse time step).
        //!
        //! Example: 65 + 56 blocks on 64 processes. DynamicCurveBalance: process 0 has 2 coarse + 1 fine blocks
        //! (work 4). Here: processes 0-55 have 1 + 1 (work 3), process 56 has 2 + 0 (work 2), 57-63 have 1 + 0.
        //!
        //! Only for blocks without weights (all blocks of a level cost the same).
        class LevelCoupledCurveBalance {
        public:
            using uint_t = walberla::uint_t;
            using BlockID = walberla::blockforest::BlockID;
            using PhantomBlock = walberla::blockforest::PhantomBlock;
            using PhantomBlockForest = walberla::blockforest::PhantomBlockForest;

            bool operator()(std::vector<std::pair<const PhantomBlock *, uint_t>> & targetProcess,
                            std::set<uint_t> & processesToRecvFrom,
                            const PhantomBlockForest & phantomForest, const uint_t iteration) const {

                // 1. Order of the blocks along the Hilbert curve of their level: DynamicCurveBalance assigns
                //    consecutive curve segments to processes 0, 1, 2, ...
                std::set<uint_t> curveSenders;
                curveBalance_(targetProcess, curveSenders, phantomForest, iteration);

                // 2. Gather (block ID, level, curve target) of all blocks
                std::vector<BlockID> ids;
                std::vector<uint_t> levels;
                std::vector<uint_t> curveTargets;
                ids.reserve(targetProcess.size());
                levels.reserve(targetProcess.size());
                curveTargets.reserve(targetProcess.size());
                for (const auto & t: targetProcess) {
                    ids.push_back(t.first->getId());
                    levels.push_back(t.first->getLevel());
                    curveTargets.push_back(t.second);
                }

                walberla::mpi::SendBuffer sendBuffer;
                walberla::mpi::RecvBuffer recvBuffer;
                sendBuffer << ids << levels << curveTargets;
                walberla::mpi::allGathervBuffer(sendBuffer, recvBuffer);

                const uint_t processes = uint_t(walberla::mpi::MPIManager::instance()->numProcesses());
                const uint_t rank = phantomForest.getBlockForest().getProcess();
                const uint_t numLevels = phantomForest.getNumberOfLevels();

                struct Entry {
                    uint_t curveTarget;
                    BlockID id;
                    uint_t source;
                    uint_t index;
                };
                std::vector<std::vector<Entry>> blocksPerLevel(numLevels);

                for (uint_t p = 0; p < processes; ++p) {
                    std::vector<BlockID> pIds;
                    std::vector<uint_t> pLevels;
                    std::vector<uint_t> pTargets;
                    recvBuffer >> pIds >> pLevels >> pTargets;
                    WALBERLA_CHECK_EQUAL(pIds.size(), pLevels.size())
                    WALBERLA_CHECK_EQUAL(pIds.size(), pTargets.size())
                    for (uint_t i = 0; i < pIds.size(); ++i) {
                        WALBERLA_CHECK_LESS(pLevels[i], numLevels)
                        blocksPerLevel[pLevels[i]].push_back(Entry{pTargets[i], pIds[i], p, i});
                    }
                }

                // 3. Number of blocks per process and level, from the finest level to the coarsest. All processes
                //    compute the same result from the same data.
                std::vector<uint_t> work(processes, 0);
                std::vector<uint_t> order(processes);

                for (uint_t l = numLevels; l-- > 0;) {
                    auto & blocks = blocksPerLevel[l];
                    std::sort(blocks.begin(), blocks.end(), [](const Entry & a, const Entry & b) {
                        if (a.curveTarget != b.curveTarget) return a.curveTarget < b.curveTarget;
                        return a.id < b.id;
                    });

                    const uint_t base = uint_t(blocks.size()) / processes;
                    const uint_t rest = uint_t(blocks.size()) % processes;

                    std::iota(order.begin(), order.end(), uint_t(0));
                    std::stable_sort(order.begin(), order.end(),
                                     [&work](const uint_t a, const uint_t b) { return work[a] < work[b]; });
                    std::vector<uint_t> count(processes, base);
                    for (uint_t i = 0; i < rest; ++i) {
                        ++count[order[i]];
                    }

                    // consecutive curve segments to processes 0, 1, 2, ...
                    uint_t c = 0;
                    for (uint_t p = 0; p < processes; ++p) {
                        for (uint_t j = 0; j < count[p]; ++j, ++c) {
                            const Entry & e = blocks[c];
                            if (e.source == rank) {
                                targetProcess[e.index].second = p;
                            }
                            if (p == rank) {
                                processesToRecvFrom.insert(e.source);
                            }
                        }
                        work[p] += count[p] * (uint_t(1) << l);
                    }
                    WALBERLA_CHECK_EQUAL(c, blocks.size())
                }

                return false;
            }

        private:
            walberla::blockforest::DynamicCurveBalance<walberla::blockforest::NoPhantomData> curveBalance_{true, true, true};
        };

    } // namespace refinement

} // namespace turbine_core
