# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Where mcity's ECADStrategy sits among NuRec's MCMC strategies, and which base decisions it answers."""

import unittest

from unittest.mock import MagicMock

from nurec.models.gaussians.strategies.ecad import ECADStrategy
from nurec.models.gaussians.strategies.mcmc import BaseMCMCStrategy, MCMCStrategy, TamingGSMCMCStrategy


class ECADStrategyClassTest(unittest.TestCase):
    def test_sits_on_the_shared_mcmc_base(self) -> None:
        # beside MCMCStrategy and TamingGSMCMCStrategy, as NuRec adds its own methods
        self.assertTrue(issubclass(ECADStrategy, BaseMCMCStrategy))
        self.assertFalse(issubclass(ECADStrategy, MCMCStrategy))
        self.assertFalse(issubclass(ECADStrategy, TamingGSMCMCStrategy))

    def test_answers_every_base_decision(self) -> None:
        # A decision NuRec adds to BaseMCMCStrategy leaves ECAD abstract, and it can no longer be built: answer it
        # for ECAD on purpose (see "BaseMCMCStrategy's decisions" in ecad.py).
        self.assertEqual(ECADStrategy.__abstractmethods__, frozenset())

    def test_shared_pool_decisions_raise(self) -> None:
        strategy = object.__new__(ECADStrategy)  # these decisions read no state
        pool = MagicMock()
        calls = {
            "_co_scheduled_source_weights": lambda: strategy._co_scheduled_source_weights((), pool),
            "_validate_reindex_values": lambda: strategy._validate_reindex_values(None),
            "_relocate_shared_pool": lambda: strategy._relocate_shared_pool(pool, None),
            "_validate_addition_weights": lambda: strategy._validate_addition_weights(None),
            "_add_shared_pool": lambda: strategy._add_shared_pool(pool, 1, None, None),
        }
        for hook, call in calls.items():
            with self.subTest(hook=hook), self.assertRaisesRegex(RuntimeError, f"ECADStrategy.{hook}: .*shared-pool"):
                call()


if __name__ == "__main__":
    unittest.main()
