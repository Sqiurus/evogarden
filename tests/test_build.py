"""Acceptance tests for building a genetic search from SearchConfig."""

import random
from collections.abc import MutableMapping, MutableSequence, MutableSet
from inspect import getdoc
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from nose.tools import (
    assert_equal,
    assert_is,
    assert_is_instance,
    assert_is_not,
    assert_regex,
)
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold

import evogarden as eg


class TestBuild:
    def setUp(self):
        self.builder = eg.SearchConfig(
            estimator=Ridge(fit_intercept=False),
            search_space={"alpha": [0.5, 2.0]},
            validation=KFold(n_splits=3),
            fitness=Mock(wraps=mean_squared_error),
        )

    def test_returns_a_genetic_search_with_the_configured_components(self):
        search = self.builder.build()

        assert_is_instance(search, eg.GeneticSearchCV)
        assert_is(search.estimator, self.builder.estimator)
        assert_equal(list(search.search_space["alpha"]), [0.5, 2.0])
        assert_is(search.validation, self.builder.validation)
        assert_is(search.fitness, self.builder.fitness)

    def test_applies_the_documented_evolution_defaults(self):
        search = self.builder.build()
        readme = Path(__file__).resolve().parents[1] / "README.md"
        docs = "\n".join(
            (
                readme.read_text(encoding="utf-8"),
                getdoc(eg.SearchConfig) or "",
                getdoc(self.builder.build) or "",
                getdoc(eg.GeneticSearchCV) or "",
                getdoc(eg.GeneticSearchCV.__init__) or "",
            )
        )

        for name, default in (("population_size", 8), ("generations", 5)):
            assert_equal(getattr(search, name), default)
            assert_regex(
                docs,
                rf"\b{name}\b\D*\b{default}\b",
                f"Document the default {name}={default} in the API or README",
            )

    def test_starts_without_constraints_or_callbacks(self):
        search = self.builder.build()

        assert_equal(len(search.constraints), 0)
        assert_equal(len(search.callbacks), 0)

    def test_keeps_the_random_state_of_each_call(self):
        first = self.builder.build(random_state=42)
        second = self.builder.build(random_state=0)

        assert_equal(first.random_state, 42)
        assert_equal(second.random_state, 0)

    def test_changes_to_the_builder_do_not_affect_an_existing_search(self):
        search = self.builder.build()

        self.builder.search_space["alpha"].append(10.0)
        self.builder.search_space["solver"] = ["svd"]

        assert_equal(set(search.search_space), {"alpha"})
        assert_equal(list(search.search_space["alpha"]), [0.5, 2.0])

    def test_repeated_builds_return_independent_searches(self):
        first = self.builder.build()
        second = self.builder.build()

        assert_is_not(first, second)
        for left, right in (
            (first.search_space, second.search_space),
            (first.search_space["alpha"], second.search_space["alpha"]),
            (first.constraints, second.constraints),
            (first.callbacks, second.callbacks),
        ):
            if isinstance(left, (MutableMapping, MutableSequence, MutableSet)):
                assert_is_not(left, right)

    def test_build_does_not_train_or_evaluate_candidates(self):
        with (
            patch.object(Ridge, "fit", autospec=True) as fit,
            patch.object(KFold, "split", autospec=True) as split,
        ):
            self.builder.build()

        fit.assert_not_called()
        split.assert_not_called()
        self.builder.fitness.assert_not_called()

    def test_build_does_not_advance_python_or_numpy_random_state(self):
        python_state = random.getstate()
        numpy_state = np.random.get_state()
        try:
            for kwargs in ({}, {"random_state": 42}):
                self.builder.build(**kwargs)

                assert_equal(random.getstate(), python_state)
                np.testing.assert_equal(np.random.get_state(), numpy_state)
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)
