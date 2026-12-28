"""Acceptance tests for configuration compatibility at build time (issue #6)."""

from copy import copy, deepcopy
from functools import partial
from math import inf, nan
from unittest.mock import Mock, create_autospec, patch

from deap import algorithms
from nose.tools import (
    assert_equal,
    assert_in,
    assert_is,
    assert_is_instance,
    assert_raises,
    assert_regex,
)
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline

import evogarden as eg


class TestBuildCompatibility:
    def setUp(self):
        self.builder = eg.SearchConfig(
            estimator=Ridge(),
            search_space={"alpha": eg.Categorical([0.1, 1.0])},
            validation=KFold(n_splits=3),
            fitness=mean_squared_error,
        )

    def _assert_rejected(self, error, component, guidance):
        """Check the exception, offending component and expected correction."""
        expected = f"build() should raise {error.__name__} for {component}"
        with assert_raises((TypeError, ValueError), msg=expected) as caught:
            self.builder.build()

        assert_is_instance(caught.exception, error)
        message = str(caught.exception).lower()
        assert_in(component, message)
        assert_regex(message, guidance)

    def test_minimum_counts_build_without_running_the_search(self):
        fitness = create_autospec(mean_squared_error)
        algorithm = create_autospec(algorithms.eaSimple)
        constraint, callback = Mock(), Mock()
        self.builder.fitness = fitness
        self.builder.with_parameters(population_size=1, generations=1)
        self.builder.with_algorithm(algorithm)
        self.builder.with_constraints([constraint]).with_callbacks([callback])

        with (
            patch.object(Ridge, "fit", autospec=True) as fit,
            patch.object(KFold, "split", autospec=True) as split,
            patch.object(eg.DeapGenome, "individual", autospec=True) as sample,
        ):
            search = self.builder.build()

        assert_equal((search.population_size, search.generations), (1, 1))
        for operation in (fit, split, sample, fitness, constraint, callback, algorithm):
            operation.assert_not_called()

    def test_accepts_nested_parameters_and_a_separately_declared_matching_genome(self):
        self.builder.estimator = Pipeline([("model", Ridge())])
        self.builder.search_space = {
            "model__alpha": eg.LogReal(0.01, 1),
            "model__fit_intercept": eg.Boolean(),
        }
        genome = eg.DeapGenome(deepcopy(self.builder.search_space))

        search = self.builder.with_genome(genome).build()

        assert_is(search.genome, genome)
        assert_equal(search.search_space, self.builder.search_space)

    def test_rejects_an_estimator_without_a_parameter_contract(self):
        self.builder.estimator = object()
        self._assert_rejected(
            TypeError, "estimator", r"get_params|scikit.learn|sklearn|baseestimator"
        )

    def test_rejects_an_unknown_parameter_on_a_known_pipeline_step(self):
        self.builder.estimator = Pipeline([("model", Ridge())])
        self.builder.search_space = {"model__alhpa": eg.Real(0.1, 1)}
        self._assert_rejected(
            ValueError, "model__alhpa", r"get_params|model__alpha|\bvalid parameters"
        )

    def test_rejects_a_non_mapping_before_it_can_be_converted_to_a_dict(self):
        self.builder.search_space = [("alpha", eg.Real(0.1, 1))]
        self._assert_rejected(TypeError, "search_space", r"mapping|dict")

    def test_rejects_an_empty_search_space_at_build_time(self):
        self.builder.search_space.clear()
        self._assert_rejected(ValueError, "search_space", r"at least one|non.empty")

    def test_rejects_an_untyped_replacement_domain(self):
        self.builder.search_space["alpha"] = [0.1, 1.0]
        self._assert_rejected(TypeError, "alpha", r"categorical|typed domain")

    def test_rechecks_a_categorical_domain_whose_choices_were_cleared(self):
        self.builder.search_space["alpha"].choices.clear()
        self._assert_rejected(ValueError, "alpha", r"at least one|non.empty|add a")

    def test_validation_must_supply_a_cross_validator(self):
        self.builder.validation = object()
        self._assert_rejected(TypeError, "validation", r"split|cross.?validator")

    def test_validation_must_provide_a_callable_split_method(self):
        self.builder.validation.split = None
        self._assert_rejected(
            TypeError, "validation", r"callable|method|cross.?validator"
        )

    def test_fitness_must_be_callable(self):
        self.builder.fitness = "mean_squared_error"
        self._assert_rejected(TypeError, "fitness", r"callable|function")

    def test_fitness_must_accept_targets_and_predictions(self):
        self.builder.fitness = lambda y_true: 0.0
        self._assert_rejected(TypeError, "fitness", r"y_pred|prediction|\b(two|2)\b")

    def test_checks_every_constraint_without_executing_it(self):
        constraint = Mock()
        self.builder.with_constraints([constraint, 42])
        self._assert_rejected(TypeError, "constraint", r"callable|function")
        constraint.assert_not_called()

    def test_checks_every_callback_without_executing_it(self):
        callback = Mock()
        self.builder.with_callbacks([callback, "log"])
        self._assert_rejected(TypeError, "callback", r"callable|function")
        callback.assert_not_called()

    def test_rechecks_count_types_even_after_with_parameters(self):
        for name in ("population_size", "generations"):
            self.builder.with_parameters(population_size=8, generations=5)
            for value in (True, 1.5, "2"):
                setattr(self.builder, name, value)
                self._assert_rejected(TypeError, name, r"\bint(eger)?\b")

    def test_rechecks_count_bounds_even_after_with_parameters(self):
        for name in ("population_size", "generations"):
            self.builder.with_parameters(population_size=8, generations=5)
            for value in (0, -1):
                setattr(self.builder, name, value)
                self._assert_rejected(
                    ValueError, name, r"positive|at least (one|1)|>\s*0|>=\s*1"
                )

    def test_ea_simple_accepts_both_probability_endpoints(self):
        # eaSimple applies crossover and mutation independently.
        for p in (0.0, 1.0):
            algorithm = partial(algorithms.eaSimple, cxpb=p, mutpb=p)
            search = self.builder.with_algorithm(algorithm).build()
            assert_is(search.algorithm, algorithm)

    def _check_probability(self, name, values, error, guidance):
        for value in values:
            probabilities = {"cxpb": 0.5, "mutpb": 0.2} | {name: value}
            algorithm = partial(algorithms.eaSimple, **probabilities)
            self.builder.with_algorithm(algorithm)
            self._assert_rejected(error, name, guidance)

    def test_rejects_non_numeric_probabilities_declared_on_the_algorithm(self):
        for name in ("cxpb", "mutpb"):
            self._check_probability(
                name, (True, "0.5"), TypeError, r"real|float|number|numeric"
            )

    def test_rejects_probabilities_outside_the_closed_unit_interval(self):
        for name in ("cxpb", "mutpb"):
            self._check_probability(
                name, (-0.01, 1.01, nan, inf), ValueError, r"\b0\b.*\b1\b|finite"
            )

    def test_rejects_a_genome_with_different_parameter_names_without_sampling(self):
        self.builder.with_genome(eg.DeapGenome({"fit_intercept": eg.Boolean()}))
        with patch.object(eg.DeapGenome, "individual", autospec=True) as sample:
            self._assert_rejected(ValueError, "genome", r"alpha|\bmatch|\bsame|align")
        sample.assert_not_called()

    def test_rejects_a_genome_with_disjoint_domains_for_the_same_parameter(self):
        self.builder.with_genome(eg.DeapGenome({"alpha": eg.Categorical([2.0, 3.0])}))
        self._assert_rejected(ValueError, "genome", r"alpha|\bmatch|\bsame|align")

    def test_failure_preserves_the_configuration_and_allows_a_corrected_retry(self):
        self.builder.with_parameters(population_size=12, generations=3)
        self.builder.with_constraints([Mock()]).with_callbacks([Mock()])
        original = self.builder.build()
        space = self.builder.search_space
        space["alhpa"] = eg.Real(0.1, 1)
        before = copy(self.builder)
        before.search_space = deepcopy(space)
        params = self.builder.estimator.get_params()

        self._assert_rejected(
            ValueError, "alhpa", r"get_params|\balpha\b|\bvalid parameters"
        )

        assert_equal(self.builder, before)
        assert_is(self.builder.search_space, space)
        assert_equal(self.builder.estimator.get_params(), params)
        del space["alhpa"]
        search = self.builder.build()
        assert_equal(search.search_space, original.search_space)
        assert_equal((search.population_size, search.generations), (12, 3))
