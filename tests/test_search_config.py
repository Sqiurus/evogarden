"""Acceptance tests for the search configuration."""

from inspect import Parameter, get_annotations, getdoc, signature
from unittest.mock import Mock, patch

from nose.tools import assert_equal, assert_is, assert_raises_regex, assert_regex
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold

import evogarden as eg


class TestSearchConfig:
    def setUp(self):
        self.components = {
            "estimator": Ridge(),
            "search_space": {"alpha": eg.Categorical([0.1, 1.0])},
            "validation": KFold(n_splits=3),
            "fitness": mean_squared_error,
        }

    def test_preserves_the_four_named_components(self):
        config = eg.SearchConfig(**self.components)

        for name, component in self.components.items():
            assert_is(getattr(config, name), component)

    def test_each_component_has_a_type_or_a_documented_contract(self):
        annotations = get_annotations(eg.SearchConfig)
        parameters = signature(eg.SearchConfig).parameters
        docs = "\n".join(
            getdoc(obj) or "" for obj in (eg.SearchConfig, eg.SearchConfig.__init__)
        )

        for name in self.components:
            if name in annotations:
                continue
            if name in parameters and parameters[name].annotation is not Parameter.empty:
                continue
            assert_regex(
                docs, rf"\b{name}\b[ \t]*(?:[:(-][ \t]*)?\w",
                f"Missing type or contract for {name}",
            )

    def test_instances_keep_their_own_search_spaces(self):
        first = eg.SearchConfig(**self.components)
        other_components = self.components | {"search_space": {"alpha": eg.Real(1, 10)}}
        second = eg.SearchConfig(**other_components)

        assert_equal(first.search_space, {"alpha": eg.Categorical([0.1, 1.0])})
        assert_equal(second.search_space, {"alpha": eg.Real(1, 10)})

    def test_rejects_positional_arguments(self):
        with assert_raises_regex(TypeError, "positional"):
            eg.SearchConfig(*self.components.values())

    def test_identifies_each_missing_component(self):
        for name in self.components:
            remaining = self.components.copy()
            del remaining[name]

            with assert_raises_regex(TypeError, rf"required.*\b{name}\b"):
                eg.SearchConfig(**remaining)

    def test_rejects_none_for_each_component(self):
        for name in self.components:
            with assert_raises_regex(ValueError, rf"\b{name}\b.*\bNone\b"):
                eg.SearchConfig(**(self.components | {name: None}))

    def test_rejects_an_empty_search_space(self):
        with assert_raises_regex(ValueError, r"search_space.*at least one parameter"):
            eg.SearchConfig(**(self.components | {"search_space": {}}))

    def test_identifies_a_parameter_without_an_explicit_domain(self):
        space = {"fit_intercept": eg.Boolean(), "alpha": [0.1, 1.0]}
        with assert_raises_regex(ValueError, "alpha"):
            eg.SearchConfig(**(self.components | {"search_space": space}))

    def test_creation_does_not_train_or_evaluate_candidates(self):
        fitness = Mock(wraps=mean_squared_error)
        with (
            patch.object(Ridge, "fit", autospec=True) as fit,
            patch.object(KFold, "split", autospec=True) as split,
        ):
            eg.SearchConfig(**(self.components | {"fitness": fitness}))

        fit.assert_not_called()
        split.assert_not_called()
        fitness.assert_not_called()
