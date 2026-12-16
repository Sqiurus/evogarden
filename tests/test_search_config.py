"""Acceptance tests for the four components of a search."""

from collections.abc import MutableMapping, MutableSequence, MutableSet
from inspect import Parameter, get_annotations, getdoc, signature
from unittest.mock import patch

from nose.tools import assert_equal, assert_is, assert_is_not, assert_regex
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold


class TestSearchConfig:
    def setUp(self):
        from evogarden import SearchConfig

        self.config_type = SearchConfig
        self.components = {
            "estimator": Ridge(),
            "search_space": {"alpha": [0.1, 1.0]},
            "validation": KFold(n_splits=3),
            "fitness": mean_squared_error,
        }

    def test_preserves_the_four_named_components(self):
        config = self.config_type(**self.components)

        assert_is(config.estimator, self.components["estimator"])
        assert_equal(config.search_space, {"alpha": [0.1, 1.0]})
        assert_is(config.validation, self.components["validation"])
        assert_is(config.fitness, self.components["fitness"])

    def test_creation_does_not_train_the_estimator(self):
        with patch.object(Ridge, "fit", autospec=True) as fit:
            self.config_type(**self.components)

        fit.assert_not_called()

    def test_each_component_has_a_type_or_a_documented_contract(self):
        annotations = get_annotations(self.config_type)
        parameters = signature(self.config_type).parameters
        docs = "\n".join(
            getdoc(obj) or "" for obj in (self.config_type, self.config_type.__init__)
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
        first = self.config_type(**self.components)
        other_components = self.components | {"search_space": {"alpha": [10.0]}}
        second = self.config_type(**other_components)

        assert_equal(first.search_space, {"alpha": [0.1, 1.0]})
        assert_equal(second.search_space, {"alpha": [10.0]})

    def test_mutable_defaults_are_not_shared_between_instances(self):
        defaults = {
            name
            for name, param in signature(self.config_type).parameters.items()
            if param.default is not Parameter.empty
        }
        required = {k: v for k, v in self.components.items() if k not in defaults}
        first = self.config_type(**required)
        second = self.config_type(**required)

        for name in defaults:
            value = getattr(first, name, None)
            if isinstance(value, (MutableMapping, MutableSequence, MutableSet)):
                assert_is_not(value, getattr(second, name), f"Shared default for {name}")
