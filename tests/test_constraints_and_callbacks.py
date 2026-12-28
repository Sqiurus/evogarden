"""Acceptance tests for configuring candidate constraints and search callbacks."""

from unittest.mock import Mock

from nose.tools import assert_equal, assert_is
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold

import evogarden as eg


class TestConstraintsAndCallbacks:
    def setUp(self):
        self.builder = eg.SearchConfig(
            estimator=Ridge(),
            search_space={"alpha": eg.LogReal(0.1, 1.0)},
            validation=KFold(n_splits=3),
            fitness=mean_squared_error,
        )
        self.constraint = Mock(name="constraint")
        self.callback = Mock(name="callback")

    def test_with_constraints_copies_the_input_and_returns_the_builder(self):
        constraints = [self.constraint]
        result = self.builder.with_constraints(constraints)
        constraints.clear()

        assert_is(result, self.builder)
        assert_equal(list(self.builder.constraints), [self.constraint])
        assert_equal(list(self.builder.build().constraints), [self.constraint])

    def test_with_callbacks_copies_the_input_and_returns_the_builder(self):
        callbacks = [self.callback]
        result = self.builder.with_callbacks(callbacks)
        callbacks.append(Mock(name="extra_callback"))

        assert_is(result, self.builder)
        assert_equal(list(self.builder.callbacks), [self.callback])
        assert_equal(list(self.builder.build().callbacks), [self.callback])

    def test_build_preserves_the_order_of_both_collections(self):
        other_constraint = Mock(name="other_constraint")
        other_callback = Mock(name="other_callback")
        search = (
            self.builder.with_constraints([other_constraint, self.constraint])
            .with_callbacks([self.callback, other_callback])
            .build()
        )

        assert_equal(list(search.constraints), [other_constraint, self.constraint])
        assert_equal(list(search.callbacks), [self.callback, other_callback])

    def test_replacing_constraints_preserves_callbacks_and_previous_searches(self):
        first = (
            self.builder.with_constraints([self.constraint])
            .with_callbacks([self.callback])
            .build()
        )
        replacement = Mock(name="replacement")
        second = self.builder.with_constraints([replacement]).build()

        assert_equal(list(first.constraints), [self.constraint])
        assert_equal(list(second.constraints), [replacement])
        assert_equal(list(second.callbacks), [self.callback])

    def test_replacing_callbacks_preserves_constraints_and_previous_searches(self):
        first = (
            self.builder.with_callbacks([self.callback])
            .with_constraints([self.constraint])
            .build()
        )
        replacement = Mock(name="replacement")
        second = self.builder.with_callbacks([replacement]).build()

        assert_equal(list(first.callbacks), [self.callback])
        assert_equal(list(second.callbacks), [replacement])
        assert_equal(list(second.constraints), [self.constraint])

    def test_empty_constraints_clear_only_constraints(self):
        self.builder.with_constraints([self.constraint]).with_callbacks([self.callback])
        search = self.builder.with_constraints([]).build()

        assert_equal(len(search.constraints), 0)
        assert_equal(list(search.callbacks), [self.callback])

    def test_empty_callbacks_clear_only_callbacks(self):
        self.builder.with_callbacks([self.callback]).with_constraints([self.constraint])
        search = self.builder.with_callbacks([]).build()

        assert_equal(len(search.callbacks), 0)
        assert_equal(list(search.constraints), [self.constraint])
