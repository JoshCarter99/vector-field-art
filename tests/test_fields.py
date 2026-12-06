import numpy as np
import pytest

from vector_field_art.fields import FieldExpressionError, evaluate_expression


def test_broadcasts_constants_and_evaluates_vector_arithmetic():
    x = np.array([-1.0, 0.0, 1.0])
    y = np.array([0.5, 0.25, 0.0])
    np.testing.assert_allclose(evaluate_expression("2", x, y), np.full(3, 2.0))
    np.testing.assert_allclose(evaluate_expression("sqrt(x*x + y*y)", x, y), np.hypot(x, y))
    np.testing.assert_allclose(
        evaluate_expression("0.7 + 0.3*cos(pi*x)*cos(pi*y)", x, y),
        0.7 + 0.3 * np.cos(np.pi * x) * np.cos(np.pi * y),
    )


def test_supports_broadcast_coordinates_and_returns_independent_array():
    x = np.array([[-1.0], [1.0]])
    result = evaluate_expression("x+y", x, np.array([0.0, 1.0, 2.0]))
    np.testing.assert_array_equal(result, [[-1, 0, 1], [1, 2, 3]])
    result[0, 0] = 100
    assert x[0, 0] == -1


@pytest.mark.parametrize(
    "expression",
    [
        "__import__('os')",
        "x.__class__",
        "x[0]",
        "[x for x in y]",
        "(lambda: 1)()",
        "True",
        "'hello'",
        "x < y",
        "x and y",
        "np.sin(x)",
        "sin(x=1)",
        "sin(x,y)",
        "unknown",
        "x%2",
        "{1:2}",
        "sum(x)",
        "sin(*x)",
    ],
)
def test_rejects_python_features_outside_expression_language(expression):
    with pytest.raises(FieldExpressionError):
        evaluate_expression(expression, np.array([0.5]), np.array([0.1]))


@pytest.mark.parametrize("expression", ["1/x", "sqrt(x)", "log(x)"])
def test_domain_errors_report_sample_indices(expression):
    x = np.array([1.0, -1.0, 0.0])
    with pytest.raises(FieldExpressionError) as error:
        evaluate_expression(expression, x, x)
    assert error.value.indices
    assert 0 not in error.value.indices


@pytest.mark.parametrize("expression", ["2**17", "2**(2**5)", "exp(1000)", "1e309", "1000001"])
def test_numeric_resource_limits(expression):
    with pytest.raises(FieldExpressionError):
        evaluate_expression(expression, np.array([1.0]), np.array([1.0]))


def test_expression_resource_limits_and_invalid_inputs():
    for expr in ("+" * 30 + "1", "+".join(["x"] * 70), "1" * 501, "9" * 400, "", "x+"):
        with pytest.raises(FieldExpressionError):
            evaluate_expression(expr, np.array([1.0]), np.array([1.0]))
    with pytest.raises(FieldExpressionError):
        evaluate_expression("1", np.ones(5001), np.ones(5001))
    with pytest.raises(FieldExpressionError):
        evaluate_expression("1", np.array([np.nan]), np.array([0.0]))
    with pytest.raises(FieldExpressionError):
        evaluate_expression("1", np.ones(2), np.ones(3))


def test_array_exponents_and_approved_functions():
    x = np.array([0.0, 0.5, 1.0])
    np.testing.assert_allclose(evaluate_expression("2**x", x, x), 2**x)
    np.testing.assert_allclose(
        evaluate_expression("maximum(abs(-x), minimum(x+1,e))", x, x),
        np.maximum(x, np.minimum(x + 1, np.e)),
    )
