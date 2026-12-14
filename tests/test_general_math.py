"""Unit and verification tests for CROP's multi-domain High School -> PhD deterministic math kernel."""

from __future__ import annotations

from src.kernel.general_math import can_handle_general_math, solve_general_math


def test_algebra_solve_and_factor() -> None:
    """Verify exact root checking and algebraic factorization."""
    res_eq = solve_general_math("solve x^2 - 5*x + 6 = 0")
    assert res_eq["status"] == "solved"
    assert res_eq["domain"] == "algebra"
    assert set(res_eq["verified_roots"]) == {"2", "3"}

    res_fac = solve_general_math("factor x^3 - 6*x^2 + 11*x - 6")
    assert res_fac["status"] == "solved"
    for root_fac in ("(x - 1)", "(x - 2)", "(x - 3)"):
        assert root_fac in res_fac["spec_summary"]

    res_sys = solve_general_math("solve x + y = 5, x - y = 1")
    assert res_sys["status"] == "solved"
    assert "x = 3" in res_sys["spec_summary"]
    assert "y = 2" in res_sys["spec_summary"]


def test_calculus_derivative_integral_limit() -> None:
    """Verify symbolic differentiation, definite/indefinite integration, and limits."""
    deriv = solve_general_math("derivative of x^3 * sin(x)")
    assert deriv["status"] == "solved"
    assert deriv["domain"] == "calculus"
    assert "cos" in deriv["spec_summary"]

    indef = solve_general_math("integral of x * exp(x)")
    assert indef["status"] == "solved"
    assert "exp(x)" in indef["spec_summary"]

    def_int = solve_general_math("integral of sin(x) from 0 to pi")
    assert def_int["status"] == "solved"
    assert "= 2" in def_int["spec_summary"]

    lim = solve_general_math("limit of sin(x) / x as x approaches 0")
    assert lim["status"] == "solved"
    assert "= 1" in lim["spec_summary"]


def test_linear_algebra_exact_matrix_ops() -> None:
    """Verify exact eigenvalues, determinant, rank, and inverse."""
    eig = solve_general_math("eigenvalues of [[2, 1], [1, 2]]")
    assert eig["status"] == "solved"
    assert eig["domain"] == "linear_algebra"
    assert "3" in eig["explanation"] and "1" in eig["explanation"]

    det = solve_general_math("determinant of [[3, 1], [2, 4]]")
    assert det["status"] == "solved"
    assert "10" in det["spec_summary"]

    rk = solve_general_math("rank of [[1, 2], [2, 4]]")
    assert rk["status"] == "solved"
    assert "1" in rk["spec_summary"]


def test_number_theory_and_counterexamples() -> None:
    """Verify deterministic primality, Euler totient, and Euler polynomial refutation."""
    p_true = solve_general_math("is 104729 prime?")
    assert p_true["status"] == "proved"

    tot = solve_general_math("totient of 36")
    assert tot["status"] == "solved"
    assert "12" in tot["spec_summary"]

    euler = solve_general_math("for all integers n >= 1, is n^2 + n + 41 prime?")
    assert euler["status"] == "disproved"
    assert "n = 40" in euler["witness"]


def test_real_analysis_prover_and_50dp_refuter() -> None:
    """Verify symbolic proofs (AM-GM, exp, x+1/x) and 50-digit real counterexamples."""
    r1 = solve_general_math("For all real x > 0, is x + 1/x >= 2?")
    assert r1["status"] == "proved"

    r2 = solve_general_math("For all real a > 0, b > 0, is (a + b)/2 >= sqrt(a*b)?")
    assert r2["status"] == "proved"

    r3 = solve_general_math("For all real x, is exp(x) >= 1 + x?")
    assert r3["status"] == "proved"

    r_false = solve_general_math("For all real x, is x^2 >= x?")
    assert r_false["status"] == "disproved"
    assert float(r_false["margin_50dp"]) > 1e-6


def test_can_handle_general_math_routing_boundary() -> None:
    """Graph-theory queries must stay routed to CROP's graph kernel, not scalar math."""
    assert not can_handle_general_math("Is the spectral radius at most the square root of the number of edges?")
    assert can_handle_general_math("derivative of x^3 * sin(x)")
    assert can_handle_general_math("solve ode y' = 2*y")
    assert can_handle_general_math("gradient of x^2*y + y^3")
    assert can_handle_general_math("choose(10, 3)")


def test_ode_gradient_and_combinatorics() -> None:
    """Verify differential equations, multivariable gradients, and exact combinatorics."""
    ode_res = solve_general_math("solve ode y' = 2*y")
    assert ode_res["status"] == "solved"
    assert ode_res["domain"] == "differential_equations"
    assert "exp(2*x)" in ode_res["spec_summary"]

    grad_res = solve_general_math("gradient of x^2*y + y^3")
    assert grad_res["status"] == "solved"
    assert grad_res["domain"] == "calculus"
    assert "2*x*y" in grad_res["spec_summary"]
    assert "x**2 + 3*y**2" in grad_res["spec_summary"]

    comb_res = solve_general_math("choose(10, 3)")
    assert comb_res["status"] == "solved"
    assert comb_res["domain"] == "combinatorics"
    assert "= 120" in comb_res["spec_summary"]

    fact_res = solve_general_math("factorial(6)")
    assert fact_res["status"] == "solved"
    assert "= 720" in fact_res["spec_summary"]


def test_plotting_and_inline_widgets() -> None:
    """Verify 2D function plotting and automatic inline widget generation."""
    plot_res = solve_general_math("plot sin(x) * exp(-x/5) from 0 to 10")
    assert plot_res["status"] == "solved"
    assert plot_res["domain"] == "plotting"
    w_plot = plot_res["widgets"][0]
    assert w_plot["type"] == "function_plot"
    assert w_plot["x_range"] == [0.0, 10.0]
    assert len(w_plot["series"][0]["segments"]) >= 1
    assert len(w_plot["series"][0]["segments"][0]) >= 50

    solve_res = solve_general_math("solve x^2 - 5*x + 6 = 0")
    assert solve_res["widgets"][0]["type"] == "function_plot"
    assert len(solve_res["widgets"][0]["markers"]) == 2

    def_int = solve_general_math("integral of sin(x) from 0 to pi")
    assert def_int["widgets"][0]["type"] == "function_plot"
    assert def_int["widgets"][0]["shade"] is not None

    deriv = solve_general_math("derivative of x^3 * sin(x)")
    assert deriv["widgets"][0]["type"] == "function_plot"
    assert len(deriv["widgets"][0]["series"]) == 2

    eig = solve_general_math("eigenvalues of [[2, 1], [1, 2]]")
    assert eig["widgets"][0]["type"] == "spectrum_chart"
    assert eig["widgets"][0]["values"] == [3.0, 1.0]

    ineq = solve_general_math("For all real x, is x^2 >= x?")
    assert ineq["widgets"][0]["type"] == "function_plot"
    assert len(ineq["widgets"][0]["markers"]) == 1

    contour = solve_general_math("plot x^2 + y^2 from -2 to 2")
    assert contour["domain"] == "plotting"
    assert contour["widgets"][0]["type"] == "contour_plot"
    assert len(contour["widgets"][0]["grid"]) == 34

    region = solve_general_math("plot y >= x^2 from -3 to 3")
    assert region["domain"] == "plotting"
    assert region["widgets"][0]["type"] == "region_plot"
    assert len(region["widgets"][0]["mask"]) == 42
    assert len(region["widgets"][0]["boundary_segments"]) >= 1
