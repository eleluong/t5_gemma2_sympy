#!/usr/bin/env python3
"""Single source of truth for the bilingual (EN/VI) K-12 & University SymPy taxonomy.

Orthogonal sampling axes:
- Level (60% K-12 / 40% University): `k12_middle` (18%), `k12_high` (42%), `university` (40%)
- Topic & Sub-topic: 21 structured topics with 3-6 concrete sub-topics each
- Complexity tier: `L1_direct` (25%), `L2_multistep` (35%), `L3_constrained` (25%), `L4_synthesis` (15%)
- Skill: 10 cognitive/symbolic skills tracked independently of topic
- Task: 9 tasks with unified `[task: ... | lang: ...]` header
- Notation style: clean LaTeX, ASCII, Unicode, EN/VI exam phrasing, casual student phrasing
- Mistake / Bug catalogs: realistic K-12 & university errors and 3-tier SymPy bugs
"""

from __future__ import annotations

import random
from typing import Any

# ---------------------------------------------------------------------------
# Axis 1: Education Levels (60% K-12 / 40% University)
# ---------------------------------------------------------------------------
LEVEL_WEIGHTS: dict[str, int] = {
    "k12_middle": 18,
    "k12_high": 42,
    "university": 40,
}

# ---------------------------------------------------------------------------
# Axis 2: Complexity Tiers (mapped to legacy `difficulty` for backward compat)
# ---------------------------------------------------------------------------
COMPLEXITY_WEIGHTS: dict[str, int] = {
    "L1_direct": 20,
    "L2_multistep": 33,
    "L3_constrained": 24,
    "L4_synthesis": 15,
    "L5_extreme": 8,
}

COMPLEXITY_TO_DIFFICULTY: dict[str, str] = {
    "L1_direct": "easy",
    "L2_multistep": "medium",
    "L3_constrained": "hard",
    "L4_synthesis": "hard",
    "L5_extreme": "extreme",
}

COMPLEXITY_DESCRIPTIONS: dict[str, str] = {
    "L1_direct": "1-2 step standard procedure, no hidden traps or domain edge cases.",
    "L2_multistep": "3-5 chained steps combining 2+ concepts (e.g., find derivative -> tangent line -> intersection).",
    "L3_constrained": "Includes domain restrictions, extraneous roots, parameter m/k conditions, or piecewise/boundary cases.",
    "L4_synthesis": "Non-routine modeling, multi-concept word problem, tricky identity, or subtle reasoning error.",
    "L5_extreme": "Olympiad / Putnam / THPT QG Q48-50 / graduate-level multi-stage symbolic problem (parametric optimization with domain/integer filtering, coupled ODEs/IVPs, Lagrange multipliers, 3D analytic geometry, recurrences/generating functions, Diophantine/modular systems, or subtle multi-step proofs).",
}

# ---------------------------------------------------------------------------
# Axis 3: Tasks (9 tasks)
# ---------------------------------------------------------------------------
TASK_WEIGHTS: dict[str, int] = {
    "sympy_solve": 17,
    "sympy_translate": 15,
    "sympy_verify_solution": 15,
    "sympy_fix": 13,
    "sympy_verify_step": 9,
    "sympy_word_problem": 7,
    "word_to_equations": 6,
    "sympy_prove_identity": 5,
    "sympy_latex_to_sympy": 5,
    "sympy_to_math_solution": 6,
    "sympy_explain": 6,
}

MECHANICAL_TASKS = {
    "sympy_solve",
    "sympy_translate",
    "sympy_verify_solution",
    "sympy_fix",
    "sympy_verify_step",
    "sympy_word_problem",
    "sympy_prove_identity",
    "sympy_latex_to_sympy",
}

# Tasks that require high-scrutiny LLM review even in triage mode
HIGH_RISK_REVIEW_TASKS = {
    "sympy_verify_solution",
    "sympy_verify_step",
    "sympy_fix",
    "sympy_prove_identity",
    "sympy_to_math_solution",
    "sympy_explain",
}

# ---------------------------------------------------------------------------
# Axis 4: Topics, Sub-topics, Weights, Legacy Category Mapping & Default Skills
# ---------------------------------------------------------------------------
# Each topic defines:
#   level: primary level (`k12_middle`, `k12_high`, `university`)
#   weight: relative sampling weight within its level
#   legacy_category: maps cleanly to the original 12-category naming where applicable
#   subtopics: concrete problem archetypes to prevent template collapse
#   skills: natural mathematical/symbolic skills for this topic
TOPICS: dict[str, dict[str, Any]] = {
    # --- K-12 Middle (Grades 6-9 / THCS) — 18% total ---
    "k12_arithmetic_ratios": {
        "level": "k12_middle",
        "weight": 15,
        "legacy_category": "algebra_manipulation",
        "subtopics": [
            "fraction_and_rational_eval",
            "percentage_discount_tax",
            "direct_inverse_proportion",
            "ratio_word_problem",
            "simple_compound_interest",
        ],
        "skills": ["compute_symbolic", "model_word_problem"],
    },
    "k12_linear_algebra_basic": {
        "level": "k12_middle",
        "weight": 22,
        "legacy_category": "linear_equation",
        "subtopics": [
            "single_var_linear_eq",
            "linear_inequality_one_var",
            "system_2x2_linear",
            "motion_distance_speed_time",
            "work_rate_and_mixture",
            "age_and_number_word_problem",
        ],
        "skills": ["compute_symbolic", "model_word_problem", "enforce_domain_constraints"],
    },
    "k12_polynomials_factoring": {
        "level": "k12_middle",
        "weight": 18,
        "legacy_category": "algebra_manipulation",
        "subtopics": [
            "algebraic_identities_expand_factor",
            "polynomial_factoring_by_grouping",
            "rational_expr_simplify_with_domain",
            "polynomial_division_remainder",
        ],
        "skills": ["compute_symbolic", "enforce_domain_constraints", "prove_or_counterexample"],
    },
    "k12_quadratics_vieta": {
        "level": "k12_middle",
        "weight": 20,
        "legacy_category": "quadratic_equation",
        "subtopics": [
            "quadratic_roots_discriminant",
            "vieta_symmetric_expressions",
            "biquadratic_substitution",
            "quadratic_parameter_root_condition",
            "quadratic_area_optimization",
        ],
        "skills": ["compute_symbolic", "parametric_reasoning", "model_word_problem"],
    },
    "k12_plane_geometry": {
        "level": "k12_middle",
        "weight": 15,
        "legacy_category": "algebra_manipulation",
        "subtopics": [
            "pythagorean_right_triangle",
            "triangle_circle_area_perimeter",
            "line_equation_slope_intercept",
            "line_intersection_midpoint_distance",
        ],
        "skills": ["geometric_algebraization", "model_word_problem", "compute_symbolic"],
    },
    "k12_number_theory_basic": {
        "level": "k12_middle",
        "weight": 10,
        "legacy_category": "number_theory",
        "subtopics": [
            "gcd_lcm_word_problem",
            "prime_factorization_divisors",
            "divisibility_and_remainder",
            "integer_digit_equation",
        ],
        "skills": ["compute_symbolic", "enforce_domain_constraints", "model_word_problem"],
    },

    # --- K-12 High (Grades 10-12 / THPT) — 42% total ---
    "k12_equations_inequalities": {
        "level": "k12_high",
        "weight": 13,
        "legacy_category": "algebra_manipulation",
        "subtopics": [
            "radical_eq_with_extraneous_check",
            "rational_inequality_sign_table",
            "absolute_value_eq_ineq",
            "quadratic_inequality_parameter_m",
            "nonlinear_system_2x2",
        ],
        "skills": ["enforce_domain_constraints", "parametric_reasoning", "compute_symbolic"],
    },
    "k12_functions_calculus": {
        "level": "k12_high",
        "weight": 15,
        "legacy_category": "derivative",
        "subtopics": [
            "derivative_chain_product_quotient",
            "monotonicity_and_local_extrema",
            "min_max_on_closed_interval",
            "tangent_line_and_slope",
            "vertical_horizontal_asymptotes",
            "parameter_m_extrema_monotonicity",
        ],
        "skills": ["compute_symbolic", "parametric_reasoning", "model_word_problem"],
    },
    "k12_integrals_applications": {
        "level": "k12_high",
        "weight": 12,
        "legacy_category": "definite_integral",
        "subtopics": [
            "indefinite_integral_substitution",
            "indefinite_integral_by_parts",
            "definite_integral_basic",
            "area_between_two_curves",
            "volume_of_revolution",
        ],
        "skills": ["compute_symbolic", "geometric_algebraization"],
    },
    "k12_limits": {
        "level": "k12_high",
        "weight": 8,
        "legacy_category": "limit",
        "subtopics": [
            "indeterminate_0_over_0_factor_conjugate",
            "limit_at_infinity_rational_radical",
            "trig_standard_limit",
            "one_sided_limit_discontinuity",
        ],
        "skills": ["compute_symbolic", "enforce_domain_constraints"],
    },
    "k12_trigonometry": {
        "level": "k12_high",
        "weight": 10,
        "legacy_category": "algebra_manipulation",
        "subtopics": [
            "trig_identity_simplification",
            "basic_trig_equation_period",
            "quadratic_in_sin_cos",
            "law_of_sines_cosines_triangle",
        ],
        "skills": ["compute_symbolic", "prove_or_counterexample", "geometric_algebraization"],
    },
    "k12_exp_log": {
        "level": "k12_high",
        "weight": 11,
        "legacy_category": "algebra_manipulation",
        "subtopics": [
            "log_simplify_change_of_base",
            "exp_equation_substitution",
            "log_equation_domain_check",
            "exp_log_inequality",
            "exponential_growth_decay_word",
        ],
        "skills": ["enforce_domain_constraints", "compute_symbolic", "model_word_problem"],
    },
    "k12_sequences": {
        "level": "k12_high",
        "weight": 7,
        "legacy_category": "series_expansion",
        "subtopics": [
            "arithmetic_progression_nth_sum",
            "geometric_progression_nth_sum",
            "finite_summation_telescoping",
            "infinite_geometric_series",
        ],
        "skills": ["compute_symbolic", "model_word_problem"],
    },
    "k12_combinatorics_prob": {
        "level": "k12_high",
        "weight": 9,
        "legacy_category": "number_theory",
        "subtopics": [
            "permutations_combinations_counting",
            "binomial_theorem_coefficient",
            "classical_probability_cards_balls",
            "conditional_independent_probability",
        ],
        "skills": ["model_word_problem", "compute_symbolic"],
    },
    "k12_analytic_geom_2d_3d": {
        "level": "k12_high",
        "weight": 10,
        "legacy_category": "matrix",
        "subtopics": [
            "circle_equation_tangent_2d",
            "oxyz_dot_cross_product",
            "oxyz_plane_line_intersection",
            "oxyz_distance_point_to_plane",
            "oxyz_sphere_equation",
        ],
        "skills": ["geometric_algebraization", "compute_symbolic"],
    },
    "k12_complex_numbers": {
        "level": "k12_high",
        "weight": 5,
        "legacy_category": "algebra_manipulation",
        "subtopics": [
            "complex_arithmetic_conjugate",
            "complex_modulus_argument",
            "quadratic_over_complex",
        ],
        "skills": ["compute_symbolic"],
    },

    # --- University / Advanced — 40% total ---
    "uni_linear_algebra": {
        "level": "university",
        "weight": 26,
        "legacy_category": "matrix",
        "subtopics": [
            "matrix_determinant_3x3_4x4",
            "matrix_inverse_and_product",
            "rref_rank_nullspace",
            "eigenvalues_eigenvectors",
            "system_3x3_parametric_linear",
            "matrix_power_trace",
        ],
        "skills": ["compute_symbolic", "parametric_reasoning"],
    },
    "uni_ode": {
        "level": "university",
        "weight": 24,
        "legacy_category": "ode",
        "subtopics": [
            "separable_first_order_ode",
            "linear_first_order_integrating_factor",
            "second_order_constant_coeff_homog",
            "second_order_nonhomog_ode",
            "ode_ivp_initial_conditions",
            "system_2x2_first_order_ode",
        ],
        "skills": ["compute_symbolic", "enforce_domain_constraints", "model_word_problem"],
    },
    "uni_multivariable": {
        "level": "university",
        "weight": 18,
        "legacy_category": "derivative",
        "subtopics": [
            "partial_derivatives_mixed",
            "gradient_and_directional_derivative",
            "jacobian_determinant_2x2",
            "double_integral_rectangular",
            "stationary_points_hessian",
        ],
        "skills": ["compute_symbolic", "geometric_algebraization"],
    },
    "uni_series": {
        "level": "university",
        "weight": 16,
        "legacy_category": "series_expansion",
        "subtopics": [
            "taylor_maclaurin_expansion",
            "infinite_series_sum_rational",
            "power_series_coefficient",
            "limit_via_series_expansion",
        ],
        "skills": ["compute_symbolic", "prove_or_counterexample"],
    },
    "uni_number_theory_discrete": {
        "level": "university",
        "weight": 16,
        "legacy_category": "number_theory",
        "subtopics": [
            "modular_inverse_linear_congruence",
            "chinese_remainder_theorem",
            "linear_diophantine_equation",
            "euler_totient_fermat",
            "linear_recurrence_rsolve",
        ],
        "skills": ["compute_symbolic", "enforce_domain_constraints", "prove_or_counterexample"],
    },
}

# ---------------------------------------------------------------------------
# Axis 5: Skills (10 skills tracked independently)
# ---------------------------------------------------------------------------
ALL_SKILLS = [
    "compute_symbolic",
    "model_word_problem",
    "enforce_domain_constraints",
    "parametric_reasoning",
    "geometric_algebraization",
    "verify_and_audit",
    "localize_step_error",
    "prove_or_counterexample",
    "debug_sympy_code",
    "explain_and_translate",
]

TASK_DEFAULT_SKILL: dict[str, str] = {
    "sympy_verify_solution": "verify_and_audit",
    "sympy_verify_step": "localize_step_error",
    "sympy_prove_identity": "prove_or_counterexample",
    "sympy_fix": "debug_sympy_code",
    "sympy_word_problem": "model_word_problem",
    "word_to_equations": "model_word_problem",
    "sympy_latex_to_sympy": "explain_and_translate",
    "sympy_to_math_solution": "explain_and_translate",
    "sympy_explain": "explain_and_translate",
    "sympy_translate": "explain_and_translate",
}

# ---------------------------------------------------------------------------
# Axis 6: Notation & Input Styles (including spoken/word-form & chat math)
# ---------------------------------------------------------------------------
NOTATION_STYLES_EN = [
    "clean_latex",
    "plain_ascii",
    "unicode_math",
    "sat_ap_exam_style",
    "casual_student_phrasing",
    "spoken_word_form",
    "mixed_chat_informal",
]

NOTATION_STYLES_VI = [
    "clean_latex",
    "plain_ascii",
    "unicode_math",
    "vi_thpt_exam_style",
    "vi_thcs_textbook_style",
    "spoken_word_form",
    "mixed_chat_informal",
]

NOTATION_HINTS: dict[str, str] = {
    "clean_latex": "Use clean LaTeX math notation (e.g. \\frac{...}{...}, \\int_a^b, \\sqrt{...}).",
    "plain_ascii": "Use plain ASCII math notation (e.g. (x^2 + 1)/(x - 1), sqrt(x), log(x)).",
    "unicode_math": "Use readable Unicode math symbols (e.g. ∫, √, π, ≤, ≥, ≠, x²).",
    "sat_ap_exam_style": "Write in crisp US SAT / AP Calculus / IB exam phrasing.",
    "casual_student_phrasing": "Write in slightly informal, natural student homework phrasing (still unambiguous).",
    "spoken_word_form": "Write math operations and some/all numbers in natural spoken words with NO LaTeX (EN e.g. 'two plus two', 'seventy-five divided by three', 'x squared minus five x plus six equals zero', 'derivative of sine of two x'; VI e.g. 'hai cộng hai', '75 chia 3', 'bình phương của x trừ năm x cộng sáu bằng không', 'căn bậc hai của 144', 'đạo hàm của x mũ ba cộng 2x').",
    "mixed_chat_informal": "Write like a quick chat/voice query mixing digits and words with NO LaTeX (EN e.g. 'what is 75 divided by 3', 'solve x + 2y = 5 and 3x - y = 1', 'integrate x^2 from 0 to 2'; VI e.g. '75 chia 3 bằng mấy', 'giải hệ x + 2y = 5 với 3x - y = 1', 'tìm x biết 3 nhân x cộng 4 bằng 19').",
    "vi_thpt_exam_style": "Viết theo phong cách đề thi THPT Quốc Gia Việt Nam (ví dụ: 'Tìm tất cả các giá trị thực của tham số m...', 'Tìm tập nghiệm của bất phương trình...').",
    "vi_thcs_textbook_style": "Viết theo phong cách sách giáo khoa THCS Việt Nam ngắn gọn, rõ ràng (ví dụ: 'Rút gọn biểu thức...', 'Giải bài toán bằng cách lập phương trình...').",
}

# ---------------------------------------------------------------------------
# Mistake & Bug Catalogs
# ---------------------------------------------------------------------------
STUDENT_MISTAKE_CATALOG: list[tuple[str, str]] = [
    ("domain_omission", "Forgetting domain conditions (e.g. log argument <= 0, zero denominator, negative under even root)."),
    ("extraneous_root", "Keeping an extraneous root produced by squaring both sides of a radical equation or clearing denominators."),
    ("ineq_sign_flip", "Forgetting to reverse (or wrongly reversing) the inequality sign when multiplying/dividing by a negative number."),
    ("sign_error", "Making a subtle sign error when expanding, transposing terms, or substituting a negative value."),
    ("dropped_root", "Dropping a valid root (e.g. keeping only +sqrt(a) for x^2 = a, or dividing both sides by x without checking x = 0)."),
    ("freshman_dream", "Applying (a + b)^2 = a^2 + b^2 or log(a + b) = log(a) + log(b) or sqrt(a + b) = sqrt(a) + sqrt(b)."),
    ("chain_rule_omission", "Forgetting the inner derivative factor when applying the chain rule or misapplying product/quotient rule."),
    ("ibp_sign_error", "Using a wrong sign in integration by parts or swapping definite integral bounds without negating."),
    ("lhopital_misuse", "Applying L'Hopital's rule to a limit that is NOT an indeterminate form (0/0 or inf/inf)."),
    ("missing_ic", "Forgetting to apply the initial condition or solving for the integration constant C1 incorrectly."),
    ("arith_slip", "Making a single plausible arithmetic slip (e.g. wrong discriminant or determinant cofactor) and propagating it confidently."),
    ("periodicity_slip", "Missing a branch or wrong period in a trigonometric equation."),
    ("matrix_noncomm", "Treating matrix multiplication AB as equal to BA or inverting a product in the wrong order."),
]

SYMPY_BUG_CATALOG: list[tuple[str, str, str]] = [
    # (tier, bug_type, description)
    ("syntax", "caret_xor", "Using `^` instead of `**` for exponentiation."),
    ("syntax", "implicit_mul", "Missing `*` multiplication operator (e.g. `2x` instead of `2*x`)."),
    ("syntax", "equals_assign_in_eq", "Using `=` instead of `sp.Eq(lhs, rhs)` inside `sp.solve`."),
    ("api", "float_division", "Using raw Python float division like `1/3` or `2/5` instead of `sp.Rational(1, 3)` (causing float precision mismatch)."),
    ("api", "missing_sp_prefix", "Forgetting the `sp.` prefix on a SymPy function (e.g. `sin(x)` or `solve(...)`)."),
    ("api", "eq_double_equals", "Comparing SymPy expressions with `==` instead of `sp.simplify(a - b) == 0` or `sp.Eq(a, b)`."),
    ("api", "wrong_integrate_bounds", "Swapping integration bounds or using wrong tuple syntax in `sp.integrate`."),
    ("api", "missing_limit_dir", "Omitting `dir='+'` or `dir='-'` in a one-sided `sp.limit` call."),
    ("api", "missing_assumptions", "Forgetting `real=True` or `positive=True` symbol assumptions so extraneous/complex roots leak through."),
    ("api", "dsolve_missing_ics", "Calling `sp.dsolve` without `ics={...}` or forgetting `.rhs` when an expression is expected."),
    ("api", "solve_indexing", "Using wrong indexing/return shape on `sp.solve` (e.g., treating a dict as a list or vice versa)."),
    ("modeling", "sign_flip", "Using a wrong sign on one term or coefficient from the problem statement."),
    ("modeling", "wrong_deriv_order", "Taking the wrong derivative order (e.g. 1st instead of 2nd) or differentiating w.r.t. the wrong variable."),
    ("modeling", "missing_constraint", "Omitting a required equation or domain filter from the problem statement."),
]


def weighted_choice(rng: random.Random, weights: dict[str, int]) -> str:
    keys = list(weights.keys())
    vals = [weights[k] for k in keys]
    return rng.choices(keys, weights=vals, k=1)[0]


def sample_topic_for_level(rng: random.Random, level: str) -> tuple[str, dict[str, Any]]:
    candidates = {k: v for k, v in TOPICS.items() if v["level"] == level}
    weights = {k: v["weight"] for k, v in candidates.items()}
    topic_key = weighted_choice(rng, weights)
    return topic_key, candidates[topic_key]


def sample_slot_axes(
    rng: random.Random,
    task_type: str,
    lang: str,
    level: str | None = None,
    complexity: str | None = None,
) -> dict[str, Any]:
    """Sample a full orthogonal diversity tuple for one generation slot."""
    chosen_level = level or weighted_choice(rng, LEVEL_WEIGHTS)
    topic_key, topic_meta = sample_topic_for_level(rng, chosen_level)

    # For word problems, prefer word-problem-friendly topics when available
    if task_type == "sympy_word_problem" and "model_word_problem" not in topic_meta["skills"]:
        wp_candidates = {
            k: v for k, v in TOPICS.items()
            if v["level"] == chosen_level and "model_word_problem" in v["skills"]
        }
        if wp_candidates:
            topic_key = weighted_choice(rng, {k: v["weight"] for k, v in wp_candidates.items()})
            topic_meta = wp_candidates[topic_key]

    subtopic = rng.choice(topic_meta["subtopics"])
    chosen_complexity = complexity or weighted_choice(rng, COMPLEXITY_WEIGHTS)
    difficulty = COMPLEXITY_TO_DIFFICULTY[chosen_complexity]

    if task_type in TASK_DEFAULT_SKILL:
        skill = TASK_DEFAULT_SKILL[task_type]
    else:
        skill = rng.choice(topic_meta["skills"])

    styles = NOTATION_STYLES_VI if lang == "vi" else NOTATION_STYLES_EN
    notation_style = rng.choice(styles)

    return {
        "level": chosen_level,
        "topic": topic_key,
        "category": topic_meta["legacy_category"],
        "subtopic": subtopic,
        "skill": skill,
        "complexity": chosen_complexity,
        "difficulty": difficulty,
        "notation_style": notation_style,
    }


def sample_bug(rng: random.Random, complexity: str) -> tuple[str, str, str]:
    """Sample a SymPy bug tailored to complexity (more API/modeling bugs at L2-L4)."""
    if complexity == "L1_direct":
        pool = [b for b in SYMPY_BUG_CATALOG if b[0] in {"syntax", "api"}]
    elif complexity == "L2_multistep":
        pool = [b for b in SYMPY_BUG_CATALOG if b[0] in {"api", "modeling"}]
    else:
        pool = [b for b in SYMPY_BUG_CATALOG if b[0] in {"api", "modeling"}]
    return rng.choice(pool or SYMPY_BUG_CATALOG)


def sample_student_mistake(rng: random.Random, topic: str) -> tuple[str, str]:
    """Sample a realistic student mistake biased toward relevant topic errors."""
    preferred: list[str] = []
    if topic in {"k12_exp_log", "k12_equations_inequalities", "k12_polynomials_factoring"}:
        preferred = ["domain_omission", "extraneous_root", "ineq_sign_flip", "freshman_dream", "dropped_root"]
    elif topic in {"k12_quadratics_vieta", "k12_linear_algebra_basic"}:
        preferred = ["sign_error", "dropped_root", "arith_slip", "ineq_sign_flip"]
    elif topic in {"k12_functions_calculus", "k12_limits"}:
        preferred = ["chain_rule_omission", "lhopital_misuse", "sign_error", "arith_slip"]
    elif topic in {"k12_integrals_applications"}:
        preferred = ["ibp_sign_error", "sign_error", "arith_slip"]
    elif topic in {"k12_trigonometry"}:
        preferred = ["periodicity_slip", "sign_error", "dropped_root"]
    elif topic in {"uni_ode"}:
        preferred = ["missing_ic", "sign_error", "chain_rule_omission"]
    elif topic in {"uni_linear_algebra"}:
        preferred = ["matrix_noncomm", "sign_error", "arith_slip"]

    if preferred and rng.random() < 0.7:
        pref_pool = [m for m in STUDENT_MISTAKE_CATALOG if m[0] in preferred]
        if pref_pool:
            return rng.choice(pref_pool)
    return rng.choice(STUDENT_MISTAKE_CATALOG)
