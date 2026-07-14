"""
Unit tests for app/calculator.py -- the pure-function loan math module.

calculator.py explicitly says in its own module docstring that it's
"easy to unit test" because it has no db/Flask dependencies. This suite
takes it up on that: every public function gets known-answer checks plus
the structural invariants that matter for a lending system (schedules
that fully amortize to zero, allocation that never pays out more than
it's given, penalties that never go negative).

Run with:  pytest
"""
from datetime import date

import pytest

from app.calculator import (
    add_months,
    next_due_date,
    loan_summary,
    build_loan_schedule,
    calculate_penalty,
    allocate_payment,
)


# ── add_months ────────────────────────────────────────────────────────

class TestAddMonths:
    def test_simple_forward(self):
        assert add_months(date(2026, 1, 15), 1) == date(2026, 2, 15)

    def test_year_rollover(self):
        assert add_months(date(2026, 12, 15), 1) == date(2027, 1, 15)

    def test_multi_year_rollover(self):
        assert add_months(date(2026, 1, 15), 13) == date(2027, 2, 15)

    def test_clamps_to_shorter_month(self):
        # Jan 31 + 1 month in a non-leap year -> Feb 28 (no Feb 31st exists)
        assert add_months(date(2026, 1, 31), 1) == date(2026, 2, 28)

    def test_clamps_to_leap_february(self):
        # 2024 is a leap year, so Jan 31 + 1 month -> Feb 29
        assert add_months(date(2024, 1, 31), 1) == date(2024, 2, 29)

    def test_clamps_to_30_day_month(self):
        assert add_months(date(2026, 3, 31), 1) == date(2026, 4, 30)

    def test_zero_months_is_noop(self):
        assert add_months(date(2026, 6, 10), 0) == date(2026, 6, 10)

    @pytest.mark.parametrize("year", [2000, 2024, 2028])
    def test_leap_years_get_29_days(self, year):
        assert add_months(date(year, 1, 29), 1) == date(year, 2, 29)

    @pytest.mark.parametrize("year", [1900, 2026, 2027])
    def test_non_leap_years_get_28_days(self, year):
        assert add_months(date(year, 1, 29), 1) == date(year, 2, 28)


# ── next_due_date ─────────────────────────────────────────────────────

class TestNextDueDate:
    def test_daily(self):
        assert next_due_date(date(2026, 1, 1), 5, 'daily') == date(2026, 1, 6)

    def test_weekly(self):
        assert next_due_date(date(2026, 1, 1), 2, 'weekly') == date(2026, 1, 15)

    def test_monthly(self):
        assert next_due_date(date(2026, 1, 31), 1, 'monthly') == date(2026, 2, 28)

    def test_unknown_frequency_falls_back_to_monthly(self):
        # build_loan_schedule/loan_products only ever pass daily/weekly/monthly,
        # but the function's own fallback behavior is part of its contract.
        assert next_due_date(date(2026, 1, 15), 1, 'fortnightly') == add_months(date(2026, 1, 15), 1)


# ── loan_summary ──────────────────────────────────────────────────────

class TestLoanSummaryFlat:
    def test_basic_flat_calculation(self):
        s = loan_summary(principal=10000, interest_rate=5, term=10, interest_type='flat')
        assert s['total_interest'] == pytest.approx(5000.0)
        assert s['installment_amount'] == pytest.approx(1500.0)
        assert s['total_repayable'] == pytest.approx(15000.0)
        assert s['net_disbursement'] == pytest.approx(10000.0)

    def test_flat_with_fees_reduces_net_disbursement_only(self):
        s = loan_summary(principal=10000, interest_rate=5, term=10, interest_type='flat',
                          processing_fee_pct=2, insurance_fee_pct=1)
        assert s['processing_fee'] == pytest.approx(200.0)
        assert s['insurance_fee'] == pytest.approx(100.0)
        # Fees come off disbursement, not off what the member owes.
        assert s['net_disbursement'] == pytest.approx(9700.0)
        assert s['total_repayable'] == pytest.approx(15000.0)

    def test_zero_interest_flat(self):
        s = loan_summary(principal=6000, interest_rate=0, term=6, interest_type='flat')
        assert s['total_interest'] == pytest.approx(0.0)
        assert s['installment_amount'] == pytest.approx(1000.0)
        assert s['total_repayable'] == pytest.approx(6000.0)

    def test_accepts_string_numeric_inputs(self):
        # Route handlers pass form data straight through as strings; the
        # function is documented to coerce, so guard that contract.
        s = loan_summary(principal="10000", interest_rate="5", term="10")
        assert s['principal'] == pytest.approx(10000.0)
        assert s['term'] == 10


class TestLoanSummaryReducing:
    def test_reducing_balance_matches_amortization_formula(self):
        principal, rate, term = 10000, 2, 6
        s = loan_summary(principal, rate, term, interest_type='reducing')
        r = rate / 100
        expected_installment = round(principal * (r * (1 + r) ** term) / ((1 + r) ** term - 1), 2)
        assert s['installment_amount'] == pytest.approx(expected_installment)
        # total_repayable should equal installment * term (rounding aside)
        assert s['total_repayable'] == pytest.approx(round(expected_installment * term, 2), abs=0.05)

    def test_reducing_balance_costs_less_interest_than_flat(self):
        # For the same principal/rate/term, reducing balance must always be
        # cheaper than flat -- if this ever flips, the formulas have a bug.
        flat = loan_summary(10000, 10, 12, interest_type='flat')
        reducing = loan_summary(10000, 10, 12, interest_type='reducing')
        assert reducing['total_interest'] < flat['total_interest']

    def test_reducing_balance_zero_interest(self):
        s = loan_summary(principal=6000, interest_rate=0, term=6, interest_type='reducing')
        assert s['installment_amount'] == pytest.approx(1000.0)
        assert s['total_interest'] == pytest.approx(0.0)


# ── build_loan_schedule ───────────────────────────────────────────────

class TestBuildLoanScheduleFlat:
    def setup_method(self):
        self.schedule = build_loan_schedule(
            principal=12000, interest_rate=5, term=12,
            interest_type='flat', repayment_frequency='monthly',
            start_date=date(2026, 1, 31),
        )

    def test_correct_number_of_installments(self):
        assert len(self.schedule) == 12

    def test_installment_numbers_are_sequential(self):
        assert [row['installment_number'] for row in self.schedule] == list(range(1, 13))

    def test_due_dates_roll_forward_monthly_and_clamp(self):
        # start_date is Jan 31 -> first due date should clamp into Feb.
        assert self.schedule[0]['due_date'] == date(2026, 2, 28)
        assert self.schedule[1]['due_date'] == date(2026, 3, 31)

    def test_balance_fully_amortizes_to_zero(self):
        assert self.schedule[-1]['balance_after'] == pytest.approx(0.0, abs=0.01)

    def test_principal_due_sums_to_original_principal(self):
        total_principal = sum(row['principal_due'] for row in self.schedule)
        assert total_principal == pytest.approx(12000.0, abs=0.05)

    def test_flat_installments_are_all_equal(self):
        amounts = {row['total_due'] for row in self.schedule}
        assert len(amounts) == 1  # flat-rate schedules have one fixed installment amount


class TestBuildLoanScheduleReducing:
    def setup_method(self):
        self.schedule = build_loan_schedule(
            principal=12000, interest_rate=2, term=12,
            interest_type='reducing', repayment_frequency='monthly',
            start_date=date(2026, 1, 15),
        )

    def test_balance_fully_amortizes_to_zero(self):
        assert self.schedule[-1]['balance_after'] == pytest.approx(0.0, abs=0.01)

    def test_principal_due_sums_to_original_principal(self):
        total_principal = sum(row['principal_due'] for row in self.schedule)
        assert total_principal == pytest.approx(12000.0, abs=0.05)

    def test_interest_portion_decreases_over_time(self):
        # Reducing-balance interest is charged on the outstanding balance,
        # which only shrinks, so each installment's interest_due should be
        # non-increasing across the schedule.
        interest_amounts = [row['interest_due'] for row in self.schedule]
        assert all(a >= b - 0.01 for a, b in zip(interest_amounts, interest_amounts[1:]))

    def test_principal_portion_increases_over_time(self):
        principal_amounts = [row['principal_due'] for row in self.schedule]
        assert all(a <= b + 0.01 for a, b in zip(principal_amounts, principal_amounts[1:]))

    def test_balance_never_goes_negative(self):
        assert all(row['balance_after'] >= 0 for row in self.schedule)


class TestBuildLoanScheduleWeeklyDaily:
    def test_weekly_due_dates_are_seven_days_apart(self):
        schedule = build_loan_schedule(5000, 5, 4, 'flat', 'weekly', date(2026, 1, 5))
        due_dates = [row['due_date'] for row in schedule]
        gaps = [(b - a).days for a, b in zip(due_dates, due_dates[1:])]
        assert gaps == [7, 7, 7]

    def test_daily_due_dates_are_consecutive(self):
        schedule = build_loan_schedule(3000, 5, 5, 'flat', 'daily', date(2026, 1, 5))
        due_dates = [row['due_date'] for row in schedule]
        gaps = [(b - a).days for a, b in zip(due_dates, due_dates[1:])]
        assert gaps == [1, 1, 1, 1]


def test_loan_summary_and_schedule_totals_agree():
    """
    Regression guard for the exact class of bug this app is most exposed
    to: loan_summary() and build_loan_schedule() are two separate code
    paths that both claim to describe "how much is repayable" for the
    same loan. If they're ever allowed to drift apart, a member's loan
    document could quote one total while their actual schedule bills
    another.
    """
    principal, rate, term = 15000, 4, 8
    summary = loan_summary(principal, rate, term, interest_type='flat')
    schedule = build_loan_schedule(principal, rate, term, 'flat', 'monthly', date(2026, 2, 1))
    schedule_total = sum(row['total_due'] for row in schedule)
    assert schedule_total == pytest.approx(summary['total_repayable'], abs=0.05)


# ── calculate_penalty ─────────────────────────────────────────────────

class TestCalculatePenalty:
    def test_not_overdue_yet_is_zero(self):
        assert calculate_penalty(1000, 1, 0) == 0.0

    def test_negative_days_overdue_is_zero(self):
        assert calculate_penalty(1000, 1, -3) == 0.0

    def test_basic_penalty_calculation(self):
        # 1% per day on 1000 outstanding, 5 days overdue -> 50.0
        assert calculate_penalty(1000, 1, 5) == pytest.approx(50.0)

    def test_penalty_scales_with_outstanding_balance(self):
        small = calculate_penalty(1000, 1, 5)
        large = calculate_penalty(2000, 1, 5)
        assert large == pytest.approx(small * 2)

    def test_penalty_never_negative(self):
        assert calculate_penalty(1000, 1, 1) >= 0


# ── allocate_payment ──────────────────────────────────────────────────

def make_schedule_row(id_, total_due, total_paid, principal_due, interest_due):
    return {
        'id': id_, 'total_due': total_due, 'total_paid': total_paid,
        'principal_due': principal_due, 'interest_due': interest_due,
    }


class TestAllocatePayment:
    def test_exact_single_installment_payment(self):
        schedules = [make_schedule_row(1, 1000, 0, 800, 200)]
        updates = allocate_payment(1000, schedules)
        assert len(updates) == 1
        assert updates[0]['fully_paid'] is True
        assert updates[0]['total_paid_delta'] == pytest.approx(1000)
        assert updates[0]['principal_paid_delta'] == pytest.approx(800)
        assert updates[0]['interest_paid_delta'] == pytest.approx(200)

    def test_partial_payment_leaves_installment_unfulfilled(self):
        schedules = [make_schedule_row(1, 1000, 0, 800, 200)]
        updates = allocate_payment(400, schedules)
        assert len(updates) == 1
        assert updates[0]['fully_paid'] is False
        assert updates[0]['total_paid_delta'] == pytest.approx(400)
        # Split proportionally: 400/1000 = 40% of both principal and interest
        assert updates[0]['principal_paid_delta'] == pytest.approx(320)
        assert updates[0]['interest_paid_delta'] == pytest.approx(80)

    def test_overpayment_rolls_into_next_installment(self):
        schedules = [
            make_schedule_row(1, 1000, 0, 800, 200),
            make_schedule_row(2, 1000, 0, 800, 200),
        ]
        updates = allocate_payment(1500, schedules)
        assert len(updates) == 2
        assert updates[0]['fully_paid'] is True
        assert updates[0]['total_paid_delta'] == pytest.approx(1000)
        assert updates[1]['fully_paid'] is False
        assert updates[1]['total_paid_delta'] == pytest.approx(500)

    def test_already_fully_paid_schedules_are_skipped(self):
        schedules = [
            make_schedule_row(1, 1000, 1000, 800, 200),  # already settled
            make_schedule_row(2, 1000, 0, 800, 200),
        ]
        updates = allocate_payment(500, schedules)
        assert len(updates) == 1
        assert updates[0]['schedule_id'] == 2

    def test_never_allocates_more_than_the_amount_paid(self):
        schedules = [
            make_schedule_row(1, 1000, 0, 800, 200),
            make_schedule_row(2, 1000, 0, 800, 200),
            make_schedule_row(3, 1000, 0, 800, 200),
        ]
        updates = allocate_payment(2500, schedules)
        assert sum(u['total_paid_delta'] for u in updates) == pytest.approx(2500)

    def test_zero_payment_produces_no_updates(self):
        schedules = [make_schedule_row(1, 1000, 0, 800, 200)]
        assert allocate_payment(0, schedules) == []

    def test_stops_once_amount_is_exhausted(self):
        schedules = [
            make_schedule_row(1, 500, 0, 400, 100),
            make_schedule_row(2, 500, 0, 400, 100),
            make_schedule_row(3, 500, 0, 400, 100),
        ]
        updates = allocate_payment(500, schedules)
        # Exactly one installment covered; the rest shouldn't appear at all.
        assert len(updates) == 1
