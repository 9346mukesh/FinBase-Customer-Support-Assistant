from app.services.preprocessing import clean_text

def test_joins_wrapped_sentence():
    text = (
        "The applicable charge is 1.5% of the outstanding\n"
        "principal plus 18% GST."
    )

    expected = (
        "The applicable charge is 1.5% of the outstanding "
        "principal plus 18% GST."
    )

    assert clean_text(text) == expected


def test_joins_split_word():
    text = "The applica-\nble interest rate is 3.49%."

    assert clean_text(text) == (
        "The applicable interest rate is 3.49%."
    )


def test_joins_incomplete_reference():
    text = (
        "The policy applies. [Reference\n"
        "Policy Section: Clause PL-REG-082]."
    )

    assert clean_text(text) == (
        "The policy applies. [Reference "
        "Policy Section: Clause PL-REG-082]."
    )


def test_preserves_section_heading():
    text = (
        "Section 2: Officially Valid Documents\n"
        "In accordance with RBI guidelines."
    )

    assert clean_text(text) == text


def test_preserves_faq_question_and_answer():
    text = (
        "Q075: What happens if my monthly EMI bounces?\n"
        "Under Section 5.2, a bounce charge of ₹500 applies."
    )

    assert clean_text(text) == text


def test_preserves_list_entries():
    text = (
        "- Aadhaar Card\n"
        "- PAN Card\n"
        "- Passport"
    )

    assert clean_text(text) == text


def test_preserves_table_rows():
    text = (
        "Loan Amount | Interest Rate\n"
        "₹1,00,000 | 3.49%"
    )

    assert clean_text(text) == text


def test_does_not_join_separate_paragraphs():
    text = (
        "The applicable charge is 1.5%.\n\n"
        "The repayment period is 24 months."
    )

    assert clean_text(text) == text

def test_joins_wrapped_bullet_description():
    text = (
        "• Mandatory Auto-Reversal: Failed transactions must be automatically\n"
        "reversed and credited within T+2 business days."
    )

    expected = (
        "• Mandatory Auto-Reversal: Failed transactions must be automatically "
        "reversed and credited within T+2 business days."
    )

    assert clean_text(text) == expected


def test_preserves_separate_bullet_entries():
    text = (
        "• First policy condition.\n"
        "• Second policy condition."
    )

    assert clean_text(text) == text