"""ui.prose renders the two inline marks Claude's drafts use: **bold**
concept leads and `code`. A live answer showed "**Sorted order.**" with the
asterisks as text. Everything stays escaped."""

from qa_agent.console import ui


def test_bold_lead_is_rendered_not_shown_as_asterisks():
    html = ui.prose("**Sorted order.** A sorted list is ordered [1].", render=False)
    assert "<strong>Sorted order.</strong>" in html
    assert "**" not in html
    assert 'href="#ref-1"' in html


def test_inline_code_is_rendered_and_escaped():
    html = ui.prose("Index `doors[0]` or `<b>` [2].", render=False)
    assert "<code>doors[0]</code>" in html
    assert "<code>&lt;b&gt;</code>" in html
    assert "<b>" not in html


def test_markup_cannot_inject_html():
    html = ui.prose("**<script>alert(1)</script>** text", render=False)
    assert "<script>" not in html
    assert "<strong>&lt;script&gt;" in html


def test_lone_asterisks_stay_text():
    html = ui.prose("2 * 3 = 6 and a ** b", render=False)
    assert "<strong>" not in html
