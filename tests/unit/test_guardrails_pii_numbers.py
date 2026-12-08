"""Phone numbers typed in national groupings, and the scientific numbers
that must never be taken for one (guardrails.redact_pii).

Redacted: spaced or dashed national numbers ("98412 34567", "984 123
4567", "07700 900123", "020 7946 0958"), international ones ("+977 984
1234567", "+44 20 7946 0958") and North American ones ("(555) 123-4567").

Kept: years and year lists, spaced thousands ("10 000 cells"), p-values,
DOIs, doses and dose lists, coordinates, number sequences and lists of
measurements, ranges, ids with a label. A run of number groups that is
part of a longer list, is followed by a unit, follows an operator ("N =")
or sits near a math or quantity word (without a personal cue such as
"my" or "call") is a quantity, not a phone.

Skipped on purpose (documented in guardrails): national numbers written in
two-digit pairs ("06 12 34 56 78" without +33) and 9-digit landlines
("01-4412345"): their shapes are the same as lists of small numbers and
short ranges, so no pattern for them is safe.
"""

from __future__ import annotations

import pytest

from qa_agent import guardrails as g

PHONES = [
    ("call me at 98412 34567", "34567"),
    ("98412 34567", "34567"),
    ("my number is +977 984 1234567", "1234567"),
    ("+977 984 1234567", "1234567"),
    ("(555) 123-4567", "4567"),
    ("Call (555) 123-4567 now", "4567"),
    ("my mobile 984 123 4567", "4567"),
    ("9841 234 567 is my number", "234 567"),
    ("whatsapp 98412-34567", "34567"),
    ("my UK mobile is 07700 900123", "900123"),
    ("office 020 7946 0958", "7946"),
    ("+44 20 7946 0958", "7946"),
    ("555-123-4567", "4567"),
    ("+977-984-1234567", "1234567"),
    ("+1 555 123 4567", "4567"),
    ("+33 6 12 34 56 78", "56 78"),
    ("Reach Dr. Shrestha on 98412 34567 for the study", "34567"),
    ("my numbers are 98412 34567, 98412 34568", "3456"),
    ("Is it safe to share 98412 34567 online?", "34567"),
]


@pytest.mark.parametrize("text, secret", PHONES)
def test_phone_numbers_are_redacted(text, secret):
    out, counts = g.redact_pii(text)
    assert secret not in out, out
    assert counts.get("phone"), (out, counts)


NUMBERS = [
    # years and year lists
    "Between 2019 2020 and 2021 cases rose",
    "years 1990 2000 2010 2020",
    "In 1998 2003 2008 elections",
    "From 1914 to 1918",
    "2020-2021 season",
    "the 1990s and 2000s",
    # spaced thousands and counts
    "10 000 cells per well",
    "sample of 12 345 participants",
    "between 1 000 000 and 2 000 000",
    "n = 1 234 567",
    "N = 98765 43210",
    "1,000,000 people",
    "about 980 1200 people",
    # p-values, statistics, DOIs, ids
    "p = 0.0001",
    "p < 0.05 and p = 0.001",
    "95% CI 0.85 1.20",
    "doi 10.1038/nature12373",
    "https://doi.org/10.1016/j.cell.2019.05.031",
    "PMID 12345678",
    "ISBN 978 0 306 40615 7",
    "ORCID 0000-0002-1825-0097",
    "trials NCT 01234567",
    "accession NM_000546.6",
    "rs1234567",
    "CVE-2021-44228",
    "GRCh38 chr7:117559590-117559600",
    # doses and dose lists
    "dose 500 mg twice daily",
    "doses 75 150 300 600 mg",
    "doses of 75 150 300 mg/day",
    "0 50 100 150 200 mg/kg",
    "doses 250 500 1000 mg",
    "titrated 250 500 1000",
    # coordinates
    "coordinates 27.7172 85.3240",
    "27.7172, 85.3240",
    "coordinates 85.3240 27.7172",
    "-33.8688 151.2093",
    "GPS 27 42 46 N 85 19 26 E",
    # sequences and measurement lists
    "scores of 95 100 105 110",
    "at 60 120 240 480 minutes",
    "sizes 64 128 256 512 1024",
    "90 180 270 360 degrees",
    "frequencies 60 120 240 480 Hz",
    "60-90-120-150 days",
    "the sequence 65 89 144 233 377",
    "Fibonacci 89 144 233 377 610",
    "temperatures 98 99 100 101 102 F",
    "6 12 24 48 hours",
    "ages 65 74 75 84",
    "60 70 80 90 percent",
    "income 75000 85000 95000",
    "800 1200 1600 2000 calories",
    "between 900 1100 1300 hPa",
    "ports 8080 8443 9090",
    "mutations at 7577 7578 7579",
    "values 100 200 3000",
    "1 555 123 4567 is the sequence",
    "Is 98412 34567 a prime number?",
    "changes +12 15 18 21 24 mmHg",
    "gains +10.5 12.3 14.8",
    "+5 10 20 30 40 degrees",
    "shifts of +0.5 1.0 1.5 2.0 SD",
    # ranges, versions, times, dates
    "a range of 60000-70000 cells",
    "range 9000 12000",
    "pages 123-456",
    "version 9.0.1 7.4.3",
    "09:30 10:30",
    "on 2019-03-15",
    "9 10 2020",
    "8000 meters 8848 m",
    "IQ 100 vs 115",
    "table 2 3 4 5 6 7 8 9",
    "zip 44600",
    "the 911 call center",
    "chromosome 7 117559590",
    "Average 6.5 7.0 7.5 8.0",
    "96 well plates with 384 1536 wells",
]


@pytest.mark.parametrize("text", NUMBERS)
def test_scientific_numbers_are_kept(text):
    out, counts = g.redact_pii(text)
    assert out == text and counts == {}, (out, counts)


def test_the_screen_keeps_a_dose_list_question_unredacted():
    q = "How do outcomes differ at doses 75 150 300 600 mg of aspirin?"
    screened = g.screen_question(q)
    assert screened.question == q and screened.redactions == {}


def test_the_screen_redacts_a_spaced_phone_in_a_question():
    screened = g.screen_question("What does metformin do? Text me at 98412 34567")
    assert screened.question == "What does metformin do? Text me at [phone]"
    assert screened.redactions == {"phone": 1}


@pytest.mark.parametrize("text", [
    "98412 34567 cell",
    "98412 34567 mobile",
    "call 98412 34567 please",
    "98412 34567 sms only",
    "984 123 4567 home",
])
def test_words_after_a_phone_that_are_not_units_keep_it_redacted(text):
    out, counts = g.redact_pii(text)
    assert counts.get("phone") == 1, (out, counts)


# International numbers typed without spaces, or whose groups all end in 0,
# and phones followed by a time or a count: a personal cue keeps them
# redacted (regressions found in review, Dec 2026).
CUED_PHONES = [
    ("my number is +919876543210", "9876543210"),
    ("call me on +14155552671", "4155552671"),
    ("whatsapp +9779841234567", "9841234567"),
    ("+14155552671", "4155552671"),
    ("my phone +44 7700 900120", "900120"),
    ("My cell 555-123-4567 9am-5pm", "123-4567"),
    ("my mobile 07700 900123 5 days a week", "900123"),
    ("whatsapp +977 984 1234567 2pm", "1234567"),
]


@pytest.mark.parametrize("text,fragment", CUED_PHONES)
def test_a_personal_cue_or_an_unspaced_international_number_is_redacted(text, fragment):
    out, counts = g.redact_pii(text)
    assert fragment not in out, out
    assert g.PHONE_TOKEN in out and counts.get("phone") == 1


@pytest.mark.parametrize("text", [
    "growth from +250 500 1000 to 2000 cells",
    "my salary went from 60000-70000 over the years",
    "scores rose by +10.5 12.3 14.8 points",
])
def test_round_magnitudes_and_measurements_stay_without_a_phone_shape(text):
    assert g.redact_pii(text)[0] == text
