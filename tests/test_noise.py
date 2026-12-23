"""Unit tests for deterministic Arabic noise generation (Step 4)."""

from __future__ import annotations

from pipeline.noise import apply_noise_to_row, inject_arabic_noise

SAMPLE_TEXT = (
    "أريد تحديث بطاقة الحساب الآن في المدرسة على الرابط https://example.com/bank?id=42 "
    "بقيمة 1250.50 دولار مع المعادلة $3C_2H_2$ واستدعاء الدالة `get_balance` لمعرفة الرصيد "
    "المتبقي في المحفظة الإلكترونية بسرعة من فضلك لأنني أواجه مشكلة كبيرة في التطبيق منذ الصباح "
    "وأحتاج إلى مساعدة فورية لحل هذه المشكلة المصرفية المهمة جداً اليوم."
)


def test_determinism_same_seed() -> None:
    out1, stats1 = inject_arabic_noise(SAMPLE_TEXT, strength="light", seed=12345)
    out2, stats2 = inject_arabic_noise(SAMPLE_TEXT, strength="light", seed=12345)
    out3, _ = inject_arabic_noise(SAMPLE_TEXT, strength="light", seed=99999)
    assert out1 == out2
    assert stats1 == stats2
    assert out1 != out3


def test_protected_spans_unchanged() -> None:
    protected_tokens = [
        "https://example.com/bank?id=42",
        "1250.50",
        "$3C_2H_2$",
        "`get_balance`",
    ]
    for strength in ("light", "heavy"):
        for seed in range(10):
            noisy, _ = inject_arabic_noise(SAMPLE_TEXT, strength=strength, seed=seed)
            for tok in protected_tokens:
                assert tok in noisy, f"Protected token {tok!r} damaged under {strength} seed={seed}"


def test_error_rates_within_target() -> None:
    long_text = " ".join([SAMPLE_TEXT] * 40)
    _, light_stats = inject_arabic_noise(long_text, strength="light", seed=2026)
    _, heavy_stats = inject_arabic_noise(long_text, strength="heavy", seed=2026)

    # Light target: ~1 error per 15-20 words (0.04 - 0.085)
    assert 0.04 <= light_stats.error_rate <= 0.085, f"Unexpected light rate: {light_stats.error_rate:.4f}"
    # Heavy target: ~1 error per 5-8 words (0.12 - 0.21)
    assert 0.12 <= heavy_stats.error_rate <= 0.21, f"Unexpected heavy rate: {heavy_stats.error_rate:.4f}"
    assert heavy_stats.error_rate > light_stats.error_rate


def test_row_options_and_gold_never_mutated() -> None:
    row = {
        "id": "test-1",
        "state": SAMPLE_TEXT,
        "questions": {
            "q": {
                "type": "choice",
                "instructions": "أي خيار هو الإجابة الصحيحة؟",
                "criteria": {"A": "الخيار الأول", "B": "الخيار الثاني"},
            }
        },
        "expected": {"q": "A"},
        "_evaluation": {"catalog_id": 57, "run_id": "test:57:1"},
    }
    noisy = apply_noise_to_row(row, strength="heavy", seed=2026)
    assert noisy["questions"]["q"]["criteria"] == row["questions"]["q"]["criteria"]
    assert noisy["expected"] == row["expected"]
    assert noisy["state"] != row["state"]
    assert noisy["meta"]["noise"] == {"strength": "heavy", "seed": 2026}
