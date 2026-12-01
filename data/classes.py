"""Class inventories and font configuration, one entry per supported script.

Everything that differs between training on Devanagari and training on kana
lives here: the class list, which font faces to use, and what each test preset
is allowed to vary. The model, the training loop and the exporter are script
agnostic -- they read this and adapt.

Fonts
-----
Devanagari ships as variable fonts (a real weight axis), so ``index`` is None
and the weight is set per render.

CJK ships as ``.ttc`` collections holding five faces (JP, KR, SC, TC, HK) at a
single weight. Index 0 is the Japanese face on this device, verified with
``ImageFont.getname()``. There is no bold CJK face installed, so the ``weight``
preset has to synthesise thick strokes morphologically instead of selecting a
heavier axis -- weaker evidence than the Devanagari weight axis, and reported
as such.
"""

FONTS_DIR = "/system/fonts"

# ---------------------------------------------------------------- Devanagari
# 11 independent vowels + 33 consonants + 10 digits = 54 classes.
# Pillow here has no raqm, so conjuncts and vowel matras cannot be rendered;
# this is the full inventory of shapes that can be drawn correctly.
CLASSES_DEVANAGARI = [
    ("अ", "a"), ("आ", "aa"), ("इ", "i"), ("ई", "ii"), ("उ", "u"), ("ऊ", "uu"),
    ("ऋ", "ri"), ("ए", "e"), ("ऐ", "ai"), ("ओ", "o"), ("औ", "au"),

    ("क", "ka"), ("ख", "kha"), ("ग", "ga"), ("घ", "gha"), ("ङ", "nga"),
    ("च", "cha"), ("छ", "chha"), ("ज", "ja"), ("झ", "jha"), ("ञ", "nya"),
    ("ट", "tta"), ("ठ", "ttha"), ("ड", "dda"), ("ढ", "ddha"), ("ण", "nna"),
    ("त", "ta"), ("थ", "tha"), ("द", "da"), ("ध", "dha"), ("न", "na"),
    ("प", "pa"), ("फ", "pha"), ("ब", "ba"), ("भ", "bha"), ("म", "ma"),
    ("य", "ya"), ("र", "ra"), ("ल", "la"), ("व", "va"),
    ("श", "sha"), ("ष", "ssha"), ("स", "sa"), ("ह", "ha"),

    ("०", "0"), ("१", "1"), ("२", "2"), ("३", "3"), ("४", "4"),
    ("५", "5"), ("६", "6"), ("७", "7"), ("८", "8"), ("९", "9"),
]

# ---------------------------------------------------------------------- kana
# 46 hiragana + 46 katakana = 92 classes, exactly the gojuuon inventory.
#
# Deliberately excluded:
#   * small kana (ゃ ゅ ょ っ ぁ ...) -- identical to their large forms except
#     for size, so any scale augmentation would feed the model two images with
#     different labels.
#   * dakuten/handakuten forms (が, ぱ, ...) -- a clean +50 class extension,
#     just another class list and a retrain.
#   * the prolonged sound mark ー and ゔ/ヴ.
#
# Names carry a script tag because "a" labels two different classes and the
# confusion-matrix CSV needs unique column headers.

HIRAGANA_ROMAJI = [
    "a", "i", "u", "e", "o",
    "ka", "ki", "ku", "ke", "ko",
    "sa", "shi", "su", "se", "so",
    "ta", "chi", "tsu", "te", "to",
    "na", "ni", "nu", "ne", "no",
    "ha", "hi", "fu", "he", "ho",
    "ma", "mi", "mu", "me", "mo",
    "ya", "yu", "yo",
    "ra", "ri", "ru", "re", "ro",
    "wa", "wo", "n",
]

HIRAGANA = (
    "あいうえお"
    "かきくけこ"
    "さしすせそ"
    "たちつてと"
    "なにぬねの"
    "はひふへほ"
    "まみむめも"
    "やゆよ"
    "らりるれろ"
    "わをん"
)

KATAKANA = (
    "アイウエオ"
    "カキクケコ"
    "サシスセソ"
    "タチツテト"
    "ナニヌネノ"
    "ハヒフヘホ"
    "マミムメモ"
    "ヤユヨ"
    "ラリルレロ"
    "ワヲン"
)

assert len(HIRAGANA) == 46, len(HIRAGANA)
assert len(KATAKANA) == 46, len(KATAKANA)
assert len(HIRAGANA_ROMAJI) == 46, len(HIRAGANA_ROMAJI)

CLASSES_KANA = (
    [(g, f"{r}.hira") for g, r in zip(HIRAGANA, HIRAGANA_ROMAJI)]
    + [(g, f"{r}.kata") for g, r in zip(KATAKANA, HIRAGANA_ROMAJI)]
)

# ------------------------------------------------------------------ registry
# preset -> font key, weight range (None for a static face), synthetic bold.
# "bold" is an extra dilation applied after rendering, used only where no
# heavier face exists; 0.0 means "leave the strokes as the font drew them".
SCRIPTS = {
    "devanagari": {
        "title": "Devanagari",
        "fonts": {
            "sans": (f"{FONTS_DIR}/NotoSansDevanagari-VF.ttf", None),
            "ui": (f"{FONTS_DIR}/NotoSansDevanagariUI-VF.ttf", None),
            "serif": (f"{FONTS_DIR}/NotoSerifDevanagari-VF.ttf", None),
        },
        "presets": {
            "train":  {"font": "sans",  "weight": (400, 550), "bold": 0.0},
            "id":     {"font": "sans",  "weight": (400, 550), "bold": 0.0},
            "font":   {"font": "serif", "weight": (400, 550), "bold": 0.0},
            "weight": {"font": "sans",  "weight": (600, 700), "bold": 0.0},
        },
        "classes": CLASSES_DEVANAGARI,
    },
    "kana": {
        "title": "Hiragana + Katakana",
        "fonts": {
            "sans": (f"{FONTS_DIR}/NotoSansCJK-Regular.ttc", 0),
            "serif": (f"{FONTS_DIR}/NotoSerifCJK-Regular.ttc", 0),
        },
        "presets": {
            # No bold face is installed, so "weight" is simulated with a
            # stronger dilation than the 0-2px random one in degrade().
            "train":  {"font": "sans",  "weight": None, "bold": 0.0},
            "id":     {"font": "sans",  "weight": None, "bold": 0.0},
            "font":   {"font": "serif", "weight": None, "bold": 0.0},
            "weight": {"font": "sans",  "weight": None, "bold": 1.0},
        },
        "classes": CLASSES_KANA,
    },
}

DEFAULT_SCRIPT = "devanagari"


def get(script=DEFAULT_SCRIPT):
    """Look up a script config, failing loudly on an unknown name."""
    if script not in SCRIPTS:
        raise KeyError(f"unknown script {script!r}; "
                       f"choose from {sorted(SCRIPTS)}")
    return SCRIPTS[script]
