"""Answers that need hourly data or all wards. Numbers come from the project code."""
import re
from datetime import datetime, timedelta

import numpy as np

from dashboard.service import build_ward_detail, get_forecast
from rag import router, tools
from rag.first_aid import language

# name: (start hour, number of hours), local time
PERIODS = {
    "night": (19, 11), "lunch": (12, 3), "morning": (6, 5), "evening": (16, 3),
}
WORDS = {
    "night": {"raat", "night", "tonight"},
    "lunch": {"lunch", "dopahar", "dopehar", "afternoon", "noon"},
    "morning": {"subah", "subh", "morning"},
    "evening": {"shaam", "sham", "evening"},
}


def _series(ward, day, start, hours):
    """Rows of (local time, HTSI, air temperature) inside the window."""
    detail = build_ward_detail(get_forecast(), ward)
    date = datetime.fromisoformat(tools._date_for(day))
    first = date + timedelta(hours=start)
    last = first + timedelta(hours=hours)
    rows = []
    for stamp, htsi, temp in zip(detail["time"], detail["htsi"], detail["t_air"]):
        local = np.datetime64(stamp, "m").astype(datetime) + timedelta(minutes=330)
        if first <= local < last and htsi is not None and temp is not None:
            rows.append((local, htsi, temp))
    return rows if len(rows) == hours else None


def _missing(hinglish):
    return ("Is time ka poora data nahi hai, andaaza nahi lagaunga." if hinglish
            else "I do not have complete data for that time, so I will not guess.")


def _period(ward, day, period, hinglish, hindi=False):
    start, hours = PERIODS[period]
    rows = _series(ward, day, start, hours)
    if rows is None:
        return _missing(hinglish)
    htsi = max(r[1] for r in rows)
    low, high = min(r[2] for r in rows), max(r[2] for r in rows)
    lang = "hindi" if hindi else "hinglish" if hinglish else "english"
    risk = "high" if htsi >= 60 else "medium" if htsi >= 40 else "low"
    span = f"{start:02d}:00-{(start + hours) % 24:02d}:00"
    note = {"hindi": "यह पूर्वानुमान है, गारंटी नहीं।",
            "hinglish": "Ye forecast hai, guarantee nahi.",
            "english": "This is a forecast, not a guarantee."}[lang]
    return (router.verdict(risk, ward, tools._date_for(day), lang)
            + f"\n({span}: {low:.1f}-{high:.1f}°C, HTSI {htsi:.1f}. {note})")


def _all_wards(day, hinglish):
    data = tools.highest_risk_wards(day, count=len(router.WARDS))
    if "error" in data:
        return _missing(hinglish)
    lines = [f"{w['ward']}: {w['max_temperature_c']}°C (HTSI {w['peak_htsi']})"
             for w in sorted(data["wards"], key=lambda w: w["ward"])]
    head = (f"{data['date']} ko har ward ka max temperature:" if hinglish
            else f"Maximum temperature for each ward on {data['date']}:")
    if data["wards_without_data"]:
        lines.append(f"{data['wards_without_data']} wards: data nahi hai / no data.")
    return "\n".join([head] + lines)


def _coolest(day, hinglish):
    data = tools.highest_risk_wards(day, count=len(router.WARDS))
    if "error" in data or not data["wards"]:
        return _missing(hinglish)
    ward = data["wards"][-1]
    rows = _series(ward["ward"], day, 0, 24)
    if rows is None:
        return _missing(hinglish)
    # The 4 hours in a row with the lowest average HTSI, then temperature.
    start = min(range(21), key=lambda i: (sum(r[1] for r in rows[i:i + 4]),
                                          sum(r[2] for r in rows[i:i + 4])))
    span = f"{start:02d}:00-{start + 4:02d}:00"
    if hinglish:
        return (f"Covered wards mein {data['date']} ko sabse kam heat {ward['ward']} mein hai "
                f"(peak HTSI {ward['peak_htsi']}). Wahan sabse kam heat wale 4 ghante: {span}."
                "\nYe forecast hai, guarantee nahi.")
    return (f"Among covered wards on {data['date']}, {ward['ward']} has the lowest heat stress "
            f"(peak HTSI {ward['peak_htsi']}). Its 4 lowest hours: {span}."
            "\nThis is a forecast, not a guarantee.")


def _highest(day, lang):
    data = tools.highest_risk_wards(day, count=1)
    if "error" in data or not data["wards"]:
        return _missing(lang != "english")
    w, date = data["wards"][0], data["date"]
    return {"hindi": f"{date} को कवर किए गए वार्डों में सबसे ज़्यादा गर्मी का खतरा {w['ward']} में है (peak HTSI {w['peak_htsi']})।\nयह पूर्वानुमान है, गारंटी नहीं।",
            "hinglish": f"{date} ko covered wards mein sabse zyada heat {w['ward']} mein hai (peak HTSI {w['peak_htsi']}).\nYe forecast hai, guarantee nahi.",
            "english": f"Among covered wards on {date}, {w['ward']} has the highest heat stress (peak HTSI {w['peak_htsi']}).\nThis is a forecast, not a guarantee."}[lang]


HINDI_PERIODS = {"night": "रात", "lunch": "दोपहर", "morning": "सुबह", "evening": "शाम"}


# Words that ask about the temperature now, and words that mean a season instead.
TEMP_WORDS = ("temp", "tapman", "taapman", "तापमान", "kitni garmi", "kitna garam",
              "how hot", "कितनी गर्मी")
SEASON_WORDS = ("month", "mahin", "महीन", "summer", "garmiyon", "गर्मियों",
                "may june", "last ", "history")


def _city(day, lang):
    """Temperature range over the covered wards, for questions with no ward."""
    data = tools.highest_risk_wards(day, count=len(router.WARDS))
    if "error" in data or not data["wards"]:
        return _missing(lang != "english")
    wards = [w for w in data["wards"] if w["max_temperature_c"] is not None]
    low = min(w["max_temperature_c"] for w in wards)
    hot = max(wards, key=lambda w: w["max_temperature_c"])
    high, name = hot["max_temperature_c"], hot["ward"]
    when = router.day_name(data["date"], lang)
    return {
        "hinglish": f"Ahmedabad ke jin wards ko main cover karta hoon, wahan {when} max temperature {low} se {high}°C ke beech rahega. Sabse zyada {name} mein.\n(Ye forecast hai, guarantee nahi. Kisi ward ka naam likhoge to uska haal bataunga.)",
        "english": f"Across the Ahmedabad wards I cover, the maximum temperature {when} is {low} to {high}°C, highest in {name}.\n(This is a forecast, not a guarantee. Name a ward for details.)",
        "hindi": f"अहमदाबाद के जिन वार्डों को मैं कवर करता हूँ, वहाँ {when} अधिकतम तापमान {low} से {high}°C रहेगा। सबसे ज़्यादा {name} में।\n(यह पूर्वानुमान है, गारंटी नहीं। वार्ड का नाम लिखें तो उसका हाल बताऊँगा।)",
    }[lang]


def answer(question):
    """Return a reply for time-of-day or all-ward questions, or None."""
    text = question.lower()
    words = re.findall(r"[a-z]+", text)
    hinglish = language(text) != "english" or len(router.HINGLISH & set(words)) >= 1
    day = router.find_day(words, text)
    wards = router.find_wards(words, text)
    names = {w.lower(): w for w in router.WARDS}

    hindi = language(text) == "hindi"
    if not wards:
        if (re.search(r"(sbse|sabse) (jyada|zyada)|highest|सबसे ज़्यादा|सबसे ज्यादा", text)
                and ("ward" in text or "वार्ड" in text)):
            return _highest(day, language(text))
        if re.search(r"(sbse|sabse) (km|kam)|lowest|coolest", text):
            return _coolest(day, hinglish)
        if set(words) & {"sbhi", "sabhi", "sare", "saare", "all"} and "ward" in text:
            return _all_wards(day, hinglish)
        if (any(k in text for k in TEMP_WORDS)
                and not any(k in text for k in SEASON_WORDS)):
            lang = language(text)
            if lang == "english" and hinglish:
                lang = "hinglish"
            return _city(day, lang)
        return None

    if len(wards) != 1 or any(s in text for s in router.SYMPTOMS):
        return None
    periods = [p for p, keys in WORDS.items()
               if keys & set(words) or HINDI_PERIODS[p] in text]
    # Two periods (morning and evening) means a comparison: report both.
    if not periods:
        return None
    return "\n".join(_period(names[wards[0]], day, p, hinglish, hindi)
                     for p in periods)
