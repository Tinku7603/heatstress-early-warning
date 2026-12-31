"""Answer plain ward forecast questions in code, so no number or claim is made up."""
import csv
import difflib
import re
import unicodedata

from rag import tools

with open("heatdata/wards_ahmedabad.csv", encoding="utf-8-sig") as f:
    WARDS = [line.split(",")[0].strip() for line in f
             if line.strip() and not line.startswith("#")][1:]

HINGLISH = {"m", "mein", "me", "hai", "h", "kya", "kaam", "kaha", "kal", "aaj",
            "rhega", "rahega", "se", "aur", "krna", "karna", "garmi", "bahar"}
# Questions about symptoms must never get a forecast template.
SYMPTOMS = ("dizzy", "faint", "sweat", "chakkar", "behosh", "loo ", "ulti",
            "headache", "sar dard", "tabiyat")


HINDI_WARDS = {
    "मणिनगर": "maninagar", "वटवा": "vatva", "नरोडा": "naroda", "ओढव": "odhav",
    "बापूनगर": "bapunagar", "खड़िया": "khadia", "खाडिया": "khadia",
    "जमालपुर": "jamalpur", "दाणीलीमडा": "danilimda", "दानीलिमडा": "danilimda",
    "बहरामपुरा": "behrampura", "साबरमती": "sabarmati", "नवरंगपुरा": "navrangpura",
    "पालडी": "paldi", "पालड़ी": "paldi", "वेजलपुर": "vejalpur", "सरखेज": "sarkhej",
    "थलतेज": "thaltej", "बोडकदेव": "bodakdev", "चांदखेड़ा": "chandkheda",
    "चांदखेडा": "chandkheda", "नारणपुरा": "naranpura",
}


def _plain(text):
    # The same Hindi letter can be typed with or without a separate dot (nukta).
    return unicodedata.normalize("NFD", text).replace("\u093c", "")


def find_wards(words, text=""):
    found = []
    for hindi, name in HINDI_WARDS.items():
        if _plain(hindi) in _plain(text) and name not in found:
            found.append(name)
    for word in words:
        match = difflib.get_close_matches(
            word, [w.lower() for w in WARDS], n=1, cutoff=0.8)
        if match and match[0] not in found:
            found.append(match[0])
    return found


def find_day(words, text):
    if "parso" in words or "parson" in words or "day after" in text or "परसों" in text:
        return "day_after"
    if "kal" in words or "tomorrow" in words or "कल" in text.split():
        return "tomorrow"
    return "today"


# Opening sentence by risk level. Low risk is never promised as fully safe.
VERDICTS = {
    "hinglish": {
        "low": "Haan, {day} {ward} mein bahar ja sakte ho, garmi ka khatra kam lag raha hai. Paani saath rakhna.",
        "medium": "Ja sakte ho, par {day} {ward} mein savdhani rakhna. Beech-beech mein chhaaon mein aaram karo aur paani peete raho.",
        "high": "Nahi, {day} {ward} mein garmi mein bahar niklna safe nahi lag raha. Zaroori na ho to andar hi raho.",
    },
    "english": {
        "low": "Yes, you can go out in {ward} {day}; the heat risk looks low. Carry water.",
        "medium": "You can, but be careful in {ward} {day}. Take breaks in the shade and keep drinking water.",
        "high": "No, going out in the heat in {ward} {day} does not look safe. Stay indoors unless you have to go.",
    },
    "hindi": {
        "low": "हाँ, {day} {ward} में बाहर जा सकते हैं, गर्मी का खतरा कम लग रहा है। पानी साथ रखें।",
        "medium": "जा सकते हैं, पर {day} {ward} में सावधानी रखें। बीच-बीच में छाँव में आराम करें और पानी पीते रहें।",
        "high": "नहीं, {day} {ward} में गर्मी में बाहर निकलना सुरक्षित नहीं लग रहा। ज़रूरी न हो तो अंदर ही रहें।",
    },
}

DAY_NAMES = {"hinglish": ("aaj", "kal", "parson"),
             "english": ("today", "tomorrow", "the day after tomorrow"),
             "hindi": ("आज", "कल", "परसों")}

WORK = {"hinglish": " Sabse garam time par har ghante sirf {w:.0f}% samay hi kaam karo.",
        "english": " At the hottest time, work only {w:.0f}% of each hour.",
        "hindi": " सबसे गर्म समय पर हर घंटे सिर्फ़ {w:.0f}% समय काम करें।"}


def day_name(date, lang):
    for offset, key in enumerate(("today", "tomorrow", "day_after")):
        if tools._date_for(key) == date:
            return DAY_NAMES[lang][offset]
    return date


def verdict(risk, ward, date, lang):
    return VERDICTS[lang][risk].format(ward=ward, day=day_name(date, lang))


def _daily(data, lang):
    htsi, temp = data["peak_htsi"], data["max_temperature_c"]
    work, amc = data["lowest_work_percent_per_hour"], data["amc_alert"]
    warned = amc not in (None, "None")
    if data["heat_stress_alert"] or warned or data["band"] in ("Danger", "Extreme"):
        risk = "high"
    elif data["band"] == "Warning" or (work is not None and work < 100):
        risk = "medium"
    else:
        risk = "low"
    reply = verdict(risk, data["ward"], data["date"], lang)
    if work is not None and work < 100:
        reply += (WORK[lang].format(w=work) if work >= 1 else
                  {"hinglish": " Sabse garam time par bahar kaam bilkul mat karo.",
                   "english": " Do not work outdoors at the hottest time.",
                   "hindi": " सबसे गर्म समय पर बाहर काम बिल्कुल न करें।"}[lang])
    reply += {"hinglish": f"\n(Max {temp}°C, HTSI {htsi}. Ye forecast hai, guarantee nahi.)",
              "english": f"\n(Max {temp}°C, HTSI {htsi}. This is a forecast, not a guarantee.)",
              "hindi": f"\n(अधिकतम {temp}°C, HTSI {htsi}। यह पूर्वानुमान है, गारंटी नहीं।)"}[lang]
    if warned:
        reply += f"\nAMC warning: {amc}"
    if "NOT REAL" in data["source"]:
        reply += "\nWARNING: synthetic data, NOT a real forecast."
    return reply


def describe_hindi(data):
    if "error" in data or data["peak_htsi"] is None:
        return "इसका डेटा उपलब्ध नहीं है, इसे सुरक्षित न समझें।"
    return _daily(data, "hindi")


def describe(data, hinglish):
    if "error" in data:
        return ("Iska data abhi mere paas nahi hai, andaaza nahi lagaunga."
                if hinglish else "I do not have data for this, so I will not guess.")
    if data["peak_htsi"] is None:
        return (f"{data['ward']}: data nahi hai, ise safe mat samjhiye." if hinglish
                else f"{data['ward']}: data is missing. Do not treat this as safe.")
    return _daily(data, "hinglish" if hinglish else "english")


def answer(question):
    """Return a reply for a ward question, or None to let the LLM handle it."""
    text = question.lower()
    words = re.findall(r"[a-z]+", text)
    wards = find_wards(words, text)
    if not 1 <= len(wards) <= 2 or any(s in text for s in SYMPTOMS):
        return None
    hinglish = len(HINGLISH & set(words)) >= 2
    day = find_day(words, text)
    results = [tools.get_ward_forecast(w, day) for w in wards]
    if re.search(r"[\u0900-\u097f]", text):
        return ("\n".join(describe_hindi(r) for r in results)
                )
    reply = "\n".join(describe(r, hinglish) for r in results)

    if len(results) == 2 and all(r.get("peak_htsi") is not None for r in results):
        a, b = results
        if a["peak_htsi"] == b["peak_htsi"]:
            reply += ("\nDono ka HTSI barabar hai." if hinglish
                      else "\nBoth have the same HTSI.")
        else:
            low = min(results, key=lambda r: r["peak_htsi"])["ward"]
            reply += (f"\n{low} mein heat stress kam hai." if hinglish
                      else f"\n{low} has lower heat stress.")
    return reply
