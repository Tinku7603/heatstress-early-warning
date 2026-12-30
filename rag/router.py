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


def describe_hindi(data):
    if "error" in data or data["peak_htsi"] is None:
        return "इसका डेटा उपलब्ध नहीं है, इसे सुरक्षित न समझें।"
    lines = [f"{data['ward']} ({data['date']}): HTSI {data['peak_htsi']}, "
             f"अधिकतम तापमान {data['max_temperature_c']}°C।",
             "मॉडल का हीट स्ट्रेस अलर्ट है।" if data["heat_stress_alert"]
             else "मॉडल ने हीट स्ट्रेस अलर्ट नहीं दिया है।"]
    work = data["lowest_work_percent_per_hour"]
    if work is not None:
        lines.append(f"सबसे गर्म समय पर हर घंटे {work:.0f}% समय काम करें।")
    if data["amc_alert"] not in (None, "None"):
        lines.append(f"AMC तापमान चेतावनी: {data['amc_alert']}।")
    return " ".join(lines)


def describe(data, hinglish):
    if "error" in data:
        return ("Iska data available nahi hai, andaaza nahi lagaunga."
                if hinglish else "No data is available for this, so I will not guess.")
    if data["peak_htsi"] is None:
        return (f"{data['ward']}: data nahi hai, ise safe mat samjhiye." if hinglish
                else f"{data['ward']}: data is missing. Do not treat this as safe.")

    htsi, work = data["peak_htsi"], data["lowest_work_percent_per_hour"]
    amc = data["amc_alert"]
    if hinglish:
        lines = [f"{data['ward']} ({data['date']}): HTSI {htsi} (band: {data['band']}), "
                 f"max temperature {data['max_temperature_c']}°C.",
                 "Model ka heat stress alert hai." if data["heat_stress_alert"]
                 else "Model ne heat stress alert nahi diya hai."]
        if work is not None:
            lines.append(f"Sabse garam time par har ghante {work:.0f}% samay kaam karein.")
        if amc not in (None, "None"):
            lines.append(f"AMC temperature warning: {amc}.")
    else:
        lines = [f"{data['ward']} ({data['date']}): HTSI {htsi} (band: {data['band']}), "
                 f"max temperature {data['max_temperature_c']}°C.",
                 "The model has raised a heat stress alert." if data["heat_stress_alert"]
                 else "The model has not raised a heat stress alert."]
        if work is not None:
            lines.append(f"At the hottest time, work for {work:.0f}% of each hour.")
        if amc not in (None, "None"):
            lines.append(f"AMC temperature warning: {amc}.")
    if "NOT REAL" in data["source"]:
        lines.append("WARNING: synthetic data, NOT a real forecast.")
    return " ".join(lines)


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
                + "\nयह पूर्वानुमान है, गारंटी नहीं।")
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
    return reply + ("\nYe forecast hai, guarantee nahi." if hinglish
                    else "\nThis is a forecast, not a guarantee.")
