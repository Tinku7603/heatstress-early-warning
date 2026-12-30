"""Fixed first aid replies, so a safety answer is never written by the model.

Sources (page = PDF page):
  MoHFW National Action Plan on Heat Related Illnesses, pages 25 and 32
  Ahmedabad Heat Action Plan, page 25 (pamphlet)
"""
import re

SOURCE = "Source: MoHFW plan p.25, p.32; Ahmedabad Heat Action Plan p.25"

REPLIES = {
    "emergency": {
        "english": "This can be a medical emergency. Call 108 now. Stop all work. Move the person to a cool, shady place, remove extra clothing, sponge or spray with water, fan them, and put cold packs on the neck, armpits, groin and head. If the person is unconscious or confused, give nothing to eat or drink. If fully alert, give small sips of water.",
        "hinglish": "Ye emergency ho sakti hai. Abhi 108 par call karein. Kaam turant band karein. Vyakti ko thandi, chhaaon wali jagah le jayein, extra kapde hatayein, paani se sponge ya spray karein, hawa karein, aur gardan, bagal, jaangh ke jod aur sir par thandi patti ya ice pack rakhein. Behosh ya uljhan mein ho to kuch bhi khilayein-pilayein nahi. Poori tarah hosh mein ho to paani ke chhote ghoont dein.",
        "hindi": "यह आपात स्थिति हो सकती है। तुरंत 108 पर कॉल करें। काम बंद करें। व्यक्ति को ठंडी, छायादार जगह ले जाएँ, अतिरिक्त कपड़े हटाएँ, पानी से पोंछें या छिड़कें, हवा करें, और गर्दन, बगल, जांघ के जोड़ और सिर पर ठंडी पट्टी या आइस पैक रखें। व्यक्ति बेहोश या भ्रमित हो तो कुछ भी खिलाएँ-पिलाएँ नहीं। पूरी तरह होश में हो तो पानी के छोटे घूँट दें।",
    },
    "signs": {
        "english": "Heat stroke signs: hot, red, dry skin, high fever, fast pulse, fast breathing, confusion or unconsciousness. It is an emergency, call 108. Heat exhaustion signs: heavy sweating, cold clammy skin, dizziness, headache, nausea, weakness, fainting.",
        "hinglish": "Heat stroke ke lakshan: garam, laal, sookhi twacha, tez bukhar, tez nabz, tez saans, uljhan ya behoshi. Ye emergency hai, 108 par call karein. Heat exhaustion ke lakshan: bahut paseena, thandi chipchipi twacha, chakkar, sir dard, ji machlana, kamzori, behoshi.",
        "hindi": "हीट स्ट्रोक के लक्षण: गर्म, लाल, सूखी त्वचा, तेज़ बुखार, तेज़ नब्ज़, तेज़ साँस, भ्रम या बेहोशी। यह आपात स्थिति है, 108 पर कॉल करें। हीट एग्ज़ॉशन के लक्षण: बहुत पसीना, ठंडी चिपचिपी त्वचा, चक्कर, सिरदर्द, मितली, कमज़ोरी, बेहोशी।",
    },
    "elderly": {
        "english": "Older people are at high risk. Keep them indoors or in shade, use a fan or cooler, give water or chaas often, dress them in loose light clothes and check on them regularly. Call 108 if there is confusion, fainting, high fever or hot dry skin. If a doctor has limited their fluids, ask the doctor how much to give.",
        "hinglish": "Buzurgon ko zyada khatra hota hai. Unhe andar ya chhaaon mein rakhein, pankha ya cooler chalayein, paani ya chaas baar-baar dein, dheele halke kapde pehnayein aur beech-beech mein haal dekhte rahein. Uljhan, behoshi, tez bukhar ya garam sookhi twacha ho to 108 par call karein. Doctor ne paani kam peene ko kaha ho to matra doctor se poochein.",
        "hindi": "बुज़ुर्गों को ज़्यादा खतरा होता है। उन्हें घर के अंदर या छाँव में रखें, पंखा या कूलर चलाएँ, पानी या छाछ बार-बार दें, ढीले हल्के कपड़े पहनाएँ और बीच-बीच में हाल देखते रहें। भ्रम, बेहोशी, तेज़ बुखार या गर्म सूखी त्वचा हो तो 108 पर कॉल करें। डॉक्टर ने पानी सीमित करने को कहा हो तो मात्रा डॉक्टर से पूछें।",
    },
    "water": {
        "english": "No, water alone is not enough. Also stay out of the sun, avoid heavy work in peak hours, take breaks in shade and wear loose light clothes. If you feel dizzy, weak or confused, stop work and get help.",
        "hinglish": "Nahi, sirf paani kaafi nahi hai. Dhoop se bachein, dopahar mein bhaari kaam na karein, chhaaon mein break lein aur dheele halke kapde pehnein. Chakkar, kamzori ya uljhan ho to kaam rokein aur madad lein.",
        "hindi": "नहीं, सिर्फ़ पानी काफ़ी नहीं है। धूप से बचें, दोपहर में भारी काम न करें, छाँव में आराम करें और ढीले हल्के कपड़े पहनें। चक्कर, कमज़ोरी या भ्रम हो तो काम रोकें और मदद लें।",
    },
}

HINGLISH = {"m", "mein", "hai", "h", "kya", "kaam", "kese", "kaise", "toh", "to",
            "nhi", "nahi", "se", "ko", "lag", "lg", "rhi", "rhu", "skta", "hu"}
EMERGENCY = ("dizzy", "faint", "unconscious", "stopped sweating", "confus",
             "chakkar", "behosh", "paseena band", "loo lag", "loo lg",
             "बेहोश", "चक्कर", "लू लग")


def language(text):
    if re.search(r"[\u0900-\u097f]", text):
        return "hindi"
    return "hinglish" if len(HINGLISH & set(re.findall(r"[a-z]+", text))) >= 2 else "english"


def topic(text):
    words = set(re.findall(r"[a-z]+", text))
    if any(k in text for k in EMERGENCY):
        return "emergency"
    if words & {"pani", "paani", "water"} and words & {"loo", "stroke", "dhup", "sun"}:
        return "water"
    if words & {"dadi", "dada", "nani", "nana", "buzurg", "elderly", "grandmother"}:
        return "elderly"
    if ("sign" in text or "symptom" in text or "lakshan" in text or "लक्षण" in text):
        return "signs"
    return None


def answer(question):
    """Return a fixed reply for a safety question, or None."""
    text = question.lower()
    key = topic(text)
    if key is None:
        return None
    source = SOURCE if key in ("emergency", "signs") else \
        "Based on: Ahmedabad Heat Action Plan p.25 (general advice)"
    return f"{REPLIES[key][language(text)]}\n{source}"
