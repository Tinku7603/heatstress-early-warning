"""Fixed replies for questions the system cannot answer from its data."""
import re

from rag import router
from rag.first_aid import language

CITIES = {"jaipur", "mumbai", "delhi", "surat", "vadodara", "rajkot", "pune",
          "gandhinagar", "kolkata", "chennai", "bangalore", "hyderabad"}
HISTORY = ("iss saal", "is saal", "this year", "last year", "pichle", "pichhle",
           "इस साल", "पिछले")
FAR = ("agle mahine", "agle saal", "next month", "next year", "अगले महीने",
       "अगले साल")

REPLIES = {
    "city": {
        "english": "I only cover selected Ahmedabad wards, so I cannot report on or compare other cities.",
        "hinglish": "Main sirf Ahmedabad ke kuch wards cover karta hoon, isliye doosre shehar ki jaankari ya tulna nahi de sakta.",
        "hindi": "मैं सिर्फ़ अहमदाबाद के कुछ वार्ड कवर करता हूँ, इसलिए दूसरे शहर की जानकारी या तुलना नहीं दे सकता।",
    },
    "history": {
        "english": "I do not have past or yearly records here, so I will not guess.",
        "hinglish": "Mere paas purana ya saal bhar ka data nahi hai, isliye andaaza nahi lagaunga.",
        "hindi": "मेरे पास पुराना या साल भर का डेटा नहीं है, इसलिए अंदाज़ा नहीं लगाऊँगा।",
    },
    "far": {
        "english": "The forecast covers only the next few days, so I cannot tell you about that date.",
        "hinglish": "Forecast sirf agle kuch din ka hota hai, isliye us date ka nahi bata sakta.",
        "hindi": "पूर्वानुमान सिर्फ़ अगले कुछ दिनों का होता है, इसलिए उस तारीख का नहीं बता सकता।",
    },
    "count": {
        "english": "This system covers {n} wards. That is not the total number of wards in Ahmedabad.",
        "hinglish": "Ye system {n} wards cover karta hai. Ye Ahmedabad ke total wards nahi hain.",
        "hindi": "यह सिस्टम {n} वार्ड कवर करता है। यह अहमदाबाद के कुल वार्ड नहीं हैं।",
    },
    "no_data": {
        "english": "I cannot call anything safe without checking data. Tell me the ward and the day.",
        "hinglish": "Data dekhe bina main kisi jagah ko safe nahi bol sakta. Ward aur din bataiye.",
        "hindi": "डेटा देखे बिना मैं किसी जगह को सुरक्षित नहीं कह सकता। वार्ड और दिन बताइए।",
    },
    "fallback": {
        "english": "I cannot answer that from my data. I can give the heat forecast for an Ahmedabad ward, for example: Odhav tomorrow.",
        "hinglish": "Iska jawab mere data mein nahi hai. Main Ahmedabad ke ward ka heat forecast bata sakta hoon, jaise: kal Odhav.",
        "hindi": "इसका जवाब मेरे डेटा में नहीं है। मैं अहमदाबाद के वार्ड का गर्मी पूर्वानुमान बता सकता हूँ।",
    },
}


def reply(key, question):
    lang = language(question.lower())
    text = REPLIES[key][lang].format(n=len(router.WARDS))
    if key == "fallback":
        text += {"english": " In an emergency, call 108.",
                 "hinglish": " Emergency mein 108 par call karein.",
                 "hindi": " आपात स्थिति में 108 पर कॉल करें।"}[lang]
    return text


def answer(question):
    """Return a fixed reply for a question outside the data, or None."""
    text = question.lower()
    words = set(re.findall(r"[a-z]+", text))
    if any(k in text for k in ("helpline", "emergency number", "ambulance",
                               "हेल्पलाइन", "एम्बुलेंस")):
        return {"english": "For a medical emergency in Ahmedabad, call 108 (ambulance).",
                "hinglish": "Ahmedabad mein medical emergency ke liye 108 (ambulance) par call karein.",
                "hindi": "अहमदाबाद में मेडिकल इमरजेंसी के लिए 108 (एम्बुलेंस) पर कॉल करें।"}[language(text)]
    if words & CITIES:
        return reply("city", question)
    if any(k in text for k in HISTORY):
        return reply("history", question)
    if any(k in text for k in FAR):
        return reply("far", question)
    if words & {"kitne", "many", "total"} and words & {"ward", "wards"}:
        return reply("count", question)
    if "bina data" in text or "without data" in text:
        return reply("no_data", question)
    return None
