"""Decide what a question is asking for, by comparing it with example questions."""
from sentence_transformers import SentenceTransformer

from rag.first_aid import language

EXAMPLES = {
    "forecast": [
        "How hot will it be in this ward today?",
        "Is it safe to work outside tomorrow afternoon?",
        "Which ward has the least heat?",
        "kal yahan kitni garmi rahegi",
        "raat ko bahar ja sakte hain kya",
        "is area mein kaam karna theek rahega",
        "आज यहाँ तापमान कितना रहेगा?",
        "किस समय गर्मी सबसे ज़्यादा होगी?",
    ],
    "advice": [
        "How can I protect myself from the heat?",
        "What should I wear in summer?",
        "How much should workers drink?",
        "garmi se kaise bachein",
        "garmi mein kya peena chahiye",
        "mazdooron ko kya savdhani rakhni chahiye",
        "गर्मी से बचने के उपाय बताइए",
        "धूप में जाते समय क्या पहनें?",
    ],
    "no_data": [
        "Where is the nearest cooling centre or water point?",
        "Which month is usually the hottest here?",
        "What was the temperature last summer?",
        "Why is the old city hotter?",
        "yahan paani ki suvidha kahan milegi",
        "garmiyon mein temperature kahan tak jata hai",
        "may june mein alert kab tak rahega",
        "किस महीने में सबसे ज़्यादा गर्मी होती है?",
    ],
    "other": [
        "Who will win the cricket match?",
        "mujhe ek joke sunao",
        "आज की ख़बर क्या है?",
    ],
}

REPLIES = {
    "advice": {
        "english": "Stay out of the sun at peak hours, drink water, chaas or lemonade often, wear loose light-coloured clothes and rest in shade. In an emergency call 108.",
        "hinglish": "Dopahar ki dhoop se bachein, paani, chaas ya nimbu paani baar-baar piyein, dheele halke rang ke kapde pehnein aur chhaaon mein aaram karein. Emergency mein 108 par call karein.",
        "hindi": "दोपहर की धूप से बचें, पानी, छाछ या नींबू पानी बार-बार पिएँ, ढीले हल्के रंग के कपड़े पहनें और छाँव में आराम करें। आपात स्थिति में 108 पर कॉल करें।",
    },
    "no_data": {
        "english": "I do not have that information, so I will not guess. In an emergency call 108.",
        "hinglish": "Ye jaankari mere paas nahi hai, isliye andaaza nahi lagaunga. Emergency mein 108 par call karein.",
        "hindi": "यह जानकारी मेरे पास नहीं है, इसलिए अंदाज़ा नहीं लगाऊँगा। आपात स्थिति में 108 पर कॉल करें।",
    },
}

_model = SentenceTransformer("intfloat/multilingual-e5-small")
_labels = [label for label, items in EXAMPLES.items() for _ in items]
_vectors = _model.encode(["query: " + t for items in EXAMPLES.values() for t in items],
                         normalize_embeddings=True)


def classify(question):
    vector = _model.encode("query: " + question, normalize_embeddings=True)
    return _labels[int((_vectors @ vector).argmax())]


def answer(question):
    """Reply to advice and no-data questions; None means carry on as before."""
    label = classify(question)
    if label not in REPLIES:
        return None
    source = ("\nBased on: Ahmedabad Heat Action Plan p.25"
              if label == "advice" else "")
    return REPLIES[label][language(question.lower())] + source
