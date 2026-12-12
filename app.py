import re, json
import pandas as pd
import streamlit as st
from transformers import pipeline

st.set_page_config(page_title="Ticket Sorter", page_icon="📩")

@st.cache_resource
def load_model():
    name = "sreelakshmi-s/ticket-sorter-distilbert"
    return pipeline("text-classification", model=name,
                    tokenizer=name, top_k=3)

clf = load_model()
data = json.load(open("replies.json"))
replies, openers = data["replies"], data["openers"]

def clean(text):
    text = re.sub(r"[^a-z\s]", " ", str(text).lower())
    return re.sub(r"\s+", " ", text).strip()

angry_words = ["angry", "worst", "terrible", "horrible", "useless", "ridiculous",
               "unacceptable", "disgusting", "fed up", "sick of", "furious",
               "scam", "cheat", "waste", "never again", "bloody", "damn"]
upset_words = ["disappointed", "frustrated", "not happy", "unhappy",
               "annoyed", "upset", "disappointing"]
urgent_words = ["urgent", "asap", "immediately", "right now", "not working",
                "charged twice", "twice", "deducted", "fraud", "worst", "angry"]
high_intents = ["payment_issue", "complaint", "get_refund",
                "contact_human_agent", "track_refund"]
medium_intents = ["cancel_order", "change_order", "track_order",
                  "change_shipping_address", "recover_password",
                  "registration_problems", "check_cancellation_fee"]

def get_mood(text, intent):
    t = text.lower()
    if any(w in t for w in angry_words):
        return "Angry"
    if any(w in t for w in upset_words) or "!" in t or text.isupper() or intent == "complaint":
        return "Upset"
    return "Calm"

def get_urgency(text, intent, mood):
    t = text.lower()
    level = "Low"
    if intent in medium_intents:
        level = "Medium"
    if intent in high_intents or any(w in t for w in urgent_words):
        level = "High"
    if mood == "Angry" and level == "Low":
        level = "Medium"
    return level

def analyze(text, threshold=0.70):
    out = clf(clean(text))
    if isinstance(out[0], list):
        out = out[0]
    intent, conf = out[0]["label"], out[0]["score"]
    mood = get_mood(text, intent)
    return {"type": intent, "confidence": float(conf), "mood": mood,
            "urgency": get_urgency(text, intent, mood),
            "needs_human_check": conf < threshold,
            "top3": [(o["label"], round(o["score"], 2)) for o in out]}

def draft_reply(r):
    body = replies.get(r["type"], "Thank you for your message. Please share more details so I can help.")
    text = openers[r["mood"]] + " " + body + "\n\nBest regards,\n[Your name]"
    if r["needs_human_check"]:
        text = "[CHECK FIRST: the AI is not sure about the type of this message]\n\n" + text
    return text

# ---------- Page ----------
st.title("📩 Support Ticket Sorter")
st.caption("Paste a customer message. The tool finds the type, urgency, and mood, and drafts a reply.")

st.session_state.setdefault("msg", "")
def set_msg(t):
    st.session_state.msg = t

examples = {"💳 Charged twice": "u charged me twice this is a scam",
            "🔑 Login problem": "cant login to my acount pls help",
            "📦 Late parcel": "where is my parcel its been 2 weeks!!",
            "🙋 Real person": "i want to talk to a real person"}
cols = st.columns(len(examples))
for col, (label, text) in zip(cols, examples.items()):
    col.button(label, on_click=set_msg, args=(text,), use_container_width=True)

msg = st.text_area("Customer message", key="msg", height=120)

if st.button("Analyze", type="primary") and msg.strip():
    r = analyze(msg)
    colors = {"High": "#e74c3c", "Medium": "#f39c12", "Low": "#27ae60",
              "Angry": "#e74c3c", "Upset": "#f39c12", "Calm": "#27ae60"}
    def badge(name, value):
        return (f"<span style='background:{colors[value]};color:white;padding:6px 16px;"
                f"border-radius:20px;font-weight:600;margin-right:8px'>{name}: {value}</span>")
    st.markdown(badge("Urgency", r["urgency"]) + badge("Mood", r["mood"]), unsafe_allow_html=True)
    st.subheader(r["type"].replace("_", " ").title())
    st.progress(min(r["confidence"], 1.0), text=f"Confidence: {int(r['confidence'] * 100)}%")
    if r["needs_human_check"]:
        st.warning("⚠️ Needs human check. The model is not sure about the type.")
    st.caption("Top 3 guesses")
    st.bar_chart(pd.DataFrame(r["top3"], columns=["type", "score"]).set_index("type"))
    st.text_area("Draft reply (the agent edits before sending)", draft_reply(r), height=220)
