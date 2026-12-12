
# 📩 Support Ticket Sorter

**Live demo:** https://support-ticket-sorter.streamlit.app
(Free hosting, so the first load may take about a minute.)

## What it does
Paste a customer message. The app shows:
- **Type** of the message (27 types, like get_refund or track_order)
- **Urgency** (High, Medium, Low)
- **Mood** (Angry, Upset, Calm)
- **Confidence**, and a **"Needs human check"** warning when it is below 70%
- An editable **draft reply** for the support agent

![Sign up message](shot1.png)
![Angry message](shot2.png)
![Shipping address message](shot3.png)
![Needs human check: the model was unsure and wrong here, but it warned the agent](shot4.png)

## Why
Support teams get thousands of messages a day. Sorting them by hand is slow,
and angry or urgent customers have to wait. This tool sorts a message in about a second.

## How it works
1. **Data:** Bitext customer support dataset (26,872 messages, 27 types, made by a computer), from Hugging Face. License: CDLA-Sharing-1.0.
2. **Baseline:** TF-IDF + Logistic Regression.
3. **Main model:** DistilBERT, fine-tuned for 27 types.
4. **Messy text fix:** I added messy copies of 8,000 training messages (typos, "u", "pls") and about 110 messages I wrote myself.
5. **Urgency and mood:** simple rules (word lists and message type). They are not learned by a model.
6. **Draft replies:** templates for each type, with blanks for the agent to fill.
7. **App:** Streamlit. The model is stored on Hugging Face, and the code is on GitHub.

## Results
| Test | Score |
|---|---|
| Logistic Regression, clean test (5,375 messages) | 99.5% |
| DistilBERT (final), clean test (5,375 messages) | 99.87% |
| My hand-written messy test (20 messages), after each round of improving the training |

## Known limits (please read)
- The data is **made by a computer**. Real tickets are messier, so the clean scores are too high.
- I wrote both the messy test messages and the extra training messages, in a similar style. So the messy scores are **optimistic and not an independent test**. A fair test needs messages written by other people.
- Urgency and mood are **rules**. They miss polite anger and sarcasm.
- Some types overlap, like `get_refund` and `track_refund`. A wrong answer can still have high confidence, so the warning does not catch every mistake.
- English only. Replies are templates, not smart writing.

## Run it on your laptop
