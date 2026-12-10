import os
import pandas as pd
import requests
import streamlit as st

API_URL = os.getenv("TICKET_API_URL", "http://127.0.0.1:8000/predict")

st.set_page_config(page_title="Support Ticket Classifier", page_icon="🎫", layout="centered")
st.title("🎫 Customer Support Ticket Classifier")
st.caption("Fine-tuned DistilBERT routing tickets across ACCOUNT, CANCEL, ORDER, PAYMENT, and REFUND.")

examples = {
    "Select an example ticket...": "",
    "Refund request": "I received a damaged package and need a refund to my card.",
    "Payment issue": "My card payment failed twice when trying to pay my invoice.",
    "Cancel subscription": "Please cancel my subscription before the next billing cycle.",
    "Order tracking": "Where is my order? It has been stuck in transit for four days.",
    "Account access": "I locked myself out of my account and cannot reset my password.",
}

choice = st.selectbox("Quick examples", list(examples.keys()))
ticket_text = st.text_area(
    "Support ticket message",
    value=examples[choice],
    height=130,
    placeholder="Enter customer support message here...",
)

if st.button("Classify Ticket", type="primary"):
    if not ticket_text.strip():
        st.warning("Please enter a non-empty support ticket message.")
    else:
        try:
            response = requests.post(API_URL, json={"text": ticket_text}, timeout=15)
            if response.status_code == 200:
                data = response.json()
                st.success(f"Predicted Category: **{data['label']}** ({data['score'] * 100:.2f}% confidence)")

                scores_df = pd.DataFrame(data["all_scores"])
                scores_df["confidence_%"] = (scores_df["score"] * 100).round(2)
                st.bar_chart(scores_df.set_index("label")["score"])
                st.dataframe(
                    scores_df[["label", "confidence_%"]].rename(
                        columns={"label": "Category", "confidence_%": "Confidence (%)"}
                    ),
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.error(f"API error ({response.status_code}): {response.text}")
        except requests.exceptions.RequestException as exc:
            st.error(f"Could not reach FastAPI backend at {API_URL}. Is uvicorn running? ({exc})")
