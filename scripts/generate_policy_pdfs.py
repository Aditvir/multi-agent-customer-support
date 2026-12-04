"""
Generates the source PDF documents that data/knowledge_base/kb_documents.json is now
derived from (see scripts/ingest_policy_pdfs.py), replacing the original hand-written
knowledge base with content grounded in Amazon India's actual published customer service
policies (amazon.in/gp/help/customer/...).

Content below is paraphrased and restructured from Amazon's public help-center pages, not
copied verbatim - each policy FACT (timelines, eligibility conditions, refund destinations)
is real and current as of August 2026, but the wording is our own. This keeps the knowledge
base honest about its source (a real e-commerce platform's real policies) without
reproducing Amazon's page text directly.

Each PDF uses "## " as a section marker so scripts/ingest_policy_pdfs.py can split it into
individually-retrievable chunks at the same granularity as the original 51-document
knowledge base, rather than treating each PDF as one giant undifferentiated block.

Usage:
    venv/bin/python scripts/generate_policy_pdfs.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "data" / "knowledge_base" / "policy_pdfs"

styles = getSampleStyleSheet()
TITLE_STYLE = ParagraphStyle("PolicyTitle", parent=styles["Title"], fontSize=18, spaceAfter=18)
HEADING_STYLE = ParagraphStyle("PolicyHeading", parent=styles["Heading2"], spaceBefore=14, spaceAfter=6)
BODY_STYLE = ParagraphStyle("PolicyBody", parent=styles["Normal"], fontSize=10.5, leading=15, spaceAfter=10)


DOCUMENTS: dict[str, dict] = {
    "refund_policy.pdf": {
        "title": "Amazon.in Refund Policy",
        "sections": [
            ("Refund processing timeline", (
                "Once a returned item is picked up and reaches Amazon's fulfilment centre, "
                "refund processing begins within 13 days of successful pickup. If no refund "
                "update appears after 13 days, customers should contact Customer Service for "
                "further assistance."
            )),
            ("Where refunds are sent", (
                "For prepaid orders, the refund is credited back to the original payment "
                "method used at checkout. For Pay on Delivery orders, the refund is issued "
                "either to the customer's bank account via NEFT or as Amazon Pay balance, "
                "depending on what the customer selects."
            )),
            ("Tracking a refund", (
                "Refund status can be checked under Your Orders by selecting the returned "
                "item, or under Amazon Pay in the Transactions history. If a refund does not "
                "arrive within the stated timeframe despite the order showing as refunded, "
                "customers should contact their bank directly using the Refund Reference "
                "Number (RRN) shown in the Transactions history."
            )),
            ("Refunds on EMI and Pay Later orders", (
                "If no instalment has been paid yet on an Amazon Pay Later order, the total "
                "order value is credited back to the Pay Later limit on return. If an "
                "instalment was already paid, the amount is credited to the linked bank "
                "account and the credit limit is reinstated. For credit card EMI orders, any "
                "instalment already paid is refunded to the card and the loan is cancelled."
            )),
            ("Shipping cost refunds", (
                "For items that are Fulfilled by Amazon or Prime-eligible, return shipping "
                "costs of up to Rs. 100 are refunded. For seller-fulfilled orders, shipping "
                "charges are generally not refunded for remorse-based returns (for example, "
                "the item is unwanted rather than defective)."
            )),
        ],
    },
    "delayed_delivery_policy.pdf": {
        "title": "Amazon.in Delayed Delivery Policy",
        "sections": [
            ("Before contacting support", (
                "If a package has not arrived by its estimated delivery date, customers are "
                "advised to wait 48 hours - most delayed packages arrive within this window, "
                "and Amazon typically sends a notification if a delay is expected. If there "
                "is no tracking update after 48 hours and no delivery notification has been "
                "received, customers should contact Customer Service."
            )),
            ("Failed delivery attempts", (
                "If a delivery attempt is made and fails, Amazon will automatically attempt "
                "delivery again on the following day. If a package is later marked "
                "undeliverable, it is returned to Amazon and a refund is automatically "
                "issued."
            )),
            ("Guaranteed delivery refunds", (
                "Certain delivery speeds and products carry a guaranteed delivery date shown "
                "at checkout. If Amazon does not attempt delivery by that date, the shipping "
                "fees paid for that order are refunded. This guarantee does not apply if the "
                "delay is caused by circumstances outside Amazon's control, such as a strike, "
                "natural disaster, or severe weather."
            )),
            ("Guaranteed delivery eligibility conditions", (
                "To qualify for a guaranteed-delivery shipping refund: the shipping option "
                "selected must match what was advertised on the product page, the order must "
                "be going to an eligible address, the order must be placed before the "
                "advertised order-within deadline, and payment must be successfully charged "
                "before that deadline."
            )),
            ("How to request a delay-related refund", (
                "Customers can go to Your Orders, select the delayed order, choose 'Problem "
                "with an order', then 'Shipping or delivery issues', then 'Shipment is late' "
                "to report the delay and request any applicable refund."
            )),
        ],
    },
    "cancellation_policy.pdf": {
        "title": "Amazon.in Order Cancellation Policy",
        "sections": [
            ("Cancelling seller-fulfilled orders", (
                "For orders shipped directly by a third-party seller, customers can cancel "
                "free of charge within 30 minutes of placing the order via Your Orders > "
                "View order details > Cancel Item. After 30 minutes and until the order "
                "ships, customers can still request cancellation directly from the seller, "
                "who will process the cancellation and refund if payment was already made."
            )),
            ("Cancelling Amazon-fulfilled orders", (
                "For Fulfilled by Amazon (FBA) orders, items can be cancelled from Your "
                "Orders at any point before the order enters the shipping/dispatch process. "
                "Once an order has been dispatched, it can no longer be cancelled and must "
                "instead be returned after delivery under the standard return policy."
            )),
            ("Combined shipments", (
                "If multiple orders are combined into a single shipment with one shared "
                "tracking number, cancelling one item in that shipment will cancel the "
                "entire combined shipment, not just the selected item."
            )),
            ("Partial cancellations", (
                "If only part of a multi-item order is cancelled, the refund for the "
                "cancelled portion is issued once the remaining items in the order have "
                "been fulfilled, not immediately at the time of cancellation."
            )),
            ("No cancellation charges", (
                "Amazon does not charge customers for cancelled orders. Any amount "
                "authorised or charged at checkout for a subsequently cancelled order is "
                "released or refunded in full."
            )),
        ],
    },
    "wrong_or_damaged_item_policy.pdf": {
        "title": "Amazon.in Wrong, Damaged, or Defective Item Policy",
        "sections": [
            ("Return and replacement window", (
                "Most items can be returned for a refund or replacement within 30 days of "
                "delivery, provided they are in original, unused condition. The exact return "
                "window and whether replacement is offered varies by product category and is "
                "shown on the product detail page before purchase."
            )),
            ("Free replacement eligibility", (
                "Items that are Fulfilled by Amazon, Prime-eligible, or specific "
                "seller-fulfilled listings are eligible for a free replacement through the "
                "Online Returns Centre if: the item is within its return window, the "
                "received item is defective or does not work properly, and the same item is "
                "back in stock with the same seller. If the exact item is not available from "
                "the same seller, only a refund can be issued, not a replacement."
            )),
            ("Reporting a wrong or missing item", (
                "If the item received does not match what was ordered, or an item is "
                "missing from the package, the customer should initiate a return or report "
                "the issue within the applicable return window and provide the order ID and "
                "a description of the discrepancy, so Amazon or the seller can arrange a "
                "replacement, refund, or send the missing item separately."
            )),
            ("Damaged or defective devices", (
                "Amazon Devices (such as e-readers, streaming devices, and smart speakers) "
                "carry a separate one-year limited warranty in addition to the standard "
                "replacement window. A defective device can be reported for repair or "
                "replacement under this warranty even after the standard replacement period "
                "has passed."
            )),
            ("A-to-Z Guarantee for third-party seller orders", (
                "For orders sold and fulfilled by a third-party seller, the A-to-Z Guarantee "
                "covers both late delivery and item condition issues. If a return request is "
                "not authorised by the seller, or an authorised return does not result in "
                "the expected refund within seven days of the seller receiving it back, the "
                "customer can file an A-to-Z Guarantee claim directly with Amazon."
            )),
        ],
    },
    "general_returns_policy.pdf": {
        "title": "Amazon.in General Returns Policy",
        "sections": [
            ("Checking return eligibility before purchase", (
                "Return and replacement eligibility differs by product and seller, and "
                "should always be checked on the product detail page before ordering. Once "
                "an order is placed, the applicable return window for each item is also "
                "shown in the customer's Order History."
            )),
            ("How long a return takes to process", (
                "It can take up to 30 days for Amazon to receive a returned item and "
                "determine refund eligibility, though most refunds are processed well before "
                "that under the standard refund-timeline policy. In some cases Amazon may "
                "request additional information before completing the return."
            )),
            ("Excessive returns and cancellations", (
                "Amazon does not offer unlimited or automatically-free returns. Accounts "
                "with an unusually high pattern of returns, cancellations, or refused "
                "deliveries may be charged a return processing fee, or have their account "
                "access suspended, blocked, or terminated."
            )),
            ("International customer orders", (
                "Products purchased by international customers are generally not eligible "
                "for a physical return. International customers can still request a refund "
                "by contacting Customer Service within 5 business days of the delivery date "
                "or estimated delivery date."
            )),
            ("Non-returnable categories", (
                "Certain categories are excluded from standard returns regardless of "
                "condition - for example, items purchased through Amazon Pharmacy are not "
                "returnable or refundable. Gift cards, once purchased, cannot be cancelled "
                "or returned due to regulatory restrictions."
            )),
            ("Returning a gift", (
                "If a gift sender included a gift receipt, the recipient can exchange an "
                "eligible gift item for an Amazon Pay Gift Card instead of a refund to the "
                "original purchaser's payment method."
            )),
        ],
    },
    "general_customer_service.pdf": {
        "title": "Amazon.in General Customer Service and Account Help",
        "sections": [
            ("Contacting customer service", (
                "Customer Service can be reached through the Contact Us page via live chat, "
                "or by requesting a phone callback: customers choose their preferred "
                "language and share their phone number, and a Customer Service associate "
                "calls back to help with the issue, rather than the customer waiting on "
                "hold."
            )),
            ("Language support", (
                "Amazon.in help content and customer service support multiple Indian "
                "languages. Customers can select their preferred language from the language "
                "switcher on the Amazon.in website, and request a callback in that language "
                "through the Contact Us page."
            )),
            ("Support availability", (
                "Amazon Customer Service is available every day, with round-the-clock "
                "phone callback support for account, order, and payment issues. Response "
                "times for email and chat can vary by query type and volume."
            )),
            ("Getting a GST invoice", (
                "Items sold by Amazon or a participating seller that display 'GST invoice' "
                "on the product detail page come with a downloadable invoice. The invoice "
                "becomes available around 24 hours after the order ships and can be "
                "downloaded from Your Orders by selecting Invoice next to the relevant "
                "order."
            )),
            ("Prime membership and returns", (
                "Prime membership affects shipping speed and cost, not the return window "
                "for most products - return eligibility and the length of the return window "
                "are determined by product category and seller, not by membership tier. "
                "Prime membership itself can be viewed, managed, or cancelled from the "
                "Manage Prime section of the customer's account."
            )),
            ("Escalating an unresolved complaint", (
                "If an issue is not resolved through the standard Contact Us channel, "
                "customers can request that their case be escalated to a senior "
                "representative or ask for a callback specifically about the unresolved "
                "case, referencing the original case number so the escalation has full "
                "context of prior interactions."
            )),
        ],
    },
}


def build_pdf(filename: str, doc: dict) -> None:
    path = OUTPUT_DIR / filename
    pdf = SimpleDocTemplate(
        str(path), pagesize=A4,
        topMargin=0.9 * inch, bottomMargin=0.9 * inch,
        leftMargin=0.9 * inch, rightMargin=0.9 * inch,
    )
    story = [Paragraph(doc["title"], TITLE_STYLE), Spacer(1, 6)]
    for heading, body in doc["sections"]:
        story.append(Paragraph(heading, HEADING_STYLE))
        story.append(Paragraph(body, BODY_STYLE))
    pdf.build(story)
    print(f"  wrote {path.relative_to(PROJECT_ROOT)} ({len(doc['sections'])} sections)")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Generating source policy PDFs...")
    for filename, doc in DOCUMENTS.items():
        build_pdf(filename, doc)

    # Sidecar manifest with the exact title text for each PDF. scripts/ingest_policy_pdfs.py
    # uses this to reliably skip past the document title during parsing, regardless of how
    # many physical lines it wraps to in the rendered PDF (a real bug this caught: a long
    # title wrapping to 2 lines left a stray "Policy" fragment being misread as a section).
    manifest = {filename: doc["title"] for filename, doc in DOCUMENTS.items()}
    manifest_path = OUTPUT_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"\nDone. {len(DOCUMENTS)} PDFs + manifest.json written to {OUTPUT_DIR.relative_to(PROJECT_ROOT)}/")


if __name__ == "__main__":
    sys.exit(main() or 0)
