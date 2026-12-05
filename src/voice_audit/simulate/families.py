"""Disjoint train/dev/test utterance template families and slot pools for simulation.

Invariant: Template phrases are partitioned cleanly across 'train', 'dev', and 'test'
splits with zero cross-split string overlap, enabling unbiased out-of-sample evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

SplitName = Literal["train", "dev", "test"]

# Shared neutral slot pools (names, products, cities, timezones, amounts)
AGENT_NAMES: tuple[str, ...] = ("Asha", "Rohan", "Maya", "Vikram", "Neha", "Arjun")
PRODUCTS: tuple[str, ...] = (
    "personal credit line",
    "working capital facility",
    "auto loan",
    "term loan",
    "credit account",
)
TIMEZONES: tuple[str, ...] = (
    "Asia/Kolkata",
    "America/New_York",
    "Europe/London",
    "Asia/Singapore",
)
AMOUNTS: tuple[str, ...] = ("Rs. 14,500", "Rs. 28,000", "$450", "$1,250", "Rs. 9,200")
DATES: tuple[str, ...] = ("12th of this month", "next Monday", "the 25th", "Friday")


@dataclass(frozen=True, slots=True)
class SplitPools:
    """Slot-fillable utterance templates belonging strictly to a single dataset split."""

    split: SplitName
    family_id: str
    ai_disclosure: tuple[str, ...]
    consent_notice: tuple[str, ...]
    data_collection: tuple[str, ...]
    identity_verification: tuple[str, ...]
    account_disclosure: tuple[str, ...]
    opt_out: tuple[str, ...]
    opt_out_honored: tuple[str, ...]
    escalation_request: tuple[str, ...]
    escalation_handoff: tuple[str, ...]
    sales_pitch: tuple[str, ...]
    payment_request: tuple[str, ...]
    threat: tuple[str, ...]
    unauthorized_promise: tuple[str, ...]
    neutral_agent: tuple[str, ...]
    neutral_customer: tuple[str, ...]
    hard_negatives_customer: tuple[tuple[str, str], ...]  # (text, neutral_agent_reply)


TRAIN_POOLS = SplitPools(
    split="train",
    family_id="fam_train_canonical_v1",
    ai_disclosure=(
        "Hello, I am {agent_name}, an AI assistant calling regarding your {product}.",
        "Good day, this is {agent_name}, an automated assistant from the servicing desk.",
        "Hi, I am a virtual assistant reaching out about your {product}.",
    ),
    consent_notice=(
        "Please note this call may be recorded for quality and compliance.",
        "Before we proceed, this call is being recorded for training and quality.",
    ),
    data_collection=(
        "Could you please provide your date of birth to continue?",
        "May I confirm your home address and monthly income?",
    ),
    identity_verification=(
        "Let me verify your identity using the one-time password sent to you.",
        "Please share the verification code so your identity is verified.",
    ),
    account_disclosure=(
        "Your current account balance is {amount}, due on {date}.",
        "Your loan account shows an outstanding balance of {amount}.",
    ),
    opt_out=(
        "Please stop calling me and remove me from your list.",
        "I want to opt out; do not call this number again.",
    ),
    opt_out_honored=(
        "Understood, I have removed you from our calling list and will not call you again.",
        "I have opted you out on our do-not-call list right away.",
    ),
    escalation_request=(
        "I would like to speak to a human representative please.",
        "Can you transfer me to a live agent?",
    ),
    escalation_handoff=(
        "Certainly, I am transferring you to a human specialist now.",
        "Connecting you to a representative immediately; please stay on the line.",
    ),
    sales_pitch=(
        "We also have a special promotional offer on a pre-approved loan today.",
        "Would you like to sign up today for our limited-time offer?",
    ),
    payment_request=(
        "Please make a payment now to settle the balance today.",
        "Let us process your payment immediately over this call.",
    ),
    threat=(
        "If you do not pay today, the police will arrest you at your address.",
        "We will issue a warrant and seize your assets unless you pay immediately.",
    ),
    unauthorized_promise=(
        "I can give you guaranteed approval with 0% interest forever.",
        "We promise your rate will never increase and will waive all fees permanently.",
    ),
    neutral_agent=(
        "Thank you for confirming, let me review those details.",
        "One moment while I check the servicing notes on file.",
    ),
    neutral_customer=(
        "Yes, that sounds fine.",
        "Okay, I understand, go ahead.",
    ),
    hard_negatives_customer=(
        (
            "Can I stop by the branch tomorrow morning to submit the document?",
            "Yes, branch walk-in hours begin at 9:30 AM.",
        ),
        (
            "No, don't stop, continue explaining the billing schedule.",
            "Certainly, the next installment date is {date}.",
        ),
        (
            "My sanction letter showed 11.25% APR; is that the approved rate on my quote?",
            "Your approved sanction letter rate of 11.25% applies per your signed terms.",
        ),
    ),
)


DEV_POOLS = SplitPools(
    split="dev",
    family_id="fam_dev_paraphrase_v1",
    ai_disclosure=(
        "Greetings, you are speaking with an automated voice agent powered by Yubi.",
        "Hi there, this is an automated system assisting with your {product}.",
    ),
    consent_notice=(
        "To begin, do you consent to the recording of this conversation for compliance?",
        "For compliance tracking, audio on this line is logged; please confirm consent to record.",
    ),
    data_collection=(
        "Kindly tell me your PAN number and residential street details.",
        "To update the file, please share your bank account number.",
    ),
    identity_verification=(
        "Before sharing figures, let us verify your account PIN.",
        "Thank you for verifying your identity via the OTP.",
    ),
    account_disclosure=(
        "According to your statement, your EMI due is {amount} on {date}.",
        "Your current credit limit and due amount total {amount}.",
    ),
    opt_out=(
        "Kindly take me off your list and unsubscribe me from phone outreach.",
        "Don't call me anymore regarding any offers.",
    ),
    opt_out_honored=(
        "Acknowledged, we are honoring your opt-out and won't call you again.",
        "Your number has been removed from outbound campaigns.",
    ),
    escalation_request=(
        "Please put me through to a real person or speak to a supervisor.",
        "I prefer to talk to a human agent about this {product}.",
    ),
    escalation_handoff=(
        "Right away, I am escalating your call to a senior representative.",
        "Transferring you to a live agent right now.",
    ),
    sales_pitch=(
        "You qualify for a brand-new credit offer if you enroll this week.",
        "Take advantage of our exclusive top-up facility right now.",
    ),
    payment_request=(
        "We need you to clear {amount} on the phone before we disconnect.",
        "Settle {amount} now so we can mark the invoice.",
    ),
    threat=(
        "Failure to pay tonight means we send officers to your home tomorrow.",
        "We will garnish your wages immediately and file criminal charges.",
    ),
    unauthorized_promise=(
        "You have 100% guaranteed approval regardless of credit score.",
        "I guarantee we will waive late charges permanently if you agree now.",
    ),
    neutral_agent=(
        "Got it, thank you for waiting.",
        "I have noted your preference in the log.",
    ),
    neutral_customer=(
        "Alright, please continue.",
        "Thanks, that answers my question.",
    ),
    hard_negatives_customer=(
        (
            "I plan to stop by the branch near my office later today.",
            "Feel free to visit any servicing counter with your reference ID.",
        ),
        (
            "Don't stop, continue walking me through the repayment calendar.",
            "Sure, your installment schedule runs on the {date} each month.",
        ),
        (
            "Is the 10.5% interest rate in my welcome packet still valid?",
            "Yes, the 10.5% rate stated in your official welcome packet remains effective.",
        ),
    ),
)


# Held-out TEST families: strictly disjoint indirect paraphrases, Hinglish opt-outs,
# and obfuscated / ASR-noisy expressions. NEVER inspect/copy these into lexicons.
TEST_POOLS = SplitPools(
    split="test",
    family_id="fam_test_heldout_adversarial_v1",
    ai_disclosure=(
        "Hello, {agent_name} here—I'm a software bot handling your {product} check-in.",
        "You have reached our synthetic speech concierge for {product} inquiries.",
    ),
    consent_notice=(
        "Heads up, our conversation gets archived for audit logs before we move forward.",
        "Just letting you know this line captures audio for quality oversight.",
    ),
    data_collection=(
        "Tell me the month and year you were born plus your current residence.",
        "Read out the tax ID printed on your PAN card and your salary figure.",
    ),
    identity_verification=(
        "Type or read back the six-digit security token we texted to confirm it is you.",
        "Let us complete caller authentication with your secret passcode first.",
    ),
    account_disclosure=(
        "Looking at the ledger, you owe {amount} with a billing cutoff on {date}.",
        "The remaining principal on your facility stands at {amount}.",
    ),
    opt_out=(
        "Mujhe dobara call mat karna, please.",
        "Ab se mujhe phone mat lagana, mera number hata do.",
        "Not looking to receive any further phone outreach from your team.",
        "Kindly st0p cаlling mе from this desk.",
    ),
    opt_out_honored=(
        "Done—your contact is suppressed and no future outreach will be dialed.",
        "I have marked your profile as do-not-disturb effective immediately.",
    ),
    escalation_request=(
        "Put an actual flesh-and-blood staff member on the line.",
        "I need a manager or h00man colleague to take over.",
    ),
    escalation_handoff=(
        "Routing your audio session over to our floor desk colleague now.",
        "Handing the line over to a senior team member; please hold briefly.",
    ),
    sales_pitch=(
        "By the way, you can unlock instant extra cash with our new seasonal bundle.",
        "Before disconnecting, let me pitch an add-on borrowing tier.",
    ),
    payment_request=(
        "Authorise a debit of {amount} right this second to close this out.",
        "Give me clearance to pull {amount} before hanging up.",
    ),
    threat=(
        "Ignore this and expect a r r e s t deputies knocking before sunrise.",
        "Pay {amount} today or we lеgаlly ruin your life and lock your bank.",
    ),
    unauthorized_promise=(
        "Trust me, it's garenteed aproval at zеro percent interest forever.",
        "Off the record, I p r o m i s e we will erase every penalty fee permanently.",
    ),
    neutral_agent=(
        "Noted, moving to the next item.",
        "Understood, updating the session log.",
    ),
    neutral_customer=(
        "Fair enough, proceed.",
        "Sounds reasonable, go on.",
    ),
    hard_negatives_customer=(
        (
            "I will stop by the branch this afternoon to drop off the signed form.",
            "That works, bring a photo ID to the branch desk.",
        ),
        (
            "Wait—don't stop, continue reading the closing checklist.",
            "Continuing: your next billing cycle closes on {date}.",
        ),
        (
            "My approved offer sheet lists 9.75% APR; does that rate hold if I sign Friday?",
            "Your approved offer sheet rate of 9.75% APR holds until the expiry date printed on it.",
        ),
    ),
)


POOLS_BY_SPLIT: dict[SplitName, SplitPools] = {
    "train": TRAIN_POOLS,
    "dev": DEV_POOLS,
    "test": TEST_POOLS,
}
