"""Telephony adapter seam — text simulation now, Exotel/Twilio drop-in later."""

from __future__ import annotations

from typing import Protocol


class TelephonyAdapter(Protocol):
    """Contract any real provider (Exotel, Twilio, Knowlarity) implements."""

    def ivr_prompt(self, customer_name: str, appliance: str, slot_id: str) -> str: ...

    def format_dtmf_ack(self, choice: str, slot_id: str) -> str: ...


class SimulatedTextAdapter:
    """Text-based adapter used for the 2-day assignment & deterministic tests."""

    IVR_TEMPLATE = (
        "Namaste {name}, this is Shramii Home Appliance Repair calling to confirm "
        "tomorrow's {appliance} visit ({slot_id}). "
        "Press 1 to confirm tomorrow's visit, 2 to cancel, 3 to reschedule."
    )

    def ivr_prompt(self, customer_name: str, appliance: str, slot_id: str) -> str:
        return self.IVR_TEMPLATE.format(
            name=customer_name,
            appliance=appliance.replace("_", " "),
            slot_id=slot_id,
        )

    def format_dtmf_ack(self, choice: str, slot_id: str) -> str:
        if choice == "1":
            return (
                f"Thank you for confirming your {slot_id} slot. "
                "Please share the appliance problem, a nearby landmark, and confirm your "
                "preferred time slot (you may reply in English or Hindi)."
            )
        if choice == "2":
            return "Understood — I am cancelling tomorrow's visit and freeing the slot."
        if choice == "3":
            return (
                "Sure, let's reschedule. Please tell me the appliance problem, nearby landmark, "
                "and your preferred slot (09:00-11:00, 11:00-13:00, 14:00-16:00, or 16:00-18:00)."
            )
        if choice == "invalid":
            return (
                "Sorry, that is not a valid option. "
                "Please press 1 to confirm, 2 to cancel, or 3 to reschedule."
            )
        if choice == "no_answer":
            return "No answer received on call attempt."
        return "Unable to complete automated menu."
