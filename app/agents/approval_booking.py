"""Consolidated Approval & Booking Agent: presents the proposal, checks for human approval, and books upon confirmation."""

import logging

from ..errors import NeedsInput, RetryableError
from ..llm import LLM
from ..models import TripState
from ..ports import BookingProvider
from .booking import BookingAgent
from .presenter import PresenterAgent

log = logging.getLogger(__name__)


class ApprovalBookingAgent:
    """Agent 3: Presents the complete itinerary for traveler review, requires human confirmation, and proceeds to book."""

    name = "approval_booking"

    def __init__(self, llm: LLM, booking_provider: BookingProvider) -> None:
        self.presenter = PresenterAgent(llm)
        self.booking = BookingAgent(booking_provider)

    async def run(self, state: TripState) -> None:
        # Step 1: Always generate the complete formatted presentation first so the human can see it
        if not state.reply:
            try:
                await self.presenter.run(state)
            except RetryableError:
                state.warn("The written summary could not be generated; the structured plan is attached.")
                state.reply = "Your itinerary has been generated and is ready for your review."

        # If user blocked by safety or did not request booking, we are done presenting
        if state.blocked_by_safety:
            return

        # Step 2: Human approval gate for bookings
        if state.request.booking_requested:
            if not state.request.booking_confirmed:
                dest = state.request.destination or "your destination"
                # Ask traveler for human approval with a clear message
                raise NeedsInput(
                    f"Your itinerary for {dest} is ready above! Please review the details. "
                    f"Reply 'approve' or 'confirm' to proceed with holding the reservations, or let me know if you would like any changes."
                )

            # Step 3: Human confirmed! Proceed to booking execution
            if not state.reservations:
                log.info("Booking confirmed by user. Executing reservations.")
                try:
                    await self.booking.run(state)
                    # Append booking confirmation receipt to the presentation
                    if state.reservations:
                        receipt_lines = [f"- {r.item.kind.title()}: {r.item.description} (Ref: {r.reference}, Status: {r.status})" for r in state.reservations]
                        state.reply += "\n\n### Confirmed Reservations\n" + "\n".join(receipt_lines)
                except RetryableError as exc:
                    state.warn(f"Booking could not be completed: {exc}. No charges occurred.")
