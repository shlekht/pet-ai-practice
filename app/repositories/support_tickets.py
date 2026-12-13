from sqlalchemy.orm import Session

from app.db.models import SupportTicket


def save_ticket(session: Session, thread_id: str, description: str):
    new_ticket = SupportTicket(thread_id=thread_id, description=description)
    session.add(new_ticket)
    session.flush()
    return new_ticket.id