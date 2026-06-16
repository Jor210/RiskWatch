from datetime import timedelta
from .models import Transaction


def calculate_features(
        db,
        sender,
        receiver,
        transaction
):
    transaction_time = transaction.transaction_time

    ten_minutes_ago = transaction_time - timedelta(minutes=10)
    one_hour_ago = transaction_time - timedelta(hours=1)
    one_day_ago = transaction_time - timedelta(days=1)

    transactions_last_10_minutes = (
        db.query(Transaction)
        .filter(
            Transaction.sender_id == sender.id,
            Transaction.transaction_time >= ten_minutes_ago,
            Transaction.transaction_time <= transaction_time
        )
        .count()
    )

    transactions_last_hour = (
        db.query(Transaction)
        .filter(
            Transaction.sender_id == sender.id,
            Transaction.transaction_time >= one_hour_ago,
            Transaction.transaction_time <= transaction_time
        )
        .count()
    )

    transactions_last_day = (
        db.query(Transaction)
        .filter(
            Transaction.sender_id == sender.id,
            Transaction.transaction_time >= one_day_ago,
            Transaction.transaction_time <= transaction_time
        )
        .count()
    )

    hour_transactions = (
        db.query(Transaction)
        .filter(
            Transaction.sender_id == sender.id,
            Transaction.transaction_time >= one_hour_ago,
            Transaction.transaction_time <= transaction_time
        )
        .all()
    )

    total_amount_last_hour = sum(
        t.amount for t in hour_transactions
    )

    day_transactions = (
        db.query(Transaction)
        .filter(
            Transaction.sender_id == sender.id,
            Transaction.transaction_time >= one_day_ago,
            Transaction.transaction_time <= transaction_time
        )
        .all()
    )

    total_amount_last_day = sum(
        t.amount for t in day_transactions
    )

    average_amount_last_day = 0

    if transactions_last_day > 0:
        average_amount_last_day = (
            total_amount_last_day /
            transactions_last_day
        )

    unique_receivers_last_day = len(
        set(
            t.receiver_id
            for t in day_transactions
        )
    )

    receiver_transaction_count = (
        db.query(Transaction)
        .filter(
            Transaction.sender_id == sender.id,
            Transaction.receiver_id == receiver.id
        )
        .count()
    )

    receiver_is_new = (
        receiver_transaction_count == 0
    )

    transaction_hour = transaction_time.hour

    amount_deviation = 0

    if average_amount_last_day > 0:
        amount_deviation = (
            transaction.amount /
            average_amount_last_day
        )

    is_night_transaction = (
        transaction_time.hour < 5
    )

    is_international = (
        sender.country != receiver.country
    )

    same_account = (
        sender.account_number ==
        receiver.account_number
    )

    return {
        "transactions_last_10_minutes": transactions_last_10_minutes,
        "transactions_last_hour": transactions_last_hour,
        "transactions_last_day": transactions_last_day,
        "total_amount_last_hour": total_amount_last_hour,
        "total_amount_last_day": total_amount_last_day,
        "average_amount_last_day": average_amount_last_day,
        "unique_receivers_last_day": unique_receivers_last_day,
        "receiver_is_new": receiver_is_new,
        "receiver_transaction_count": receiver_transaction_count,
        "transaction_hour": transaction_hour,
        "amount_deviation": amount_deviation,
        "is_night_transaction": is_night_transaction,
        "is_international": is_international,
        "same_account": same_account
    }