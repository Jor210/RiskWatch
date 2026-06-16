from app.repositories.transaction_repository import TransactionRepository
from app.repositories.user_repository import UserRepository
from app.repositories.features_repository import FeaturesRepository
from app.repositories.fraud_result_repository import FraudResultRepository
from app.schemas import TransactionCreate
from datetime import datetime
from typing import List, Dict, Any


class TransactionService:
    def __init__(
        self,
        transaction_repo: TransactionRepository,
        user_repo: UserRepository,
        features_repo: FeaturesRepository,
        fraud_result_repo: FraudResultRepository,
    ):
        self.transaction_repo = transaction_repo
        self.user_repo = user_repo
        self.features_repo = features_repo
        self.fraud_result_repo = fraud_result_repo

    def get_transaction_by_id(self, transaction_id: int):
        return self.transaction_repo.get_by_id(transaction_id)

    def get_transactions_with_filters(
        self,
        search: str = "",
        status: str = "",
        date_from: str = "",
        date_to: str = "",
        limit: int = 100,
        offset: int = 0,
    ) -> Dict[str, Any]:
        # Преобразование строк дат в datetime
        dt_from = None
        dt_to = None
        if date_from:
            dt_from = datetime.fromisoformat(date_from)
        if date_to:
            dt_to = datetime.fromisoformat(date_to)

        transactions, total = self.transaction_repo.get_all_with_filters(
            search=search,
            status=status,
            date_from=dt_from,
            date_to=dt_to,
            limit=limit,
            offset=offset,
        )

        # Формируем ответ в нужном формате
        result = []
        for t in transactions:
            result.append({
                "id": t.id,
                "sender_name": t.sender.company_name,
                "receiver_name": t.receiver.company_name,
                "amount": t.amount,
                "currency": t.currency,
                "transaction_type": t.transaction_type,
                "payment_purpose": t.payment_purpose[:50] + "..." if len(t.payment_purpose) > 50 else t.payment_purpose,
                "transaction_time": t.transaction_time.isoformat(),
                "fraud_score": t.fraud_score,
                "risk_level": t.risk_level,
            })

        return {"total": total, "transactions": result}

    def get_full_transaction_details(self, transaction_id: int) -> Dict[str, Any]:
        transaction = self.transaction_repo.get_by_id(transaction_id)
        if not transaction:
            return None

        fraud_result = self.fraud_result_repo.get_by_transaction_id(transaction_id)
        features = self.features_repo.get_by_transaction_id(transaction_id)

        # Декодируем правила
        rules_list = []
        if fraud_result and fraud_result.triggered_rules:
            rules_list = [r.strip() for r in fraud_result.triggered_rules.split(",") if r.strip()]

        rules_descriptions = {
            "BURST_ACTIVITY": "Более 5 транзакций за 10 минут - подозрительная активность",
            "HIGH_FREQUENCY": "Более 8 транзакций за час - высокая частота",
            "UNUSUAL_DAILY_ACTIVITY": "Более 30 транзакций за день - необычная активность",
            "HIGH_AMOUNT_HOUR": "Сумма за час превышает 500,000 - крупные суммы",
            "HIGH_AMOUNT_DAY": "Сумма за день превышает 5,000,000 - очень крупные суммы",
            "NEW_RECEIVER": "Новый получатель - первый перевод этому контрагенту",
            "NEW_RECEIVER_HIGH_AMOUNT": "Новый получатель и сумма значительно выше средней",
            "AMOUNT_ANOMALY": "Сумма в 5+ раз выше средней - аномалия",
            "MANY_RECEIVERS": "Более 10 уникальных получателей за день",
            "NIGHT_TRANSACTION": "Ночная транзакция (0-5 часов) - нестандартное время",
            "INTERNATIONAL_TRANSFER": "Международный перевод - разные страны",
            "SAME_ACCOUNT": "Отправитель и получатель имеют одинаковый счет",
            "NIGHT_AMOUNT_ANOMALY": "Ночная транзакция с аномальной суммой",
            "NEW_FOREIGN_RECEIVER": "Новый иностранный получатель",
            "BURST_HIGH_AMOUNT": "Всплеск активности с крупными суммами",
        }

        rules_with_info = []
        for rule in rules_list:
            rules_with_info.append({
                "name": rule,
                "description": rules_descriptions.get(rule, "Правило сработало"),
                "severity": "HIGH" if "ANOMALY" in rule or "SAME_ACCOUNT" in rule or "HIGH" in rule else "MEDIUM",
            })

        return {
            "transaction": {
                "id": transaction.id,
                "amount": transaction.amount,
                "currency": transaction.currency,
                "transaction_type": transaction.transaction_type,
                "payment_purpose": transaction.payment_purpose,
                "transaction_time": transaction.transaction_time.isoformat(),
                "fraud_score": transaction.fraud_score,
                "risk_level": transaction.risk_level,
            },
            "sender": {
                "id": transaction.sender.id,
                "company_name": transaction.sender.company_name,
                "inn": transaction.sender.inn,
                "account_number": transaction.sender.account_number,
                "country": transaction.sender.country,
            },
            "receiver": {
                "id": transaction.receiver.id,
                "company_name": transaction.receiver.company_name,
                "inn": transaction.receiver.inn,
                "account_number": transaction.receiver.account_number,
                "country": transaction.receiver.country,
            },
            "features": {
                "transactions_last_10_minutes": features.transactions_last_10_minutes if features else 0,
                "transactions_last_hour": features.transactions_last_hour if features else 0,
                "transactions_last_day": features.transactions_last_day if features else 0,
                "total_amount_last_hour": features.total_amount_last_hour if features else 0,
                "total_amount_last_day": features.total_amount_last_day if features else 0,
                "average_amount_last_day": features.average_amount_last_day if features else 0,
                "unique_receivers_last_day": features.unique_receivers_last_day if features else 0,
                "receiver_is_new": features.receiver_is_new if features else False,
                "receiver_transaction_count": features.receiver_transaction_count if features else 0,
                "transaction_hour": features.transaction_hour if features else 0,
                "amount_deviation": features.amount_deviation if features else 0,
                "is_night_transaction": features.is_night_transaction if features else False,
                "is_international": features.is_international if features else False,
                "same_account": features.same_account if features else False,
            } if features else None,
            "fraud_result": {
                "fraud_score": fraud_result.fraud_score if fraud_result else 0,
                "risk_level": fraud_result.risk_level if fraud_result else "LOW",
                "triggered_rules": rules_with_info,
                "ml_score": fraud_result.ml_score if fraud_result else 0,
                "ml_risk_level": fraud_result.ml_risk_level if fraud_result else "LOW",
                "ml_fraud_probability": fraud_result.ml_fraud_probability if fraud_result else 0,
                "total_score": fraud_result.total_score if fraud_result else 0,
            } if fraud_result else None,
        }
