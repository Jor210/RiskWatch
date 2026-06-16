def calculate_risk(features):
    score = 0
    triggered_rules = []

    # === Базовые правила ===
    if features.transactions_last_10_minutes >= 5:
        score += 25
        triggered_rules.append("BURST_ACTIVITY")

    if features.transactions_last_hour > 8:
        score += 20
        triggered_rules.append("HIGH_FREQUENCY")

    if features.transactions_last_day > 30:
        score += 20
        triggered_rules.append("UNUSUAL_DAILY_ACTIVITY")

    if features.total_amount_last_hour > 500000:
        score += 30
        triggered_rules.append("HIGH_AMOUNT_HOUR")

    if features.total_amount_last_day > 5000000:
        score += 20
        triggered_rules.append("HIGH_AMOUNT_DAY")

    # Снижено с 20 до 10 (согласен с ML)
    if features.receiver_is_new:
        score += 10
        triggered_rules.append("NEW_RECEIVER")

    # Оставлено как есть (усилитель)
    if features.receiver_is_new and features.amount_deviation > 3.0:
        score += 30
        triggered_rules.append("NEW_RECEIVER_HIGH_AMOUNT")

    if features.amount_deviation > 5:
        score += 30
        triggered_rules.append("AMOUNT_ANOMALY")

    if features.unique_receivers_last_day > 10:
        score += 25
        triggered_rules.append("MANY_RECEIVERS")

    if features.is_night_transaction:
        score += 15
        triggered_rules.append("NIGHT_TRANSACTION")

    # Снижено с 25 до 15
    if features.is_international:
        score += 15
        triggered_rules.append("INTERNATIONAL_TRANSFER")

    # Вернул к 50 (серьезный индикатор)
    if features.same_account:
        score += 50
        triggered_rules.append("SAME_ACCOUNT")

    # === Новые комбинационные правила ===
    if features.is_night_transaction and features.amount_deviation > 5:
        score += 20
        triggered_rules.append("NIGHT_AMOUNT_ANOMALY")

    if features.receiver_is_new and features.is_international:
        score += 20
        triggered_rules.append("NEW_FOREIGN_RECEIVER")

    if (
        features.transactions_last_10_minutes >= 5
        and features.total_amount_last_hour > 500000
    ):
        score += 30
        triggered_rules.append("BURST_HIGH_AMOUNT")

    # === Обновленные пороги уровней риска ===
    if score < 40:
        risk_level = "LOW"
    elif score < 80:
        risk_level = "MEDIUM"
    else:
        risk_level = "HIGH"

    return {
        "fraud_score": score,
        "risk_level": risk_level,
        "triggered_rules": ", ".join(triggered_rules)
    }