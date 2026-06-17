"""
Генератор синтетического датасета с честным вычислением агрегатов из истории.
Добавлены реалистичные сценарии:
- Burst fraud (всплеск операций)
- Structuring (дробление суммы)
- Legit массовые выплаты (зарплатный проект)
- Legit международные переводы
- Новые получатели в обычных операциях
- Компрометация аккаунта (Account Takeover с резким ростом сумм)
"""

import argparse
from dataclasses import dataclass
from typing import List, Optional, Dict, Tuple
from collections import deque
from datetime import datetime, timedelta

import numpy as np
import pandas as pd


# ------------------------------------------------------------------
# Конфигурация признаков
# ------------------------------------------------------------------
FEATURE_COLUMNS = [
    "transactions_last_10_minutes",
    "transactions_last_hour",
    "transactions_last_day",
    "total_amount_last_hour",
    "total_amount_last_day",
    "average_amount_last_day",
    "unique_receivers_last_day",
    "receiver_is_new",
    "receiver_transaction_count",
    "transaction_hour",
    "amount_deviation",
    "is_night_transaction",
    "is_international",
    "same_account",
]


# ------------------------------------------------------------------
# Вспомогательные функции распределений
# ------------------------------------------------------------------
def _hour_weights(night_weight: float) -> np.ndarray:
    """Распределение вероятностей по часам 0-23."""
    hours = np.arange(24)
    weights = np.ones(24, dtype=float)
    night_mask = hours < 5
    day_mask = ~night_mask
    weights[night_mask] = night_weight / night_mask.sum() if night_mask.sum() > 0 else 0
    weights[day_mask] = (1 - night_weight) / day_mask.sum() if day_mask.sum() > 0 else 0
    # Нормализация на случай численных погрешностей
    return weights / weights.sum()


# ------------------------------------------------------------------
# Профили пользователей
# ------------------------------------------------------------------
@dataclass
class UserProfile:
    user_type: str
    daily_activity_rate: float
    amount_mean: float
    amount_sigma: float
    international_prob: float
    new_receiver_prob: float      # Вероятность нового получателя в обычной операции
    night_weight: float
    amount_deviation_mean: float
    amount_deviation_sigma: float

    @classmethod
    def business_normal(cls) -> "UserProfile":
        return cls(
            user_type="business",
            daily_activity_rate=3.0,
            amount_mean=14.5,
            amount_sigma=0.8,
            international_prob=0.05,
            new_receiver_prob=0.25,
            night_weight=0.02,
            amount_deviation_mean=0.0,
            amount_deviation_sigma=0.35,
        )

    @classmethod
    def individual_normal(cls) -> "UserProfile":
        return cls(
            user_type="individual",
            daily_activity_rate=0.8,
            amount_mean=12.5,
            amount_sigma=0.7,
            international_prob=0.02,
            new_receiver_prob=0.20,
            night_weight=0.01,
            amount_deviation_mean=0.0,
            amount_deviation_sigma=0.4,
        )

    @classmethod
    def payroll_company(cls) -> "UserProfile":
        return cls(
            user_type="business",
            daily_activity_rate=15.0,
            amount_mean=11.5,
            amount_sigma=0.4,
            international_prob=0.0,
            new_receiver_prob=0.30,
            night_weight=0.01,
            amount_deviation_mean=0.0,
            amount_deviation_sigma=0.3,
        )

    @classmethod
    def export_company(cls) -> "UserProfile":
        return cls(
            user_type="business",
            daily_activity_rate=5.0,
            amount_mean=15.5,
            amount_sigma=0.7,
            international_prob=0.8,
            new_receiver_prob=0.20,
            night_weight=0.02,
            amount_deviation_mean=0.0,
            amount_deviation_sigma=0.4,
        )

    @classmethod
    def big_corporation(cls) -> "UserProfile":
        return cls(
            user_type="business",
            daily_activity_rate=8.0,
            amount_mean=16.5,
            amount_sigma=0.6,
            international_prob=0.3,
            new_receiver_prob=0.20,
            night_weight=0.01,
            amount_deviation_mean=0.0,
            amount_deviation_sigma=0.3,
        )


# ------------------------------------------------------------------
# Транзакция
# ------------------------------------------------------------------
@dataclass
class RawTransaction:
    timestamp: datetime
    amount: float
    receiver_id: str
    is_international: bool
    is_night: bool
    hour: int
    is_fraud: bool = False
    sender_id: Optional[str] = None


# ------------------------------------------------------------------
# История пользователя
# ------------------------------------------------------------------
class UserHistory:
    def __init__(self, user_id: int, profile: UserProfile, rng: np.random.Generator):
        self.user_id = user_id
        self.profile = profile
        self.rng = rng
        self.transactions: List[RawTransaction] = []
        self._receiver_history: Dict[str, int] = {}
        self._amount_history: List[float] = []

    def _get_transactions_in_window(self, minutes: int) -> List[RawTransaction]:
        if not self.transactions:
            return []
        cutoff = self.transactions[-1].timestamp - timedelta(minutes=minutes)
        return [tx for tx in self.transactions if tx.timestamp >= cutoff]

    def _get_amounts_in_window(self, minutes: int) -> List[float]:
        return [tx.amount for tx in self._get_transactions_in_window(minutes)]

    def _get_unique_receivers_in_window(self, minutes: int) -> int:
        txns = self._get_transactions_in_window(minutes)
        return len(set(tx.receiver_id for tx in txns))

    def _is_new_receiver(self, receiver_id: str) -> bool:
        return receiver_id not in self._receiver_history

    def _get_receiver_transaction_count(self, receiver_id: str) -> int:
        return self._receiver_history.get(receiver_id, 0)

    def _get_average_amount_last_day(self) -> Optional[float]:
        amounts = self._get_amounts_in_window(1440)
        if not amounts:
            return None
        return np.mean(amounts)

    def add_transaction(self, raw_tx: RawTransaction) -> pd.Series:
        txns_10min = self._get_transactions_in_window(10)
        txns_1hour = self._get_transactions_in_window(60)
        txns_1day = self._get_transactions_in_window(1440)
        amounts_1hour = [tx.amount for tx in txns_1hour]
        avg_amount_day = self._get_average_amount_last_day()

        # Безопасное вычисление amount_deviation
        if avg_amount_day is None or avg_amount_day == 0:
            # Для новых пользователей или при отсутствии истории
            # Используем ожидаемую среднюю сумму из профиля
            expected_avg = np.exp(self.profile.amount_mean)  # В тысячах рублей?
            amount_deviation = raw_tx.amount / max(expected_avg, 1.0)
            amount_deviation = min(max(amount_deviation, 0.1), 10.0)  # Ограничиваем [0.1, 10]
            avg_amount_day = 0.0  # Для фичи average_amount_last_day
        else:
            amount_deviation = raw_tx.amount / avg_amount_day
            # Ограничиваем экстремальные значения (защита от выбросов)
            amount_deviation = min(max(amount_deviation, 0.01), 100.0)

        features = {
            "transactions_last_10_minutes": len(txns_10min),
            "transactions_last_hour": len(txns_1hour),
            "transactions_last_day": len(txns_1day),
            "total_amount_last_hour": sum(amounts_1hour),
            "total_amount_last_day": sum(tx.amount for tx in txns_1day),
            "average_amount_last_day": avg_amount_day,
            "unique_receivers_last_day": self._get_unique_receivers_in_window(1440),
            "receiver_is_new": 1 if self._is_new_receiver(raw_tx.receiver_id) else 0,
            "receiver_transaction_count": self._get_receiver_transaction_count(raw_tx.receiver_id),
            "transaction_hour": raw_tx.hour,
            "is_night_transaction": 1 if raw_tx.is_night else 0,
            "amount_deviation": amount_deviation,
            "is_international": 1 if raw_tx.is_international else 0,
            "same_account": 1 if raw_tx.receiver_id == f"user_{self.user_id}" else 0,
            "is_fraud": 1 if raw_tx.is_fraud else 0,
        }

        self.transactions.append(raw_tx)
        self._receiver_history[raw_tx.receiver_id] = self._receiver_history.get(raw_tx.receiver_id, 0) + 1
        self._amount_history.append(raw_tx.amount)
        if len(self._amount_history) > 100:
            self._amount_history.pop(0)

        return pd.Series(features)

    def current_time(self) -> datetime:
        if not self.transactions:
            return datetime(2024, 1, 1, 0, 0, 0)
        return self.transactions[-1].timestamp


# ------------------------------------------------------------------
# Генератор транзакций
# ------------------------------------------------------------------
class TransactionGenerator:
    def __init__(self, rng: np.random.Generator):
        self.rng = rng

    def generate_normal_transaction(self, profile: UserProfile, current_time: datetime, user_id: int) -> RawTransaction:
        amount = self.rng.lognormal(mean=profile.amount_mean, sigma=profile.amount_sigma)
        hour_weights = _hour_weights(profile.night_weight)
        hour = self.rng.choice(24, p=hour_weights)
        is_night = hour < 5
        is_international = self.rng.random() < profile.international_prob

        # Добавляем новых получателей в обычные операции
        if self.rng.random() < profile.new_receiver_prob:
            receiver_id = f"new_receiver_{self.rng.integers(100000)}"
        elif is_international:
            receiver_id = f"receiver_int_{self.rng.integers(10000)}"
        else:
            receiver_id = f"receiver_{self.rng.integers(1000)}"

        amount_deviation_factor = self.rng.lognormal(
            mean=profile.amount_deviation_mean,
            sigma=profile.amount_deviation_sigma
        )
        amount = amount * amount_deviation_factor

        return RawTransaction(
            timestamp=current_time,
            amount=amount,
            receiver_id=receiver_id,
            is_international=is_international,
            is_night=is_night,
            hour=hour,
            is_fraud=False,
        )

    def generate_legit_mass_payments(self, profile: UserProfile, current_time: datetime, user_id: int) -> List[RawTransaction]:
        """Легальные массовые выплаты (зарплатный проект)."""
        txs = []
        n_payments = self.rng.integers(50, 200)
        base_time = current_time

        for i in range(n_payments):
            amount = self.rng.lognormal(mean=11.0, sigma=0.3)
            receiver_id = f"employee_{self.rng.integers(10000)}"
            hour = 10 + self.rng.integers(0, 4)
            is_night = False
            is_international = False

            tx = RawTransaction(
                timestamp=base_time + timedelta(seconds=i * 30),
                amount=amount,
                receiver_id=receiver_id,
                is_international=is_international,
                is_night=is_night,
                hour=hour,
                is_fraud=False,
            )
            txs.append(tx)

        return txs

    def generate_legit_international(self, profile: UserProfile, current_time: datetime, user_id: int) -> RawTransaction:
        """Легальный международный перевод (экспортная компания)."""
        amount = self.rng.lognormal(mean=15.5, sigma=0.6)
        hour = 10 + self.rng.integers(0, 6)
        is_night = False
        is_international = True
        receiver_id = f"int_partner_{self.rng.integers(1000)}"

        return RawTransaction(
            timestamp=current_time,
            amount=amount,
            receiver_id=receiver_id,
            is_international=is_international,
            is_night=is_night,
            hour=hour,
            is_fraud=False,
        )

    def generate_burst_fraud(self, profile: UserProfile, current_time: datetime, user_id: int) -> List[RawTransaction]:
        """Всплеск мошеннических операций за короткое время."""
        txs = []
        n_ops = self.rng.integers(15, 30)
        base_time = current_time

        for i in range(n_ops):
            amount = self.rng.uniform(5000, 20000)
            hour = self.rng.choice([22, 23, 0, 1, 2, 3])
            is_night = hour < 5
            is_international = self.rng.random() < 0.3
            receiver_id = f"burst_receiver_{self.rng.integers(10000)}"

            tx = RawTransaction(
                timestamp=base_time + timedelta(seconds=i * 15),
                amount=amount,
                receiver_id=receiver_id,
                is_international=is_international,
                is_night=is_night,
                hour=hour,
                is_fraud=True,
            )
            txs.append(tx)

        return txs

    def generate_structuring_fraud(self, profile: UserProfile, current_time: datetime, user_id: int) -> List[RawTransaction]:
        """Дробление суммы (structuring)."""
        txs = []
        total_amount = self.rng.uniform(1_000_000, 3_000_000)
        n_parts = self.rng.integers(10, 25)
        part_amounts = [total_amount / n_parts] * n_parts
        part_amounts = [a * self.rng.normal(1.0, 0.05) for a in part_amounts]
        part_amounts = [max(5000, a) for a in part_amounts]

        base_time = current_time
        for i, amount in enumerate(part_amounts):
            hour = self.rng.choice([21, 22, 23, 0, 1, 2])
            is_night = hour < 5
            receiver_id = f"struct_receiver_{self.rng.integers(1000)}"

            tx = RawTransaction(
                timestamp=base_time + timedelta(minutes=i * 2),
                amount=amount,
                receiver_id=receiver_id,
                is_international=False,
                is_night=is_night,
                hour=hour,
                is_fraud=True,
            )
            txs.append(tx)

        return txs

    def generate_account_takeover_fraud(self, profile: UserProfile, current_time: datetime, user_id: int, history: UserHistory) -> RawTransaction:
        """Компрометация аккаунта: резкий рост сумм на привычных получателей."""
        familiar_receivers = [(k, v) for k, v in history._receiver_history.items() if v >= 2]
        if familiar_receivers:
            receiver_id = max(familiar_receivers, key=lambda x: x[1])[0]
        else:
            receiver_id = f"user_{user_id}"

        base_amount = self.rng.lognormal(mean=profile.amount_mean, sigma=profile.amount_sigma)
        amount = base_amount * self.rng.uniform(5, 20)

        hour_weights = _hour_weights(0.5)
        hour = self.rng.choice(24, p=hour_weights)
        is_night = hour < 5
        is_international = self.rng.random() < 0.3

        return RawTransaction(
            timestamp=current_time,
            amount=amount,
            receiver_id=receiver_id,
            is_international=is_international,
            is_night=is_night,
            hour=hour,
            is_fraud=True,
        )

    def generate_mule_network_fraud(self, profile: UserProfile, current_time: datetime, user_id: int) -> RawTransaction:
        amount = self.rng.lognormal(mean=profile.amount_mean + 2.0, sigma=profile.amount_sigma)
        hour = self.rng.choice(24)
        is_night = hour < 5
        receiver_id = f"mule_receiver_{self.rng.integers(10000)}"
        is_international = self.rng.random() < 0.55

        return RawTransaction(
            timestamp=current_time,
            amount=amount,
            receiver_id=receiver_id,
            is_international=is_international,
            is_night=is_night,
            hour=hour,
            is_fraud=True,
        )

    def generate_night_fraud(self, profile: UserProfile, current_time: datetime, user_id: int) -> RawTransaction:
        amount = self.rng.uniform(5_000_000, 20_000_000)
        hour = self.rng.choice([0, 1, 2, 3, 4])
        is_night = True
        receiver_id = f"night_receiver_{self.rng.integers(1000)}"
        is_international = self.rng.random() < 0.3

        return RawTransaction(
            timestamp=current_time,
            amount=amount,
            receiver_id=receiver_id,
            is_international=is_international,
            is_night=is_night,
            hour=hour,
            is_fraud=True,
        )


# ------------------------------------------------------------------
# Генератор последовательного датасета с новыми сценариями
# ------------------------------------------------------------------
def generate_sequential_dataset(
    n_users: int = 5000,
    days: int = 30,
    fraud_ratio: float = 0.02,
    random_state: int = 42,
    verbose: bool = True,
) -> pd.DataFrame:

    rng = np.random.default_rng(random_state)
    tx_gen = TransactionGenerator(rng)

    # Распределение пользователей по типам
    user_profiles = []
    for i in range(n_users):
        profile_type = rng.choice(
            ["business", "individual", "payroll", "export", "big_corp"],
            p=[0.45, 0.25, 0.15, 0.10, 0.05]
        )
        if profile_type == "business":
            profile = UserProfile.business_normal()
        elif profile_type == "individual":
            profile = UserProfile.individual_normal()
        elif profile_type == "payroll":
            profile = UserProfile.payroll_company()
        elif profile_type == "export":
            profile = UserProfile.export_company()
        else:
            profile = UserProfile.big_corporation()
        user_profiles.append(profile)

    users = [UserHistory(i, profile, rng) for i, profile in enumerate(user_profiles)]

    # Фрод-сценарии (только мошеннические)
    fraud_scenarios = [
        "burst_fraud",
        "structuring_fraud",
        "account_takeover_fraud",
        "mule_network_fraud",
        "night_fraud",
    ]

    fraud_weights = [0.25, 0.25, 0.20, 0.15, 0.15]  # Суммируются в 1.0

    all_features = []
    total_fraud = 0
    total_legit = 0
    target_fraud = int(n_users * days * 5 * fraud_ratio)

    start_date = datetime(2024, 1, 1, 0, 0, 0)

    for day in range(days):
        if verbose and day % 5 == 0:
            print(f"Симуляция: день {day+1}/{days}")

        for user in users:
            profile = user.profile

            # Специальные легальные сценарии для зарплатных компаний
            if profile.user_type == "payroll" and day % 30 == 0 and day > 0:
                txs = tx_gen.generate_legit_mass_payments(profile, user.current_time() + timedelta(hours=10), user.user_id)
                for tx in txs:
                    features = user.add_transaction(tx)
                    all_features.append(features)
                    total_legit += 1
                continue

            # Легальные международные переводы для экспортных компаний
            if profile.user_type == "export" and rng.random() < 0.15:
                tx = tx_gen.generate_legit_international(profile, user.current_time() + timedelta(hours=12), user.user_id)
                features = user.add_transaction(tx)
                all_features.append(features)
                total_legit += 1
                continue

            daily_prob = min(profile.daily_activity_rate / 24, 1.0)

            for hour in range(24):
                if rng.random() > daily_prob:
                    continue

                current_time = start_date + timedelta(days=day, hours=hour)

                # Определяем, будет ли транзакция мошеннической
                is_fraud = False

                if total_fraud + total_legit > 0:
                    current_fraud_ratio = total_fraud / (total_fraud + total_legit)
                else:
                    current_fraud_ratio = 0

                if current_fraud_ratio < fraud_ratio and total_fraud < target_fraud:
                    # Вероятность фрода зависит от типа пользователя
                    if profile.user_type == "business":
                        fraud_prob = 0.035
                    elif profile.user_type == "individual":
                        fraud_prob = 0.02
                    else:
                        fraud_prob = 0.01

                    if rng.random() < fraud_prob:
                        is_fraud = True

                if not is_fraud:
                    # Обычная легитимная транзакция
                    raw_tx = tx_gen.generate_normal_transaction(profile, current_time, user.user_id)
                    features = user.add_transaction(raw_tx)
                    all_features.append(features)
                    total_legit += 1

                else:
                    # Выбираем тип мошенничества
                    fraud_type = rng.choice(fraud_scenarios, p=fraud_weights)

                    if fraud_type == "burst_fraud":
                        txs = tx_gen.generate_burst_fraud(profile, current_time, user.user_id)
                        for tx in txs:
                            features = user.add_transaction(tx)
                            all_features.append(features)
                            total_fraud += 1

                    elif fraud_type == "structuring_fraud":
                        txs = tx_gen.generate_structuring_fraud(profile, current_time, user.user_id)
                        for tx in txs:
                            features = user.add_transaction(tx)
                            all_features.append(features)
                            total_fraud += 1

                    elif fraud_type == "account_takeover_fraud":
                        raw_tx = tx_gen.generate_account_takeover_fraud(profile, current_time, user.user_id, user)
                        features = user.add_transaction(raw_tx)
                        all_features.append(features)
                        total_fraud += 1

                    elif fraud_type == "mule_network_fraud":
                        raw_tx = tx_gen.generate_mule_network_fraud(profile, current_time, user.user_id)
                        features = user.add_transaction(raw_tx)
                        all_features.append(features)
                        total_fraud += 1

                    elif fraud_type == "night_fraud":
                        raw_tx = tx_gen.generate_night_fraud(profile, current_time, user.user_id)
                        features = user.add_transaction(raw_tx)
                        all_features.append(features)
                        total_fraud += 1

    df = pd.DataFrame(all_features)
    df = df.sample(frac=1, random_state=random_state).reset_index(drop=True)

    if verbose:
        print(f"\nСгенерировано {len(df)} транзакций")
        print(f"Легитимных: {total_legit} ({total_legit/len(df)*100:.1f}%)")
        print(f"Фрод: {total_fraud} ({total_fraud/len(df)*100:.1f}%)")

    return df


# ------------------------------------------------------------------
# Совместимая обёртка
# ------------------------------------------------------------------
def generate_realistic_dataset(
    n_samples: int = 100_000,
    fraud_ratio: float = 0.02,
    label_noise: float = 0.01,
    random_state: int = 42,
) -> pd.DataFrame:

    n_users = max(1000, int(n_samples / 30))
    days = 30

    df = generate_sequential_dataset(
        n_users=n_users,
        days=days,
        fraud_ratio=fraud_ratio,
        random_state=random_state,
        verbose=False,
    )

    if len(df) > n_samples:
        df = df.sample(n=n_samples, random_state=random_state)
    elif len(df) < n_samples:
        extra = df.sample(n=n_samples - len(df), replace=True, random_state=random_state)
        df = pd.concat([df, extra])

    if label_noise > 0:
        rng = np.random.default_rng(random_state)
        n_noisy = int(len(df) * label_noise)
        noisy_idx = rng.choice(df.index, size=n_noisy, replace=False)
        df.loc[noisy_idx, "is_fraud"] = 1 - df.loc[noisy_idx, "is_fraud"]

    for col in ["receiver_is_new", "is_night_transaction", "is_international", "same_account"]:
        if col in df.columns:
            df[col] = df[col].astype(int)

    for col in FEATURE_COLUMNS + ["is_fraud"]:
        if col not in df.columns:
            df[col] = 0

    return df[FEATURE_COLUMNS + ["is_fraud"]]


def main():
    parser = argparse.ArgumentParser(description="Генератор датасета с честной историей + продвинутые сценарии")
    parser.add_argument("--n-users", type=int, default=5000, help="Количество пользователей")
    parser.add_argument("--days", type=int, default=30, help="Дней симуляции")
    parser.add_argument("--n-samples", type=int, default=None, help="Целевое число строк")
    parser.add_argument("--fraud-ratio", type=float, default=0.02)
    parser.add_argument("--label-noise", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default="dataset.csv")
    args = parser.parse_args()

    if args.n_samples:
        df = generate_realistic_dataset(
            n_samples=args.n_samples,
            fraud_ratio=args.fraud_ratio,
            label_noise=args.label_noise,
            random_state=args.seed,
        )
    else:
        df = generate_sequential_dataset(
            n_users=args.n_users,
            days=args.days,
            fraud_ratio=args.fraud_ratio,
            random_state=args.seed,
            verbose=True,
        )
        if args.label_noise > 0:
            rng = np.random.default_rng(args.seed)
            n_noisy = int(len(df) * args.label_noise)
            noisy_idx = rng.choice(df.index, size=n_noisy, replace=False)
            df.loc[noisy_idx, "is_fraud"] = 1 - df.loc[noisy_idx, "is_fraud"]

    df.to_csv(args.out, index=False)
    print(f"\nСохранено {len(df)} строк -> {args.out}")
    print(f"Доля фрода: {df['is_fraud'].mean():.4f}")
    print("\nПример признаков (первые 3 строки):")
    print(df[FEATURE_COLUMNS].head(3))


if __name__ == "__main__":
    main()