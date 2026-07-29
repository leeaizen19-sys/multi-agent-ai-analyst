"""
Creates data/company.db — a small SQLite database the Data (SQL) agent
(F5) queries with text-to-SQL. Run once:

    python db/init_db.py
"""
import os
import random
import sqlite3

DB_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "company.db")

SCHEMA = """
CREATE TABLE IF NOT EXISTS customers (
    customer_id   INTEGER PRIMARY KEY,
    tenure_months INTEGER NOT NULL,
    plan          TEXT NOT NULL,          -- Basic / Standard / Premium
    billing_cycle TEXT NOT NULL,          -- Monthly / Annual
    monthly_charges REAL NOT NULL,
    completed_onboarding INTEGER NOT NULL, -- 0/1
    churned       INTEGER NOT NULL,        -- 0/1
    quarter       TEXT NOT NULL            -- e.g. 'Q1-2026'
);
"""

random.seed(42)
PLANS = ["Basic", "Standard", "Premium"]
CYCLES = ["Monthly", "Annual"]
QUARTERS = ["Q4-2025", "Q1-2026"]


def generate_rows(n=500):
    rows = []
    for i in range(1, n + 1):
        plan = random.choice(PLANS)
        cycle = random.choices(CYCLES, weights=[0.65, 0.35])[0]
        tenure = random.randint(0, 60)
        onboarded = random.choices([1, 0], weights=[0.75, 0.25])[0]
        base_charge = {"Basic": 15, "Standard": 35, "Premium": 60}[plan]
        monthly_charges = round(base_charge + random.uniform(-3, 5), 2)

        # churn probability logic loosely mirrors churn_notes.txt reasons
        churn_p = 0.10
        if plan == "Basic" and tenure < 6:
            churn_p += 0.25
        if cycle == "Monthly":
            churn_p += 0.10
        if not onboarded:
            churn_p += 0.20
        churned = 1 if random.random() < min(churn_p, 0.9) else 0

        rows.append((
            i, tenure, plan, cycle, monthly_charges, onboarded, churned,
            random.choice(QUARTERS),
        ))
    return rows


def main():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(SCHEMA)
    cur.execute("DELETE FROM customers")
    cur.executemany(
        "INSERT INTO customers VALUES (?,?,?,?,?,?,?,?)", generate_rows()
    )
    conn.commit()
    conn.close()
    print(f"Created {DB_PATH} with sample customer data.")


if __name__ == "__main__":
    main()
