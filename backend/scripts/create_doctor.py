"""Secure local provisioning of a NeuroScreen doctor account."""

import getpass
import sys
from pathlib import Path

# Ensure the backend package is importable when run from backend/.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.database.database import SessionLocal, init_db
from app.services.auth_service import create_user, get_user_by_email


def main() -> None:
    print("\n======================================")
    print(" NeuroScreen - Doctor Account Setup")
    print("======================================\n")

    email = input("Doctor email: ").strip().lower()

    password = getpass.getpass("Create password (hidden): ")
    confirm_password = getpass.getpass("Confirm password (hidden): ")

    if password != confirm_password:
        print("\nERROR: Passwords do not match.")
        raise SystemExit(1)

    if len(password) < 12:
        print("\nERROR: Password must contain at least 12 characters.")
        raise SystemExit(1)

    if len(password) > 128:
        print("\nERROR: Password must not exceed 128 characters.")
        raise SystemExit(1)

    init_db()

    db = SessionLocal()

    try:
        if get_user_by_email(db, email) is not None:
            print("\nERROR: An account with this email already exists.")
            raise SystemExit(1)

        doctor = create_user(
            db=db,
            email=email,
            password=password,
            role="doctor",
        )

        print("\nDoctor account created successfully.")
        print(f"User ID: {doctor.id}")
        print(f"Email: {doctor.email}")
        print(f"Role: {doctor.role}")
        print(f"Active: {doctor.is_active}")
        print("\nKeep your password private.")

    except ValueError as exc:
        print(f"\nERROR: {exc}")
        raise SystemExit(1)

    finally:
        db.close()


if __name__ == "__main__":
    main()
