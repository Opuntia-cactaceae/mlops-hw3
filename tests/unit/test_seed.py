from app.db.connection import psycopg_url


def test_sqlalchemy_database_url_is_accepted_by_psycopg() -> None:
    assert psycopg_url("postgresql+psycopg://user:pass@db:5432/app") == (
        "postgresql://user:pass@db:5432/app"
    )
