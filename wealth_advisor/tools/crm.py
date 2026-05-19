"""JSON-backed CRM tool -- reads client and transaction fixtures."""
from __future__ import annotations

import json
from pathlib import Path

from wealth_advisor.errors import ClientNotFoundError, DataUnavailableError
from wealth_advisor.models import Client, Transaction


class JsonCRMTool:
    """Reads from data/clients.json and data/transactions.json."""

    name = "crm"

    def __init__(
        self,
        clients_file: Path = Path("data/clients.json"),
        transactions_file: Path = Path("data/transactions.json"),
    ) -> None:
        self.clients_file = Path(clients_file)
        self.transactions_file = Path(transactions_file)

    def _load(self, path: Path) -> dict:
        if not path.exists():
            raise DataUnavailableError(f"CRM data file missing: {path}")
        try:
            return json.loads(path.read_text())
        except json.JSONDecodeError as e:
            raise DataUnavailableError(f"CRM data corrupt: {path}: {e}") from e

    def get_client(self, client_id: str) -> Client:
        data = self._load(self.clients_file)
        if client_id not in data:
            raise ClientNotFoundError(f"client_id={client_id!r} not in CRM")
        return Client(**data[client_id])

    def get_transactions(self, client_id: str) -> list[Transaction]:
        data = self._load(self.transactions_file)
        records = data.get(client_id, [])
        return [Transaction(**r) for r in records]
