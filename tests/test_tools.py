"""Unit tests for I/O tools."""
import json
from pathlib import Path

import pytest

from wealth_advisor.errors import ClientNotFoundError, DataUnavailableError
from wealth_advisor.tools.crm import JsonCRMTool
from wealth_advisor.tools.market import JsonMarketTool


def _write_clients(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data))


def test_crm_get_client_returns_client(tmp_path: Path):
    clients_file = tmp_path / "clients.json"
    txns_file = tmp_path / "transactions.json"
    _write_clients(clients_file, {
        "C001": {"id": "C001", "name": "Test", "age": 30, "risk_profile": "moderate",
                 "net_worth": 100000, "country": "ID", "occupation": "engineer"}
    })
    txns_file.write_text(json.dumps({"C001": []}))

    crm = JsonCRMTool(clients_file=clients_file, transactions_file=txns_file)
    client = crm.get_client("C001")

    assert client.id == "C001"
    assert client.name == "Test"


def test_crm_unknown_client_raises(tmp_path: Path):
    clients_file = tmp_path / "clients.json"
    txns_file = tmp_path / "transactions.json"
    clients_file.write_text(json.dumps({}))
    txns_file.write_text(json.dumps({}))

    crm = JsonCRMTool(clients_file=clients_file, transactions_file=txns_file)

    with pytest.raises(ClientNotFoundError):
        crm.get_client("C999")


def test_crm_missing_file_raises_data_unavailable(tmp_path: Path):
    crm = JsonCRMTool(
        clients_file=tmp_path / "nope.json",
        transactions_file=tmp_path / "nope2.json",
    )
    with pytest.raises(DataUnavailableError):
        crm.get_client("C001")


def test_crm_get_transactions_returns_list(tmp_path: Path):
    clients_file = tmp_path / "clients.json"
    txns_file = tmp_path / "transactions.json"
    _write_clients(clients_file, {
        "C001": {"id": "C001", "name": "Test", "age": 30, "risk_profile": "moderate",
                 "net_worth": 100000, "country": "ID", "occupation": "engineer"}
    })
    txns_file.write_text(json.dumps({
        "C001": [{"id": "t1", "client_id": "C001", "timestamp": "2026-04-01T10:00:00",
                  "amount": -50.0, "currency": "USD", "category": "food",
                  "merchant": "X", "country": "ID"}]
    }))

    crm = JsonCRMTool(clients_file=clients_file, transactions_file=txns_file)
    txns = crm.get_transactions("C001")

    assert len(txns) == 1
    assert txns[0].id == "t1"


def test_market_get_context_returns_snapshot(tmp_path: Path):
    market_file = tmp_path / "market.json"
    market_file.write_text(json.dumps({
        "asof": "2026-04-30T00:00:00",
        "indices": {"S&P500": 4800.0},
        "fx_rates": {"USD_IDR": 16000.0},
        "notes": "ok",
    }))

    market = JsonMarketTool(market_file=market_file)
    snap = market.get_context()

    assert snap.indices["S&P500"] == 4800.0
