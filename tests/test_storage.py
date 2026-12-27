import hashlib
import os
from types import SimpleNamespace
from uuid import uuid4

import pytest
from google.auth.credentials import AnonymousCredentials
from google.cloud import firestore

import account
import database


@pytest.mark.skipif(
    os.getenv("FIRESTORE_EMULATOR_HOST") != "127.0.0.1:8964",
    reason="Requires local emulator",
)
def test_accounts(monkeypatch):
    monkeypatch.setattr(database, "setting", lambda name: "")
    db = firestore.Client(project="demo-medichat", credentials=AnonymousCredentials())
    users = [uuid4().hex + "@example.invalid" for _ in range(3)]
    uid = database.authenticate(db, users[0], "217594", True)
    with pytest.raises(database.Notice):
        database.authenticate(db, users[0], "123456", True)
    assert database.authenticate(db, users[0], "217594") == uid
    store = database.Store({}, db, uid)
    store.edit("medications", "a", dict(name="Example"))
    assert database.Store({}, db, uid).profile["medications"][0]["name"] == "Example"
    store.write(
        "records",
        "a",
        dict(name="Sample", summary="Example", file_data_b64="a" * 790000),
    )
    assert store.entries("records")[0]["summary"] == "Example"
    assert "file_data_b64" not in store.entries("records")[0]
    assert "pin_hash" not in store.export()["profile"]
    store.write("conversations", "b", dict(title="Test", messages=[]))
    assert store.entries("conversations")[0]["id"] == "b"
    store.delete("conversations", "b")
    assert store.entries("conversations") == []
    friend = database.authenticate(db, users[1], "278537", True)
    other = database.Store({}, db, friend)
    monkeypatch.setattr(account.st, "rerun", lambda: None)
    monkeypatch.setattr(account, "S", SimpleNamespace(email=users[0]))
    account.relationship(store, friend, "invite")
    account.S.email = users[1]
    account.relationship(other, uid, "accept")
    with pytest.raises(database.Notice):
        account.shared(other, uid, "records")
    account.relationship(store, friend, "grant", ["records"])
    assert account.shared(other, uid, "records") == [("Sample", "Example")]
    with pytest.raises(database.Notice):
        account.shared(other, uid, "meds")
    account.relationship(store, friend, "unlink")
    with pytest.raises(database.Notice):
        account.shared(other, uid, "records")
    old = hashlib.sha256((users[2] + database.LEGACY_SALT).encode()).hexdigest()
    ref = db.collection("medichat_profiles").document(old)
    ref.create(
        {
            "pin_hash": hashlib.sha256(
                ("1234" + old + database.LEGACY_SALT).encode()
            ).hexdigest()
        }
    )
    assert database.authenticate(db, users[2], "1234") == old
    assert ref.get().to_dict()["pin_hash"].startswith("$2")
    for _ in range(5):
        with pytest.raises(database.Notice):
            database.authenticate(db, users[0], "111111")
    with pytest.raises(database.Notice):
        database.authenticate(db, users[0], "217594")
    db.recursive_delete(store.ref)
    assert not store.ref.get().exists
