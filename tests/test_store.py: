from portfolio_ai.store import Store


def test_messages_persist_across_instances(tmp_path):
    path = tmp_path / "db.sqlite"
    first = Store(path)
    conversation_id = first.create_conversation("hello")
    first.add_message(conversation_id, "user", "hi")
    assert Store(path).messages(conversation_id) == [{"role": "user", "content": "hi"}]


def test_proposal_round_trip(tmp_path):
    store = Store(tmp_path / "db.sqlite")
    store.save_proposal({"id": "p1", "status": "pending"})
    assert store.load_proposal("p1")["status"] == "pending"
    assert store.load_proposal("missing") is None
