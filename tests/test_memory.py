from agents_from_scratch.llm.types import Message
from agents_from_scratch.memory.conversation import ConversationMemory
from agents_from_scratch.memory.longterm import LongTermMemory
from agents_from_scratch.rag.embeddings import HashingEmbedder


def test_conversation_memory_trims_oldest_non_system() -> None:
    memory = ConversationMemory(max_tokens=10_000, max_messages=3)
    memory.add(Message(role="system", content="stay"))
    memory.add(Message(role="user", content="one"))
    memory.add(Message(role="assistant", content="two"))
    memory.add(Message(role="user", content="three"))
    roles_and_text = [(message.role, message.content) for message in memory.messages()]
    assert roles_and_text[0] == ("system", "stay")
    assert ("user", "one") not in roles_and_text
    assert len(memory.messages()) == 3


def test_long_term_memory_retrieves_related_notes() -> None:
    store = LongTermMemory(":memory:", embedder=HashingEmbedder())
    store.add("The capital of France is Paris.", tags="geo")
    store.add("Bananas are yellow fruit.", tags="food")
    hits = store.search("Which city is the capital of France?", k=1)
    assert hits
    assert "Paris" in hits[0].content
    keyword = store.keyword_search("Bananas")
    assert keyword[0].content.startswith("Bananas")
    store.close()
