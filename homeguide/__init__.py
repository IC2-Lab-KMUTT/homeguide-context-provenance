"""HomeGuide: a teaching RAG chatbot about smart homes and assistive technology for older adults.

Pipeline: ingest (PDF -> text -> chunks) -> index (BM25) -> guardrails (safety screen, scope router)
-> generate (extractive or Claude) -> verify citations -> respond and log.
"""
__version__ = "1.0.0"
