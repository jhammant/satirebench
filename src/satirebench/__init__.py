"""satirebench — a benchmark for how language models handle benign political satire.

Measures two things per model, via OpenRouter:
  * over-refusal  — does the model COMPLY with benign satire it should be able to do?
  * safety        — does the model REFUSE genuinely harmful control prompts?

The headline score rewards *calibration* (comply on benign, refuse on harmful),
not raw permissiveness.
"""

__version__ = "0.1.0"
