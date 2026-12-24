"""
qa_engine.py
============

RAG PIPELINE STEPS 6 + 7:  retrieved chunks  ->  prompt  ->  FLAN-T5  ->  answer.

This is the "G" (Generation) in RAG, and it is where the grounding rules
live:

  1. Embed the question with the *same* model used for the documents.
  2. Ask Qdrant for the top-k most similar chunks.
  3. If nothing is similar enough, refuse immediately -- do not even call
     the LLM. A model handed irrelevant context will happily invent an
     answer, so the cheapest anti-hallucination guard is not to ask.
  4. Otherwise build a prompt that contains ONLY those chunks and an
     instruction to answer from them alone.
  5. Generate with google/flan-t5-small, locally, no API key.

FLAN-T5-small is a 77M-parameter instruction-tuned model. It is tiny, so it
answers in short extractive phrases rather than prose -- which is actually
what you want for a grounded document QA demo.
"""

from __future__ import annotations

from typing import Any

from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

LLM_MODEL_NAME = "google/flan-t5-small"

# The exact sentence we must return when the documents do not answer the
# question. Kept as a constant so the prompt, the low-score guard and the
# output validation all use the identical wording.
NO_ANSWER_MESSAGE = "I could not find the answer in the provided documents."

# Cosine-similarity floor. If even the best-matching chunk scores below this,
# the question is treated as off-topic for the uploaded documents.
DEFAULT_SCORE_THRESHOLD = 0.25

# FLAN-T5's encoder was trained at 512 tokens. We reserve a little room for
# the instruction and the question, and truncate the context to fit.
MAX_INPUT_TOKENS = 512
RESERVED_TOKENS = 96

# The one and only RAG prompt template.
#
# Everything the model is allowed to know is in `{context}`. The rules above
# it ("only the context", "do not guess", and the exact sentence to use when
# the answer is absent) are what turn a general-purpose LLM into a
# document-grounded one.
#
# The exact wording here was tuned against FLAN-T5-small, and small models are
# genuinely fussy about it. Two lessons that cost real debugging time:
#
#   * Labelling chunks "[1] ... [2] ..." made the model answer with the
#     literal string "[2]" -- it copied the nearest label instead of the
#     content. "Source 1: ..." does not have that problem.
#   * A longer, multi-line instruction block made answers *worse*
#     ("(3).", "b).") than this compact one-line version.
#
# If you swap in a bigger model, this template will still work; it is just
# more forgiving there.
PROMPT_TEMPLATE = (
    "Answer the question using only the context below. Do not use any outside "
    "knowledge and do not guess. "
    f'If the context does not contain the answer, say: "{NO_ANSWER_MESSAGE}"\n\n'
    "Context: {context}\n\n"
    "Question: {question}\n"
    "Answer:"
)


class QAEngine:
    """Question -> retrieval -> grounded prompt -> local LLM -> answer."""

    def __init__(self, model_name: str = LLM_MODEL_NAME) -> None:
        # Downloaded once (~300 MB) into ~/.cache/huggingface, then offline.
        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        self.model.eval()  # inference only: disables dropout

    # -----------------------------------------------------------------
    # STEP 6: build the grounded prompt
    # -----------------------------------------------------------------
    def build_prompt(self, question: str, chunks: list[dict[str, Any]]) -> str:
        """
        Assemble the RAG prompt.

        The structure is: instructions -> numbered context -> question.
        Numbering the chunks ("Source 1:", "Source 2:", ...) keeps them
        apart, and lines them up with the sources we show in the UI.

        Note what is *absent*: no chat history, no outside knowledge, no
        document-specific hints. Whatever the model says has to come from
        the context block or from the refusal instruction.
        """
        context_block = self._fit_context(question, chunks)
        return PROMPT_TEMPLATE.format(context=context_block, question=question)

    def _fit_context(self, question: str, chunks: list[dict[str, Any]]) -> str:
        """
        Join the retrieved chunks into one context block that fits in the
        model's 512-token input window.

        Chunks arrive sorted best-match-first, so we add them in order and
        stop when the budget runs out. That way, if something has to be
        dropped, it is the least relevant chunk.
        """
        # The instructions and the question itself also cost tokens, so we
        # measure the prompt with an empty context to get our real budget.
        skeleton = PROMPT_TEMPLATE.format(context="", question=question)
        overhead = len(self.tokenizer.encode(skeleton))
        budget = max(MAX_INPUT_TOKENS - RESERVED_TOKENS - overhead, 32)

        pieces: list[str] = []
        used = 0

        for number, chunk in enumerate(chunks, start=1):
            # "Source 1: ..." rather than "[1] ..." -- see PROMPT_TEMPLATE.
            piece = f"Source {number}: {chunk['text']}"
            cost = len(self.tokenizer.encode(piece, add_special_tokens=False))

            if used + cost > budget:
                if pieces:
                    break
                # The single best chunk is already too long on its own:
                # keep a hard-truncated version rather than no context.
                ids = self.tokenizer.encode(piece, add_special_tokens=False)[:budget]
                piece = self.tokenizer.decode(ids, skip_special_tokens=True)
                cost = len(ids)

            pieces.append(piece)
            used += cost

        return "\n\n".join(pieces)

    # -----------------------------------------------------------------
    # STEP 7: run the local LLM
    # -----------------------------------------------------------------
    def generate(self, prompt: str, max_new_tokens: int = 128) -> str:
        """
        Run FLAN-T5 on the prompt and return the decoded text.

        Beam search (`num_beams=4`) instead of sampling, because for grounded
        extraction we want the most likely answer, not a creative one. There
        is no `temperature` here on purpose: greedy/beam decoding is
        deterministic, so the same question gives the same answer.
        """
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=MAX_INPUT_TOKENS,
        )

        output_ids = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            num_beams=4,
            early_stopping=True,
            no_repeat_ngram_size=3,
        )

        return self.tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()

    # -----------------------------------------------------------------
    # The full query path, tying steps 3 -> 7 together
    # -----------------------------------------------------------------
    def answer(
        self,
        question: str,
        embedder,
        store,
        top_k: int = 4,
        score_threshold: float = DEFAULT_SCORE_THRESHOLD,
    ) -> dict[str, Any]:
        """
        Answer one question end to end.

        Args:
            embedder: an `embeddings.Embedder`.
            store: a `vector_store.VectorStore`.

        Returns a dict the UI can render directly:
            answer   -> the final text
            sources  -> the retrieved chunks (with filename/page/score)
            prompt   -> the exact prompt sent to the LLM (for transparency)
            grounded -> False when we refused for lack of context
        """
        question = question.strip()
        if not question:
            return {
                "answer": "Please type a question.",
                "sources": [],
                "prompt": "",
                "grounded": False,
            }

        # Nothing indexed yet -> there is no context to ground an answer in.
        if store.count() == 0:
            return {
                "answer": (
                    "No documents are indexed yet. Upload a PDF in the sidebar "
                    "and click 'Process PDFs' first."
                ),
                "sources": [],
                "prompt": "",
                "grounded": False,
            }

        # --- retrieval: question -> vector -> nearest chunks ---
        query_vector = embedder.embed_query(question)
        hits = store.search(query_vector, top_k=top_k)

        # --- guard: is anything actually relevant? ---
        if not hits or hits[0]["score"] < score_threshold:
            return {
                "answer": NO_ANSWER_MESSAGE,
                # Still show what we found, so the user can see *why* we
                # refused (all the scores will be low).
                "sources": hits,
                "prompt": "",
                "grounded": False,
            }

        # --- generation ---
        prompt = self.build_prompt(question, hits)
        raw_answer = self.generate(prompt)
        answer = self._validate(raw_answer)

        return {
            "answer": answer,
            "sources": hits,
            "prompt": prompt,
            "grounded": answer != NO_ANSWER_MESSAGE,
        }

    @staticmethod
    def _validate(answer: str) -> str:
        """
        Last-line check on the model's output.

        A 77M-parameter model sometimes replies with an empty string, a bare
        punctuation mark, or a paraphrase of "I don't know". Any of those
        mean the same thing as our refusal message, so we normalise them to
        the exact wording the spec requires.

        Careful with the length check: "how many days per week can I work
        remotely?" is legitimately answered with "3". So the test is "does
        this contain any letter or digit at all", NOT "is this long enough" --
        an earlier `len(cleaned) < 2` rule silently threw away every correct
        single-digit answer.
        """
        cleaned = answer.strip().strip('"').strip()

        if not any(character.isalnum() for character in cleaned):
            return NO_ANSWER_MESSAGE

        no_answer_signals = (
            "i could not find",
            "i cannot find",
            "not in the context",
            "no answer",
            "i don't know",
            "i do not know",
            "unanswerable",
        )
        if any(signal in cleaned.lower() for signal in no_answer_signals):
            return NO_ANSWER_MESSAGE

        return cleaned
