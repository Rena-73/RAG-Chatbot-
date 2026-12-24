"""Round 2: keep variant C's quality while strengthening the grounding rules."""

from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained("google/flan-t5-small")
model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-small")
model.eval()

CHUNK_A = (
    "Section 3: Equipment budget. Each employee receives a home-office equipment "
    "budget of 1,200 EUR, refreshed every three years. The budget covers desks, "
    "chairs, monitors and headsets, but not personal phone contracts. Section 4: "
    "Training. Zentro reimburses up to 2,000 EUR per year for job-related courses, "
    "books and conference tickets. Requests above 500 EUR need manager approval "
    "before purchase."
)
CHUNK_B = (
    "Zentro Cloud Platform - Employee Handbook Section 1: Working hours. Core "
    "working hours at Zentro are 10:00 to 16:00 local time. Employees may start any "
    "time between 07:00 and 10:00. Every employee is entitled to 24 days of paid "
    "annual leave per calendar year, plus public holidays observed in their country "
    "of residence. Section 2: Remote work. Employees may work remotely up to three "
    "days per week without prior approval. Fully remote arrangements require written "
    "sign-off from the department head and are reviewed every six months."
)

NO_ANS = "I could not find the answer in the provided documents."

QUESTIONS = [
    ("How many days of paid annual leave do employees get?", [CHUNK_B, CHUNK_A], "24"),
    ("What is the home office equipment budget?", [CHUNK_A, CHUNK_B], "1,200"),
    ("How many days per week can I work remotely?", [CHUNK_B, CHUNK_A], "three/3"),
    ("How much training reimbursement is available per year?", [CHUNK_A, CHUNK_B], "2,000"),
    ("What are the core working hours?", [CHUNK_B, CHUNK_A], "10:00-16:00"),
    ("Does the equipment budget cover phone contracts?", [CHUNK_A, CHUNK_B], "no"),
    ("What is the capital of Mongolia?", [CHUNK_A, CHUNK_B], "REFUSE"),
]

VARIANTS = {
    "C  (baseline winner)": (
        "Answer the question using only the context below. "
        f'If the context does not contain the answer, say: "{NO_ANS}"\n\n'
        "Context: {context}\n\nQuestion: {question}\nAnswer:"
    ),
    "C+ (adds 'do not guess')": (
        "Answer the question using only the context below. Do not use any outside "
        "knowledge and do not guess. "
        f'If the context does not contain the answer, say: "{NO_ANS}"\n\n'
        "Context: {context}\n\nQuestion: {question}\nAnswer:"
    ),
    "C++ (Source n: labels)": (
        "Answer the question using only the context below. Do not use any outside "
        "knowledge and do not guess. "
        f'If the context does not contain the answer, say: "{NO_ANS}"\n\n'
        "Context: {context}\n\nQuestion: {question}\nAnswer:"
    ),
}


def join(chunks, labelled):
    if labelled:
        return "\n\n".join(f"Source {i}: {c}" for i, c in enumerate(chunks, 1))
    return "\n\n".join(chunks)


for name, template in VARIANTS.items():
    labelled = name.startswith("C++")
    print("=" * 70)
    print(name)
    hits = 0
    for question, chunks, expected in QUESTIONS:
        prompt = template.format(context=join(chunks, labelled), question=question)
        inputs = tok(prompt, return_tensors="pt", truncation=True, max_length=512)
        out = model.generate(
            **inputs, max_new_tokens=64, num_beams=4, early_stopping=True,
            no_repeat_ngram_size=3,
        )
        answer = tok.decode(out[0], skip_special_tokens=True)
        print(f"  want {expected:<12} got {answer!r}")
