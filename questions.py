#!/usr/bin/env python3
"""10 control questions over the CISSP knowledge base (Day 22).

Each item has THREE clear fields:
  question         — the question to ask;
  expected_answer  — what a correct answer must contain (used for grading);
  scope            — search scope: a chapter name to RESTRICT the vector search
                     via metadata pre-filter (e.g. "Chapter 16"), or "" (empty)
                     to search the WHOLE book.

Note: scope restricts search only on indexes that carry `section` metadata
(structure/sentences). On `fixed` indexes section is null, so scope is ignored
(search falls back to the whole index).

Users may add / edit / delete questions in the web UI before running.
"""

CONTROL_QUESTIONS = [
    {
        "id": 1,
        "question": "What is the difference between authentication and authorization?",
        "expected_answer": "Authentication verifies a subject's identity; authorization "
                           "determines what an already-authenticated subject may do.",
        "scope": "",
    },
    {
        "id": 2,
        "question": "What is the CIA triad in information security?",
        "expected_answer": "Confidentiality, Integrity, and Availability — the three core "
                           "properties protecting information.",
        "scope": "",
    },
    {
        "id": 3,
        "question": "How does total risk differ from residual risk?",
        "expected_answer": "Total risk is the risk before controls; residual risk is what "
                           "remains after countermeasures are applied.",
        "scope": "",
    },
    {
        "id": 4,
        "question": "What are FAR, FRR, and the crossover error rate in biometrics?",
        "expected_answer": "FRR (Type I) is a false rejection; FAR (Type II) is a false "
                           "accept; CER is where they are equal — lower is more accurate.",
        "scope": "",
    },
    {
        "id": 5,
        "question": "What is the difference between the DAC, MAC, and RBAC access control models?",
        "expected_answer": "DAC: owner sets access; MAC: system policy via labels/clearances; "
                           "RBAC: access granted through roles.",
        "scope": "",
    },
    {
        "id": 6,
        "question": "What is the difference between symmetric and asymmetric encryption?",
        "expected_answer": "Symmetric uses one shared key and is fast; asymmetric uses a "
                           "public/private key pair, solving key exchange and enabling signatures.",
        "scope": "",
    },
    {
        "id": 7,
        "question": "How does the TLS handshake work and what does TLS 1.3 improve?",
        "expected_answer": "Negotiates version/ciphers, exchanges keys, authenticates via "
                           "certificate; TLS 1.3 simplifies the handshake and drops weak ciphers.",
        "scope": "",
    },
    {
        "id": 8,
        "question": "What is defense in depth?",
        "expected_answer": "Layered defense: multiple different mechanisms so failure of one "
                           "layer does not grant access; reduces the attack surface.",
        "scope": "",
    },
    {
        "id": 9,
        "question": "What is single sign-on (SSO) and federated identity?",
        "expected_answer": "SSO is one login to many systems; federation is cross-domain trust "
                           "(SAML/OIDC) where one provider's identity is accepted by others.",
        "scope": "",
    },
    {
        "id": 10,
        "question": "What are RTO and RPO in business continuity planning?",
        "expected_answer": "RTO is the acceptable time to restore a service; RPO is the "
                           "acceptable amount of data loss (recovery point in time).",
        "scope": "",
    },
]


def all_questions() -> list[dict]:
    return CONTROL_QUESTIONS
