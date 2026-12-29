#!/usr/bin/env python
"""
Precompute answers for common questions so they serve instantly at runtime.

Run AFTER ingestion, whenever the source documents change:

    python -m scripts.precompute_faq
    python -m scripts.precompute_faq --only "Tell me about PersonaQuery."

Because this runs offline, a rate limit is a non-event: it waits and
retries instead of degrading a live visitor's answer. That's the whole
trade — move the quota risk from request time to build time.

Questions come from two places:
  - src/eval/qa.jsonl (the golden set — by definition the things worth
    getting right, and already curated). Its first-person questions ("What
    is my phone number?") are skipped: they exist to test the identity
    rules, and a cached second-person answer would be served to visitors,
    who are third parties. FAQ_OVERRIDES carries the third-person versions.
  - FAQ_EXTRA and FAQ_OVERRIDES below (phrasings a recruiter would actually
    type, which the eval set doesn't cover because it was written for
    measurement)

FAQ_OVERRIDES holds hand-written answers, which are never sent to the model.
Today it covers every question above, so a full rebuild needs the embedding
model but no Groq key.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from src.core.config import RAG_STORAGE_DIR as STORAGE_DIR
from src.rag.embedder import DEFAULT_EMBED_MODEL, get_embedder
from src.rag.faq_cache import CHUNKS_PATH, index_sha
from src.rag.rag import run_rag

OUT_PATH = Path(STORAGE_DIR) / "faq_cache.json"
QA_PATH = Path(__file__).resolve().parents[1] / "src" / "eval" / "qa.jsonl"

# Pacing between calls. Generous on purpose: this is a build step, nobody is
# waiting on it, and being gentle here avoids tripping provider rate limits
# mid-run.
PACE_S = float(os.getenv("FAQ_PACE_S", "6.0"))
MAX_ATTEMPTS = 3

# Golden-set questions asked as Rudra ("my", "I"); eval-only, never cached.
_FIRST_PERSON = re.compile(r"\b(i|my|me|mine)\b", re.IGNORECASE)

# Questions answered by the model at build time. Empty on purpose: every
# common question is hand-written in FAQ_OVERRIDES, so a rebuild spends no
# Groq quota and cannot reintroduce a wrong generated answer. Add a question
# here only to have the model draft one.
FAQ_EXTRA: list[str] = []

# Hand-written answers. Sources are (file_name, section prefix) and are
# resolved against the CURRENT index at build time, so snippets never go
# stale; a missing section fails the build rather than citing nothing.
# [[cite:N]] refers to the N-th source in the list. House rules: third person,
# answer first, each claim cited to a passage that states it, and where the
# documents disagree (end months, who presses submit in JobPilot) only what
# they agree on. Re-check an answer when its section in data/curated changes.
#
# LEAD: _PERSONAQUERY, _PIPELINE and _LLM name the model and the search steps.
# Re-check them last, against the final code.

# The question from the bug report. Its live answer cited passages that merely
# contain the name and left out the Master's; these are the ones about him.
_WHO = {
    "answer": (
        "Rudra Joshi is an AI engineer in Sydney, Australia [[cite:1]]. He holds "
        "a Master of Computer Science from the University of Wollongong, "
        "majoring in Machine Learning and Big Data [[cite:2]], has full "
        "Australian work rights and is seeking his first commercial AI/ML or "
        "software engineering role [[cite:3]]. In his own words, he builds \"AI "
        "systems that run in production\" and cares about LLM grounding and "
        "retrieval quality [[cite:4]]. He built and deployed PersonaQuery, the "
        "retrieval-augmented assistant on his portfolio site [[cite:5]]. "
        "Earlier, he interned in Vadodara, India, building an Android app at "
        "TSPL and web app modules at Tntra [[cite:6]]. He also co-authored the "
        "Cognitive-Chair paper, which won Best Paper at AIST 2022 [[cite:7]]."
    ),
    "sources": [
        ("linkedin-profile.md", "Rudra Joshi on LinkedIn"),
        ("education.md", "Master of Computer Science"),
        ("Rudra_CV.pdf", "SUMMARY"),
        ("linkedin-profile.md", "About"),
        ("projects.md", "PersonaQuery", "Google Cloud"),
        ("Rudra_CV.pdf", "EXPERIENCE"),
        ("awards-and-certifications.md", "IEEE Best Paper"),
    ],
}

_SUMMARY = {
    "answer": (
        "Rudra has a Master of Computer Science and full Australian work rights, "
        "and is seeking a first commercial AI/ML or software engineering role "
        "[[cite:1]]. He is based in Sydney and open to relocation [[cite:2]].\n\n"
        "- **AI projects:** PersonaQuery, a retrieval-augmented assistant he "
        "built and deployed on Google Cloud Run [[cite:3]], and JobPilot, a "
        "6-stage job-application pipeline that uses Claude models [[cite:4]].\n"
        "- **Internships:** an Android app at TSPL in Java/Spring Boot and MySQL, "
        "and web app modules at Tntra, both in Vadodara, India [[cite:5]].\n"
        "- **Education:** a Master's at the University of Wollongong, majoring in "
        "Machine Learning and Big Data [[cite:6]], after a Bachelor of "
        "Technology at GSFC University [[cite:7]].\n"
        "- **Recognition:** co-author of the Cognitive-Chair paper, Best Paper at "
        "AIST 2022 [[cite:8]]."
    ),
    "sources": [
        ("Rudra_CV.pdf", "SUMMARY"),
        ("Rudra_CV.pdf", "RUDRA JOSHI", "open to relocation"),
        ("projects.md", "PersonaQuery", "Google Cloud"),
        ("Rudra_CV.pdf", "KEYPROJECTS", "6-stage"),
        ("Rudra_CV.pdf", "EXPERIENCE"),
        ("education.md", "Master of Computer Science"),
        ("education.md", "Bachelor of Technology"),
        ("awards-and-certifications.md", "IEEE Best Paper"),
    ],
}

# Years only: the documents disagree on the months.
_EDUCATION = {
    "answer": (
        "Rudra holds a Master of Computer Science from the University of "
        "Wollongong, awarded in 2025, with a major in Machine Learning and Big "
        "Data. It came with the UOW Postgraduate Academic Excellence "
        "Scholarship, a 30% tuition fee waiver [[cite:1]]. Before that he "
        "completed a Bachelor of Technology in Computer Science and Engineering, "
        "specialising in Data Science, at GSFC University in Vadodara, India "
        "(2019 to 2023). He received its Achiever's Award for the 2021-22 "
        "academic year [[cite:2]]."
    ),
    "sources": [
        ("education.md", "Master of Computer Science"),
        ("education.md", "Bachelor of Technology"),
    ],
}

# The generated answer said "no paid employment or internship history is
# stated". TSPL and Technoride are one job; its end month differs by document.
_EXPERIENCE = {
    "answer": (
        "Rudra has worked as an independent AI engineer since July 2023, after "
        "internships at two companies in Vadodara, India. He is seeking his "
        "first commercial AI/ML or software engineering role [[cite:1,2,3]].\n\n"
        "- **Independent AI Engineer (Jul 2023 to present):** self-directed work "
        "building PersonaQuery and HealthEcho end-to-end [[cite:2]].\n"
        "- **Android development, Technoride Solution Private Ltd, or TSPL (from "
        "Jan 2023 to mid-2023):** built an Android application end-to-end with "
        "a Spring Boot REST API, a MySQL database and analytics charts "
        "[[cite:3,4]].\n"
        "- **Engineering intern, Tntra (between Jun and Dec 2022):** built and "
        "shipped web app modules [[cite:3]], then trained in data science, IoT, "
        "cyber security and cloud computing [[cite:5]]."
    ),
    "sources": [
        ("Rudra_CV.pdf", "SUMMARY"),
        ("linkedin-profile.md", "Independent AI Engineer"),
        ("Rudra_CV.pdf", "EXPERIENCE"),
        ("linkedin-profile.md", "Android Developer"),
        ("linkedin-profile.md", "Multi Domain Intern"),
    ],
}

_INTERNSHIPS = {
    "answer": (
        "Rudra interned at two companies, both in Vadodara, India [[cite:1]].\n\n"
        "- **Technoride Solution Private Ltd (TSPL), from January 2023:** built "
        "an Android application end-to-end with a Spring Boot REST API backend "
        "and a MySQL database, showing statistics as filterable charts "
        "[[cite:2]].\n"
        "- **Tntra, from June 2022:** LinkedIn lists two roles. As a Full Stack "
        "Intern he built web applications [[cite:3]]. As a Multi Domain Intern "
        "he trained in data science, IoT, Industry 4.0, cyber security and cloud "
        "computing, and worked in a three-person team [[cite:4]]."
    ),
    "sources": [
        ("Rudra_CV.pdf", "EXPERIENCE"),
        ("linkedin-profile.md", "Android Developer"),
        ("linkedin-profile.md", "Full Stack Intern"),
        ("linkedin-profile.md", "Multi Domain Intern"),
    ],
}

_PROJECTS = {
    "answer": (
        "Rudra's portfolio lists six main projects [[cite:1]]:\n\n"
        "- **PersonaQuery:** a retrieval-augmented assistant that answers "
        "questions about him with citations [[cite:2]].\n"
        "- **LLMRouter:** a gateway that sends each prompt to a cheap or a strong "
        "model [[cite:3]].\n"
        "- **Cognitive-Chair:** a wheelchair controlled through EEG and EOG "
        "signals. The paper won Best Paper at AIST 2022 [[cite:4]].\n"
        "- **JobPilot:** a multi-agent system that prepares job applications "
        "[[cite:5]].\n"
        "- **HealthEcho:** a full-stack symptom chatbot [[cite:6]].\n"
        "- **Deep Reinforcement Learning study:** a comparison of DDPG, TD3, SAC "
        "and PPO [[cite:7]].\n\n"
        "He also built the portfolio site itself with React, TypeScript and "
        "three.js [[cite:8]], and an Android app at Technoride [[cite:9]]."
    ),
    "sources": [
        ("projects.md", "Rudra's projects at a glance"),
        ("projects.md", "PersonaQuery", "Google Cloud"),
        ("projects.md", "LLMRouter", "Go gateway"),
        ("projects.md", "Cognitive-Chair"),
        ("projects.md", "JobPilot"),
        ("projects.md", "HealthEcho"),
        ("projects.md", "Deep Reinforcement Learning"),
        ("projects.md", "Personal portfolio site"),
        ("linkedin-profile.md", "Android Developer"),
    ],
}

_PERSONAQUERY = {
    "answer": (
        "PersonaQuery is a retrieval-augmented assistant that Rudra built and "
        "deployed. It answers questions about him from his CV and curated notes, "
        "with inline citations, and it powers the \"Ask my AI\" section of "
        "https://rudrajoshi.dev [[cite:1]].\n\n"
        "- **Search:** by meaning with dense embeddings and by keyword with BM25. "
        "Reciprocal Rank Fusion merges the two and ColBERT reranks the result "
        "[[cite:2]].\n"
        "- **Answers:** Qwen3.8-27B on Groq writes them. A generated answer with "
        "no citation is blocked and replaced with cited text from the documents "
        "[[cite:1]].\n"
        "- **Backend:** Python and FastAPI on Google Cloud Run [[cite:1]].\n"
        "- **Checks:** on every push, CI runs the full pytest suite and a "
        "retrieval gate that can fail the build [[cite:3]]."
    ),
    "sources": [
        ("projects.md", "PersonaQuery", "Google Cloud"),
        ("projects.md", "PersonaQuery retrieval"),
        ("projects.md", "PersonaQuery engineering"),
    ],
}

_PIPELINE = {
    "answer": (
        "PersonaQuery searches Rudra's documents twice, merges the results, and "
        "must cite what it uses [[cite:1,2]].\n\n"
        "1. **Search:** dense embeddings (`BAAI/bge-small-en-v1.5`) match by "
        "meaning and BM25 matches by keyword [[cite:1]].\n"
        "2. **Rank:** Reciprocal Rank Fusion combines the two rankings, then "
        "ColBERT late interaction reranks them [[cite:1]].\n"
        "3. **Answer:** Qwen3.8-27B on Groq writes the reply, and only the "
        "passages it cites are returned as sources [[cite:2]].\n"
        "4. **Guard:** a generated answer with no citation is replaced with cited "
        "text from the documents [[cite:2]].\n\n"
        "On every push, CI runs a retrieval gate that fails the build if "
        "quality drops below its threshold [[cite:3]]."
    ),
    "sources": [
        ("projects.md", "PersonaQuery retrieval"),
        ("projects.md", "PersonaQuery", "Google Cloud"),
        ("projects.md", "PersonaQuery engineering"),
    ],
}

_LLM = {
    "answer": (
        "PersonaQuery, this assistant, uses Qwen3.8-27B on the Groq free tier, at "
        "temperature 0.2. Earlier versions ran a multi-provider failover chain, "
        "then Anthropic Claude, then Hugging Face Llama-3.3-70B [[cite:1]]."
    ),
    "sources": [("projects.md", "PersonaQuery", "Google Cloud")],
}

_LLMROUTER = {
    "answer": (
        "LLMRouter is an OpenAI-compatible gateway that sends each prompt to a "
        "cheap or a strong model, depending on how hard it is [[cite:1]].\n\n"
        "- **Routing:** a Go gateway asks a Python (FastAPI) service to score the "
        "prompt from 0 to 1. From 0.5 up it takes the strong model [[cite:1]].\n"
        "- **Failover:** it works down a ranked list of models. If the strong "
        "tier is down, the cheap one answers and the response is marked as "
        "degraded [[cite:1]].\n"
        "- **Status:** an MVP with 53 test functions. It has not been load-tested "
        "or run against real providers. The scorer can be fooled: it rates "
        "\"Is P equal to NP?\" as easy [[cite:2]].\n\n"
        "Claude wrote the first version at Rudra's direction [[cite:2]]."
    ),
    "sources": [
        ("projects.md", "LLMRouter", "Go gateway"),
        ("projects.md", "LLMRouter status"),
    ],
}

# The CV says the pipeline submits applications; the site says a person does.
_JOBPILOT = {
    "answer": (
        "JobPilot is Rudra's multi-agent system for job applications, from "
        "sourcing listings to tailoring documents and filling in forms "
        "[[cite:1]].\n\n"
        "- **Find and score:** it scrapes listings from several job sites and "
        "gives each a 0-100 match score with Claude Haiku [[cite:2]].\n"
        "- **Write:** it tailors a LaTeX resume, then drafts a cover letter with "
        "Claude Opus in an actor-critic loop with a 14-point QA gate "
        "[[cite:2]].\n"
        "- **Fill in:** a Playwright agent fills in the application form "
        "[[cite:2]].\n"
        "- **Stack:** Python, the Anthropic SDK, Playwright, Pydantic and "
        "Tenacity [[cite:3]].\n\n"
        "The portfolio site calls it a prototype with no measured results yet "
        "[[cite:3]]."
    ),
    "sources": [
        ("projects.md", "JobPilot", "from sourcing"),
        ("Rudra_CV.pdf", "KEYPROJECTS", "6-stage"),
        ("projects.md", "JobPilot models"),
    ],
}

_HEALTHECHO = {
    "answer": (
        "HealthEcho is a web app by Rudra where people describe symptoms in "
        "plain text and get brief health advice generated by a hosted LLM. It "
        "gives general information and is no substitute for a doctor "
        "[[cite:1]].\n\n"
        "- **Frontend:** Next.js 15 with React, TypeScript and Tailwind CSS "
        "[[cite:1]].\n"
        "- **Backend:** an Express.js service that sends the text to Together "
        "AI's Mixtral-8x7B model and returns the advice, shown with a "
        "typewriter animation [[cite:1]].\n"
        "- **Engineering:** separate routes and secrets kept in environment "
        "settings [[cite:2]]."
    ),
    "sources": [
        ("projects.md", "HealthEcho"),
        ("Rudra_CV.pdf", "KEYPROJECTS", "HealthEcho [Live]"),
    ],
}

_CHAIR = {
    "answer": (
        "Cognitive-Chair is an AI-based brain-sensing wheelchair for paraplegic "
        "and quadriplegic users who cannot operate a joystick. It is controlled "
        "through EEG and EOG signals, using a brain-computer interface "
        "[[cite:1]].\n\n"
        "1. **Sense:** electrodes pick up brainwave activity in the Gamma, Beta, "
        "Alpha, Theta and Delta bands [[cite:1]].\n"
        "2. **Decode:** a processing pipeline extracts features and decodes the "
        "movement the person intends [[cite:1]].\n"
        "3. **Act:** the decoded command drives the motor controller "
        "[[cite:1]].\n\n"
        "Rudra co-authored the paper during the B.Tech at GSFC University "
        "[[cite:1]]. It won Best Paper at the 4th International Conference on "
        "Artificial Intelligence and Speech Technology, AIST 2022 [[cite:2]]."
    ),
    "sources": [
        ("projects.md", "Cognitive-Chair"),
        ("awards-and-certifications.md", "IEEE Best Paper"),
    ],
}

_PAPER = {
    "answer": (
        "The paper is \"Cognitive-Chair: AI based advanced Brain Sensing "
        "Wheelchair for Paraplegic/Quadriplegic people\". Rudra is a co-author, "
        "with Kshitij Joshi, Abhilasha Vyas, Smit Joshi and others. It won Best "
        "Paper at AIST 2022 and is on IEEE Xplore: "
        "https://ieeexplore.ieee.org/document/10065338 [[cite:1]].\n\n"
        "**Problem:** some people cannot operate the joystick that an electric "
        "wheelchair needs [[cite:2]].\n\n"
        "**Method:** electrodes pick up EEG and EOG signals, a pipeline extracts "
        "features and decodes the intended movement, and that command drives the "
        "motor controller [[cite:2]].\n\n"
        "**Results:** the documents available here give no accuracy figures, "
        "hardware or dataset details; the paper itself is the place to check."
    ),
    "sources": [
        ("awards-and-certifications.md", "IEEE Best Paper"),
        ("projects.md", "Cognitive-Chair"),
    ],
}

_PUBLISHED = {
    "answer": (
        "Rudra co-authored one research paper: \"Cognitive-Chair: AI based "
        "advanced Brain Sensing Wheelchair for Paraplegic/Quadriplegic people\". "
        "It won Best Paper at the 4th International Conference on Artificial "
        "Intelligence and Speech Technology (AIST-2022) and is published on IEEE "
        "Xplore: https://ieeexplore.ieee.org/document/10065338 [[cite:1]].\n\n"
        "Separately, Rudra is an applicant on a published Indian patent "
        "application, 202211058943 A, titled \"Intelligent Face Recognition "
        "System using Deep Recurrent Neural Network\" [[cite:2]]."
    ),
    "sources": [
        ("awards-and-certifications.md", "IEEE Best Paper"),
        ("awards-and-certifications.md", "Intelligent Face Recognition"),
    ],
}

# Generated answers invented how the system works, tied it to the
# Cognitive-Chair paper, or implied a granted patent.
_PATENT = {
    "answer": (
        "Rudra is an applicant on one published Indian patent application; the "
        "documents do not record a grant. It is titled \"Intelligent Face "
        "Recognition System using Deep Recurrent Neural Network\", application "
        "202211058943 A. It was filed on 15 October 2022 and published in Patent "
        "Office Journal No. 42/2022, dated 21 October 2022. It is a separate "
        "work from the Cognitive-Chair paper [[cite:1]].\n\n"
        "In plain terms, the title describes a system that recognises faces "
        "using a neural network. What the application claims, and how the system "
        "works, is not stated in the documents."
    ),
    "sources": [("awards-and-certifications.md", "Intelligent Face Recognition")],
}

_PATENT_FACTS = {
    "answer": (
        "The patent application is titled \"Intelligent Face Recognition System "
        "using Deep Recurrent Neural Network\". It is Indian application "
        "202211058943 A, filed on 15 October 2022 and published in Patent Office "
        "Journal No. 42/2022, dated 21 October 2022 [[cite:1]]."
    ),
    "sources": [("awards-and-certifications.md", "Intelligent Face Recognition")],
}

_AWARDS = {
    "answer": (
        "Rudra has two awards and a scholarship.\n\n"
        "- **IEEE Best Paper Award, AIST 2022:** for the co-authored paper "
        "\"Cognitive-Chair: AI based advanced Brain Sensing Wheelchair for "
        "Paraplegic/Quadriplegic people\", at the 4th International Conference on "
        "Artificial Intelligence and Speech Technology [[cite:1]].\n"
        "- **Achiever's Award, GSFC University:** for the 2021-22 academic year "
        "of the B.Tech in Computer Science and Engineering, conferred on 26 "
        "January 2023 [[cite:2]].\n"
        "- **UOW Postgraduate Academic Excellence Scholarship (2023):** a 30% "
        "tuition fee waiver, awarded for academic excellence on entry to the "
        "Master of Computer Science [[cite:3]]."
    ),
    "sources": [
        ("awards-and-certifications.md", "IEEE Best Paper"),
        ("awards-and-certifications.md", "Achiever"),
        ("awards-and-certifications.md", "UOW Postgraduate"),
    ],
}

_SKILLS = {
    "answer": (
        "Rudra's CV lists these skills:\n\n"
        "- **Programming:** Python, SQL, JavaScript, TypeScript [[cite:1]], and "
        "Java with Spring Boot from an Android internship [[cite:2]].\n"
        "- **AI / ML:** RAG, hybrid retrieval, embeddings, prompt engineering, "
        "multi-agent orchestration, LLM evaluation, guardrails, scikit-learn and "
        "PyTorch [[cite:1]].\n"
        "- **Frameworks:** FastAPI, Express.js, Next.js, React, Node.js "
        "[[cite:1]].\n"
        "- **LLM providers:** Groq, Together AI, Anthropic Claude, OpenAI API "
        "[[cite:1]].\n"
        "- **Cloud and tooling:** AWS EC2, Docker, Git, GitHub Actions, pytest, "
        "Playwright [[cite:1]].\n"
        "- **Learning now:** Azure AI Services and Kubernetes [[cite:3]].\n\n"
        "His LinkedIn profile adds TensorFlow, Hugging Face Transformers and "
        "MySQL [[cite:4]]."
    ),
    "sources": [
        ("Rudra_CV.pdf", "TECHNICAL SKILLS"),
        ("Rudra_CV.pdf", "EXPERIENCE"),
        ("Rudra_CV.pdf", "TECHNICAL SKILLS", "Currently learning"),
        ("linkedin-profile.md", "Skills on LinkedIn: AI"),
    ],
}

_ROLES = {
    "answer": (
        "Rudra is seeking a first commercial role in AI/ML or software "
        "engineering [[cite:1]]. On LinkedIn he is open to AI Engineer, ML "
        "Engineer, GenAI Engineer, LLM Engineer and Applied AI roles, with full "
        "Australian work rights [[cite:2]]. He is based in Sydney and open to "
        "relocation [[cite:3]].\n\n"
        "What supports that fit:\n\n"
        "- **Retrieval and LLM systems:** PersonaQuery, built and deployed on "
        "Google Cloud Run [[cite:4]].\n"
        "- **LLM pipelines:** JobPilot, a 6-stage job-application pipeline that "
        "uses Claude models [[cite:5]].\n"
        "- **ML foundations:** a Master of Computer Science majoring in Machine "
        "Learning and Big Data [[cite:6]]."
    ),
    "sources": [
        ("Rudra_CV.pdf", "SUMMARY"),
        ("linkedin-profile.md", "About"),
        ("Rudra_CV.pdf", "RUDRA JOSHI", "open to relocation"),
        ("projects.md", "PersonaQuery", "Google Cloud"),
        ("Rudra_CV.pdf", "KEYPROJECTS", "6-stage"),
        ("education.md", "Master of Computer Science"),
    ],
}

# The CV lists the number as available on request; it is never indexed.
_PHONE = {
    "answer": (
        "Rudra's CV lists his phone number as \"available on request\" "
        "[[cite:1]]. The way to contact him is by email, at "
        "rudrajoshi.cs@gmail.com [[cite:1]], or through the contact form on "
        "https://rudrajoshi.dev [[cite:2]]."
    ),
    "sources": [
        ("Rudra_CV.pdf", "RUDRA JOSHI", "available on request"),
        ("projects.md", "Personal portfolio site"),
    ],
}

# The form is named because the site strips email addresses from answers.
_CONTACT = {
    "answer": (
        "Rudra can be reached by email or through the contact form on "
        "https://rudrajoshi.dev [[cite:1,2]].\n\n"
        "- **Email:** rudrajoshi.cs@gmail.com [[cite:1]]\n"
        "- **LinkedIn:** linkedin.com/in/rudrajoshi-ai [[cite:1]]\n"
        "- **GitHub:** github.com/RudraJoshi25 [[cite:1]]\n"
        "- **Phone:** available on request [[cite:1]]"
    ),
    "sources": [
        ("Rudra_CV.pdf", "RUDRA JOSHI", "available on request"),
        ("projects.md", "Personal portfolio site"),
    ],
}

FAQ_OVERRIDES = {
    # Who he is, in general.
    "Who is Rudra Joshi?": _WHO,
    "Summarise Rudra's professional profile.": _SUMMARY,
    "Summarise his experience for a recruiter.": _SUMMARY,
    # Facts only: an earlier generated version pitched him for "Senior" roles.
    "Why should we hire Rudra?": {
        "answer": (
            "Rudra builds AI systems with evaluation and guardrails, and has a "
            "Master of Computer Science and full Australian work rights. He is "
            "seeking his first commercial AI/ML or software engineering role "
            "[[cite:1]].\n\n"
            "- **Builds and deploys:** PersonaQuery is a retrieval-augmented "
            "assistant with inline citations, running on Google Cloud Run "
            "[[cite:2]].\n"
            "- **Measures the work:** it has a golden set, and CI fails the build "
            "if retrieval quality drops [[cite:3]].\n"
            "- **Works across the stack:** a Next.js and Express.js app, "
            "HealthEcho [[cite:4]], and an Android app with a Spring Boot API and "
            "MySQL [[cite:5]].\n"
            "- **Research:** co-author of a paper that won Best Paper at AIST "
            "2022 [[cite:6]].\n"
            "- **Study:** a scholarship at the University of Wollongong, with a "
            "major in Machine Learning and Big Data [[cite:7]]."
        ),
        "sources": [
            ("Rudra_CV.pdf", "SUMMARY"),
            ("projects.md", "PersonaQuery", "Google Cloud"),
            ("projects.md", "PersonaQuery engineering"),
            ("projects.md", "HealthEcho"),
            ("linkedin-profile.md", "Android Developer"),
            ("awards-and-certifications.md", "IEEE Best Paper"),
            ("education.md", "Master of Computer Science"),
        ],
    },
    "What are his standout achievements?": {
        "answer": (
            "- **IEEE Best Paper Award, AIST 2022:** for the co-authored "
            "Cognitive-Chair paper, on a brain-sensing wheelchair, published on "
            "IEEE Xplore [[cite:1]].\n"
            "- **Published Indian patent application 202211058943 A:** "
            "\"Intelligent Face Recognition System using Deep Recurrent Neural "
            "Network\", filed on 15 October 2022 [[cite:2]].\n"
            "- **UOW Postgraduate Academic Excellence Scholarship (2023):** a 30% "
            "tuition fee waiver for the Master of Computer Science [[cite:3]].\n"
            "- **Achiever's Award, GSFC University:** for the 2021-22 academic "
            "year of the B.Tech [[cite:4]].\n"
            "- **PersonaQuery:** a retrieval-augmented assistant with inline "
            "citations, built and deployed on Google Cloud Run [[cite:5]]."
        ),
        "sources": [
            ("awards-and-certifications.md", "IEEE Best Paper"),
            ("awards-and-certifications.md", "Intelligent Face Recognition"),
            ("awards-and-certifications.md", "UOW Postgraduate"),
            ("awards-and-certifications.md", "Achiever"),
            ("projects.md", "PersonaQuery", "Google Cloud"),
        ],
    },
    "What are Rudra's interests?": {
        "answer": (
            "Rudra's interests outside work are guitar, basketball (state level), "
            "drawing, travelling, self-development and gaming [[cite:1]]. At GSFC "
            "University he was also a guitarist in the university band, "
            "Diversity Band [[cite:2]]."
        ),
        "sources": [
            ("linkedin-profile.md", "Interests"),
            ("linkedin-profile.md", "University activities"),
        ],
    },
    # Contact, place, work rights, roles.
    "How can I contact Rudra?": _CONTACT,
    "What are his contact details?": _CONTACT,
    "What is Rudra's phone number?": _PHONE,
    "What is his phone number?": _PHONE,
    "What is Rudra's email?": {
        "answer": (
            "Rudra's email is rudrajoshi.cs@gmail.com [[cite:1]]. The contact form "
            "on https://rudrajoshi.dev also reaches him [[cite:2]]."
        ),
        "sources": [
            ("Rudra_CV.pdf", "RUDRA JOSHI", "available on request"),
            ("projects.md", "Personal portfolio site"),
        ],
    },
    "Where is Rudra based?": {
        "answer": (
            "Rudra is based in Sydney, New South Wales, Australia [[cite:1]], and "
            "is open to relocation [[cite:2]]."
        ),
        "sources": [
            ("linkedin-profile.md", "Rudra Joshi on LinkedIn"),
            ("Rudra_CV.pdf", "RUDRA JOSHI", "open to relocation"),
        ],
    },
    "Is Rudra authorised to work in Australia?": {
        "answer": (
            "Yes. Rudra has full Australian work rights, stated on both his CV and "
            "his LinkedIn profile [[cite:1,2]]."
        ),
        "sources": [
            ("Rudra_CV.pdf", "SUMMARY"),
            ("linkedin-profile.md", "About"),
        ],
    },
    "What kind of roles is Rudra looking for?": _ROLES,
    "What roles is he the best fit for?": _ROLES,
    # Education and work.
    "What is Rudra's educational background?": _EDUCATION,
    "What did Rudra study?": _EDUCATION,
    "What work experience does Rudra have?": _EXPERIENCE,
    "What internships has Rudra done?": _INTERNSHIPS,
    # The generated answer said he was "building and maintaining" the old site.
    "What is he working on right now?": {
        "answer": (
            "Rudra works as an independent AI engineer, on PersonaQuery, "
            "HealthEcho and evaluation frameworks for LLM outputs [[cite:1]]. The "
            "newest work in his documents:\n\n"
            "- **LLMRouter:** a gateway that picks a cheap or a strong model. "
            "The first version dates from November 2026 and has not been "
            "load-tested yet [[cite:2]].\n"
            "- **Portfolio site:** version 3 went live in December 2026 "
            "[[cite:3]].\n"
            "- **Learning:** Azure AI Services and Kubernetes [[cite:4]].\n\n"
            "He is also actively looking for AI, GenAI and LLM Engineer roles in "
            "Sydney [[cite:5]]."
        ),
        "sources": [
            ("linkedin-profile.md", "Independent AI Engineer"),
            ("projects.md", "LLMRouter status"),
            ("projects.md", "Personal portfolio site"),
            ("Rudra_CV.pdf", "TECHNICAL SKILLS", "Currently learning"),
            ("linkedin-profile.md", "About"),
        ],
    },
    # Skills.
    "What are Rudra's technical skills?": _SKILLS,
    "What programming languages does Rudra know?": {
        "answer": (
            "Rudra's CV lists Python, SQL, JavaScript and TypeScript [[cite:1]]. "
            "He also used Java with Spring Boot and MySQL at TSPL [[cite:2]], "
            "and Java is among his LinkedIn skills [[cite:3]]. His B.Tech "
            "included a course in Object Oriented Programming with C++ "
            "[[cite:4]].\n\n"
            "In his projects, Python runs PersonaQuery's FastAPI backend "
            "[[cite:5]], and TypeScript is used in HealthEcho's frontend "
            "[[cite:6]]."
        ),
        "sources": [
            ("Rudra_CV.pdf", "TECHNICAL SKILLS"),
            ("Rudra_CV.pdf", "EXPERIENCE"),
            ("linkedin-profile.md", "Skills on LinkedIn: AI"),
            ("education.md", "Subjects studied in Rudra's B.Tech"),
            ("projects.md", "PersonaQuery", "Google Cloud"),
            ("projects.md", "HealthEcho"),
        ],
    },
    "Which AI/ML frameworks has Rudra used?": {
        "answer": (
            "Rudra's CV lists PyTorch and scikit-learn [[cite:1]], and his "
            "LinkedIn skills add TensorFlow and Hugging Face Transformers "
            "[[cite:2]].\n\n"
            "In his projects, PersonaQuery uses FastEmbed on ONNX Runtime for "
            "embeddings, with custom retrieval code instead of a RAG framework "
            "[[cite:3]]. The deep reinforcement learning study uses OpenAI Gym "
            "and MuJoCo [[cite:4]], and JobPilot uses the Anthropic SDK "
            "[[cite:5]]."
        ),
        "sources": [
            ("Rudra_CV.pdf", "TECHNICAL SKILLS"),
            ("linkedin-profile.md", "Skills on LinkedIn: AI"),
            ("projects.md", "PersonaQuery retrieval"),
            ("projects.md", "Deep Reinforcement Learning"),
            ("projects.md", "JobPilot models"),
        ],
    },
    "What is Rudra's experience with Python?": {
        "answer": (
            "Python is the first language on Rudra's CV [[cite:1]] and the main "
            "one in his AI projects:\n\n"
            "- **PersonaQuery:** a FastAPI backend on Google Cloud Run "
            "[[cite:2]], with custom code for retrieval, fusion and chunking "
            "[[cite:3]].\n"
            "- **JobPilot:** Python with the Anthropic SDK, Playwright, Pydantic "
            "and Tenacity [[cite:4]].\n"
            "- **Deep reinforcement learning study:** Python 3.7+ with OpenAI Gym "
            "and MuJoCo [[cite:5]].\n\n"
            "His B.Tech also included a Python Programming course [[cite:6]]."
        ),
        "sources": [
            ("Rudra_CV.pdf", "TECHNICAL SKILLS"),
            ("projects.md", "PersonaQuery", "Google Cloud"),
            ("projects.md", "PersonaQuery retrieval"),
            ("projects.md", "JobPilot models"),
            ("projects.md", "Deep Reinforcement Learning"),
            ("education.md", "Subjects studied in Rudra's B.Tech"),
        ],
    },
    "Does Rudra have experience with RAG or LLMs?": {
        "answer": (
            "Yes, through his own projects.\n\n"
            "- **RAG:** he built and deployed PersonaQuery, which answers "
            "questions from his documents with citations [[cite:1]]. It combines "
            "dense embeddings, BM25, Reciprocal Rank Fusion and ColBERT "
            "reranking in custom code [[cite:2]].\n"
            "- **Evaluation:** a golden set measures its retrieval, answers and "
            "citations, and CI fails the build if retrieval drops [[cite:3]].\n"
            "- **LLM pipelines:** JobPilot scores jobs with Claude Haiku and "
            "writes cover letters with Claude Opus [[cite:4]].\n"
            "- **Model routing:** LLMRouter picks a cheap or a strong model for "
            "each prompt [[cite:5]].\n\n"
            "His CV lists Groq, Together AI, Anthropic Claude and the OpenAI API "
            "as providers [[cite:6]]."
        ),
        "sources": [
            ("projects.md", "PersonaQuery", "Google Cloud"),
            ("projects.md", "PersonaQuery retrieval"),
            ("projects.md", "PersonaQuery engineering"),
            ("Rudra_CV.pdf", "KEYPROJECTS", "6-stage"),
            ("projects.md", "LLMRouter", "Go gateway"),
            ("Rudra_CV.pdf", "TECHNICAL SKILLS"),
        ],
    },
    "Does Rudra have cloud or DevOps experience?": {
        "answer": (
            "Yes, mainly from deploying his own projects.\n\n"
            "- **Google Cloud Run:** hosts PersonaQuery's backend [[cite:1]].\n"
            "- **CI:** on every push, PersonaQuery's pipeline runs ruff, the full "
            "pytest suite and a retrieval gate [[cite:2]].\n"
            "- **EC2:** a React, FastAPI and MongoDB dashboard for his "
            "job-application agent deploys there through GitHub Actions "
            "[[cite:3]].\n"
            "- **Cloudflare:** a Worker serves his portfolio site [[cite:4]].\n\n"
            "His CV also lists AWS EC2 and Docker [[cite:5]], with Kubernetes and "
            "Azure AI Services as current learning [[cite:6]]. His Tntra "
            "internship included cloud and security training [[cite:7]]."
        ),
        "sources": [
            ("projects.md", "PersonaQuery", "Google Cloud"),
            ("projects.md", "PersonaQuery engineering"),
            ("Rudra_CV.pdf", "KEYPROJECTS", "deploying to EC2"),
            ("projects.md", "Personal portfolio site"),
            ("Rudra_CV.pdf", "TECHNICAL SKILLS"),
            ("Rudra_CV.pdf", "TECHNICAL SKILLS", "Currently learning"),
            ("Rudra_CV.pdf", "EXPERIENCE"),
        ],
    },
    "Which stack is he strongest in?": {
        "answer": (
            "The documents don't rank his skills, so this is what his projects "
            "use.\n\n"
            "- **Python backends:** PersonaQuery runs a FastAPI backend on Google "
            "Cloud Run [[cite:1]], and its retrieval, fusion and chunking are "
            "custom code [[cite:2]].\n"
            "- **LLM agents:** JobPilot is built with Python, the Anthropic SDK, "
            "Playwright, Pydantic and Tenacity [[cite:3]].\n"
            "- **TypeScript and React:** his portfolio site uses React 19, "
            "TypeScript, Vite and three.js [[cite:4]]. HealthEcho pairs a Next.js "
            "15 frontend with an Express.js backend [[cite:5]]."
        ),
        "sources": [
            ("projects.md", "PersonaQuery", "Google Cloud"),
            ("projects.md", "PersonaQuery retrieval"),
            ("projects.md", "JobPilot models"),
            ("projects.md", "Personal portfolio site"),
            ("projects.md", "HealthEcho"),
        ],
    },
    # Facts only, no comparison: a generated version measured him against "a
    # typical first-year graduate".
    "How deep is his ML experience, really?": {
        "answer": (
            "It comes from study, research and personal projects, not yet from a "
            "commercial role: he is seeking his first [[cite:1]].\n\n"
            "- **Study:** a Master of Computer Science majoring in Machine "
            "Learning and Big Data [[cite:2]].\n"
            "- **Research:** co-author of the Cognitive-Chair paper on a "
            "wheelchair controlled through EEG and EOG signals, Best Paper at "
            "AIST 2022 [[cite:3]].\n"
            "- **Reinforcement learning:** a study of DDPG, TD3, SAC and PPO "
            "across random seeds [[cite:4]]. The documents do not state its "
            "results.\n"
            "- **Retrieval:** PersonaQuery combines dense embeddings, BM25 and "
            "ColBERT reranking in custom code [[cite:5]], measured on a golden "
            "set [[cite:6]]."
        ),
        "sources": [
            ("Rudra_CV.pdf", "SUMMARY"),
            ("education.md", "Master of Computer Science"),
            ("projects.md", "Cognitive-Chair"),
            ("projects.md", "Deep Reinforcement Learning"),
            ("projects.md", "PersonaQuery retrieval"),
            ("projects.md", "PersonaQuery engineering"),
        ],
    },
    # Projects.
    "What projects has Rudra built?": _PROJECTS,
    "Tell me about PersonaQuery.": _PERSONAQUERY,
    "Tell me about LLMRouter.": _LLMROUTER,
    "Tell me about JobPilot.": _JOBPILOT,
    "Tell me about HealthEcho.": _HEALTHECHO,
    "Which LLM does this chatbot use?": _LLM,
    "How does PersonaQuery's RAG pipeline work under the hood?": _PIPELINE,
    "Has he shipped anything to production?": {
        "answer": (
            "Yes, at portfolio scale. His CV describes AI systems \"deployed live "
            "at portfolio scale\", and he is seeking his first commercial role "
            "[[cite:1]].\n\n"
            "- **PersonaQuery:** this assistant, running on Google Cloud Run and "
            "powering \"Ask my AI\" on https://rudrajoshi.dev [[cite:2]].\n"
            "- **HealthEcho:** a full-stack symptom chatbot, live at "
            "https://healthecho.vercel.app/ [[cite:3]].\n"
            "- **His portfolio site:** version 3, served by a Cloudflare Worker "
            "[[cite:4]].\n\n"
            "At Tntra he also \"built and shipped web app modules in an industry "
            "workflow\" as an intern [[cite:5]]."
        ),
        "sources": [
            ("Rudra_CV.pdf", "SUMMARY"),
            ("projects.md", "PersonaQuery", "Google Cloud"),
            ("projects.md", "HealthEcho"),
            ("projects.md", "Personal portfolio site"),
            ("Rudra_CV.pdf", "EXPERIENCE"),
        ],
    },
    # Never rank by inference: the generated version picked one itself.
    "Which project was the hardest, and why?": {
        "answer": (
            "The documents don't say which project Rudra found hardest. They do "
            "record a bug he diagnosed and fixed in PersonaQuery, where an "
            "imbalance of passages surfaced the wrong person's contact details "
            "[[cite:1,2]]. One research paper had filled 69 of the 84 passages, so "
            "questions about him brought back the paper and its co-authors' "
            "details. The fix was a chunk size for each document type and a cap "
            "on how many passages one source can supply [[cite:2]]."
        ),
        "sources": [
            ("Rudra_CV.pdf", "KEYPROJECTS", "wrong-entity"),
            ("projects.md", "PersonaQuery engineering"),
        ],
    },
    "Tell me about HealthEcho — what was the hardest part to build?": {
        "answer": (
            "The documents don't say what was hardest about HealthEcho. What they "
            "describe is a full-stack symptom chatbot: a Next.js 15 frontend posts "
            "the visitor's text to an Express.js backend, which calls Together "
            "AI's Mixtral-8x7B model and returns brief advice [[cite:1]]."
        ),
        "sources": [("projects.md", "HealthEcho")],
    },
    "What did the PPO vs SAC vs TD3 comparison actually find?": {
        "answer": (
            "The findings are not stated in the documents. They describe the "
            "design: DDPG, TD3, SAC and PPO compared in continuous action spaces, "
            "organised as six research questions and judged on reward "
            "convergence, training stability and sample efficiency across random "
            "seeds. The code is at "
            "https://github.com/RudraJoshi25/Deep-Reinforcement-Learning "
            "[[cite:1]]."
        ),
        "sources": [("projects.md", "Deep Reinforcement Learning")],
    },
    # Research, patent, awards.
    "What is the Cognitive-Chair project?": _CHAIR,
    "What is the Cognitive-Chair project about?": _CHAIR,
    "Walk me through the research paper.": _PAPER,
    "Has Rudra published any research?": _PUBLISHED,
    "What are the main brainwave frequencies mentioned?": {
        "answer": (
            "The Cognitive-Chair paper works with the five standard EEG bands: "
            "Gamma, Beta, Alpha, Theta and Delta [[cite:1]]."
        ),
        "sources": [("projects.md", "Cognitive-Chair")],
    },
    "What is a Brain-Computer Interface according to the paper?": {
        "answer": (
            "The documents don't quote a definition from the paper. They describe "
            "the brain-computer interface (BCI) by what it does in "
            "Cognitive-Chair: electrodes pick up brainwave activity, a pipeline "
            "extracts features and decodes the intended movement, and that "
            "command drives the wheelchair's motor controller. The pattern is "
            "sense, decode, act [[cite:1]]."
        ),
        "sources": [("projects.md", "Cognitive-Chair")],
    },
    "Does Rudra have any patents?": _PATENT,
    "Explain the patent in plain English.": _PATENT,
    "What is the title of the patent?": _PATENT_FACTS,
    "What is the patent application number?": _PATENT_FACTS,
    "What is the patent journal number?": _PATENT_FACTS,
    "What neural network architectures does the patent describe?": {
        "answer": (
            "The title names one, a deep recurrent neural network: \"Intelligent "
            "Face Recognition System using Deep Recurrent Neural Network\" "
            "[[cite:1]]. The documents give no layer details or other "
            "architectures."
        ),
        "sources": [("awards-and-certifications.md", "Intelligent Face Recognition")],
    },
    "What awards has Rudra won?": _AWARDS,
    "What awards or patents does Rudra have?": {
        "answer": (
            _AWARDS["answer"].replace("two awards and a scholarship",
                                      "two awards, a scholarship and a published patent application")
            + "\n- **Patent application 202211058943 A (India):** \"Intelligent Face "
            "Recognition System using Deep Recurrent Neural Network\", filed on 15 "
            "October 2022 and published [[cite:4]]."
        ),
        "sources": [*_AWARDS["sources"],
                    ("awards-and-certifications.md", "Intelligent Face Recognition")],
    },
    # Wordings sent by rudrajoshi.dev, so a click is instant. Suggested
    # questions: PREPARED in its src/chat/cards.ts ("Ask it live"). They say
    # "you" and mean Rudra, which the live prompt reads as the bot.
    "What have you published?": _PUBLISHED,
    "What have you built beyond AI?": {
        "answer": (
            "Beyond AI, Rudra has built:\n\n"
            "- **An Android app** at Technoride Solution, end-to-end, with a "
            "Spring Boot REST API backend, a MySQL database and filterable charts "
            "[[cite:1]].\n"
            "- **Web app modules** as an intern at Tntra, in Vadodara, India "
            "[[cite:2]].\n"
            "- **His portfolio site**, https://rudrajoshi.dev, with React 19, "
            "TypeScript, Vite and three.js, served by a Cloudflare Worker that "
            "also handles the contact form [[cite:3]]."
        ),
        "sources": [
            ("linkedin-profile.md", "Android Developer"),
            ("Rudra_CV.pdf", "EXPERIENCE"),
            ("projects.md", "Personal portfolio site"),
        ],
    },
    "How does PersonaQuery find an answer?": _PIPELINE,
    "Where have you studied and worked?": {
        "answer": (
            "Rudra studied in Australia and India, and has worked as an "
            "independent AI engineer since July 2023 [[cite:1,2,3]].\n\n"
            "**Studied:**\n\n"
            "- University of Wollongong: Master of Computer Science, awarded in "
            "2025 [[cite:1]]\n"
            "- GSFC University, Vadodara: Bachelor of Technology in Computer "
            "Science and Engineering, 2019 to 2023 [[cite:2]]\n\n"
            "**Worked:**\n\n"
            "- Independent AI Engineer, Jul 2023 to present [[cite:3]]\n"
            "- Technoride Solution (TSPL), Vadodara: Android development, from "
            "Jan 2023 [[cite:4]]\n"
            "- Tntra, Vadodara: engineering intern, between Jun and Dec 2022 "
            "[[cite:5]]"
        ),
        "sources": [
            ("education.md", "Master of Computer Science"),
            ("education.md", "Bachelor of Technology"),
            ("linkedin-profile.md", "Independent AI Engineer"),
            ("linkedin-profile.md", "Android Developer"),
            ("Rudra_CV.pdf", "EXPERIENCE"),
        ],
    },
    # Project pages: "Ask my AI about this" in src/sections/Dossier.tsx.
    "What is PersonaQuery, and how does it work?": _PERSONAQUERY,
    "What is LLMRouter, and how does it work?": _LLMROUTER,
    "What is Cognitive Chair, and how does it work?": _CHAIR,
    "What is JobPilot, and how does it work?": _JOBPILOT,
    "What is HealthEcho, and how does it work?": _HEALTHECHO,
    "What is Deep RL study, and how does it work?": {
        "answer": (
            "It is Rudra's comparative analysis of four deep reinforcement "
            "learning algorithms, DDPG, TD3, SAC and PPO, in continuous action "
            "spaces. It uses Python with OpenAI Gym and MuJoCo environments "
            "[[cite:1]].\n\n"
            "The study is organised as six research questions, with a separate "
            "analysis for each algorithm. It compares reward convergence, "
            "training stability and sample efficiency across random seeds "
            "instead of headline final scores [[cite:1]].\n\n"
            "The documents do not state which algorithm did best."
        ),
        "sources": [("projects.md", "Deep Reinforcement Learning")],
    },
}


# Extra wordings for an existing entry: same answer and sources, new
# embedding, no model call. Short visitor phrasings ("what are his skills")
# otherwise miss the threshold or land on the wrong entry. Only add one
# whose nearest OTHER-topic entry stays well below FAQ_MIN_SIMILARITY;
# tests/test_faq_visitor.py checks the paraphrases.
FAQ_ALIASES = {
    "Who is Rudra?": "Who is Rudra Joshi?",
    "Who is RJ?": "Who is Rudra Joshi?",
    "Who is he?": "Who is Rudra Joshi?",
    "Tell me about Rudra.": "Who is Rudra Joshi?",
    "Tell me about Rudra Joshi.": "Who is Rudra Joshi?",
    "Who is Rudra, in one paragraph?": "Who is Rudra Joshi?",
    "What does Rudra do?": "Who is Rudra Joshi?",
    "Where does Rudra live?": "Where is Rudra based?",
    "Which city is he in?": "Where is Rudra based?",
    "What are his skills?": "What are Rudra's technical skills?",
    "What tech does he know?": "What are Rudra's technical skills?",
    "What did he study?": "What is Rudra's educational background?",
    "What degree does he have?": "What is Rudra's educational background?",
    "What projects has he worked on?": "What projects has Rudra built?",
    "Where has he worked?": "What work experience does Rudra have?",
    "What are his hobbies?": "What are Rudra's interests?",
    "What does he do outside work?": "What are Rudra's interests?",
    "Explain the Cognitive Chair project and how the EEG/EOG control works.":
        "What is the Cognitive-Chair project?",
    "Summarise the Cognitive Chair research paper — methodology and results.":
        "Walk me through the research paper.",
    "Explain the patent application in plain English — what does it claim?":
        "Explain the patent in plain English.",
}


def _with_aliases(entries: list[dict], embedder) -> list[dict]:
    """Rebuild every alias from its target's CURRENT entry, so a target
    regenerated by --only never leaves a stale copy behind."""
    by_q = {e["question"]: e for e in entries if e["question"] not in FAQ_ALIASES}
    out = list(by_q.values())
    for alias, target in FAQ_ALIASES.items():
        src = by_q.get(target)
        if src is None:
            print(f"  alias skipped (no {target!r} entry): {alias}")
            continue
        out.append({"question": alias, "answer": src["answer"], "sources": src["sources"],
                    "embedding": _embed(embedder, alias)})
    return out


def _load_eval_questions() -> list[str]:
    if not QA_PATH.exists():
        return []
    out = []
    with open(QA_PATH, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            try:
                q = json.loads(s)["question"]
            except Exception:
                continue
            if not _FIRST_PERSON.search(q):
                out.append(q)
    return out


def _resolve_sources(refs: list[tuple[str, ...]]) -> list[dict]:
    # (file_name, section prefix[, text the chunk must contain]): long
    # sections split into several chunks, so a fact can pin the right one.
    chunks = [json.loads(line) for line in CHUNKS_PATH.read_text(encoding="utf-8").splitlines()]
    out = []
    for i, (file_name, prefix, *needles) in enumerate(refs, 1):
        c = next((c for c in chunks
                  if c["metadata"].get("file_name") == file_name
                  and (c["metadata"].get("section") or "").startswith(prefix)
                  and all(n in c["text"] for n in needles)), None)
        if c is None:
            raise SystemExit(f"FAQ_OVERRIDES: no chunk {file_name} / {prefix!r}; re-check after ingest")
        out.append({"id": i, "file_name": file_name, "page_label": "n/a",
                    "section": c["metadata"]["section"], "relevance": 1.0,
                    "channel": "override", "snippet": c["text"][:300]})
    return out


def _embed(embedder, q: str) -> list[float]:
    vec = np.array(embedder.embed_query(q), dtype="float32")
    return (vec / (np.linalg.norm(vec) + 1e-12)).tolist()


def _build_entry(q: str, embedder, label: str) -> dict | None:
    """One FAQ entry: the override if there is one, else a generated answer."""
    if q in FAQ_OVERRIDES:
        o = FAQ_OVERRIDES[q]
        print(f"  {label} override: {q}")
        return {"question": q, "answer": o["answer"],
                "sources": _resolve_sources(o["sources"]), "embedding": _embed(embedder, q)}

    for attempt in range(1, MAX_ATTEMPTS + 1):
        # use_faq=False: never read the cache we're in the middle of
        # rebuilding, or we'd just re-cache yesterday's answers.
        res = run_rag(q, mode="chat", use_faq=False)
        text = res.get("answer", "")
        # run_rag never raises; it degrades. Detect degraded output rather
        # than caching an apology or an extractive stopgap as if it were
        # a real answer.
        degraded = (
            "temporarily unavailable" in text.lower()
            or "having trouble generating" in text.lower()
            or not text.strip()
        )
        if not degraded:
            print(f"  {label} ok: {q}")
            return {"question": q, "answer": res["answer"],
                    "sources": res.get("sources", []), "embedding": _embed(embedder, q)}
        wait = 20 * attempt
        print(f"  {label} degraded (attempt {attempt}); waiting {wait}s")
        time.sleep(wait)
    print(f"  {label} FAILED: {q}")
    return None


def _write(entries: list[dict]) -> None:
    Path(STORAGE_DIR).mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump({
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "embed_model": DEFAULT_EMBED_MODEL,
            "index_sha": index_sha(),
            "entries": entries,
        }, f, ensure_ascii=False)


def _only(questions: list[str]) -> int:
    """Regenerate just these entries and merge them into the existing cache."""
    if not OUT_PATH.exists():
        print(f"{OUT_PATH} not found; run a full build first.")
        return 1
    data = json.loads(OUT_PATH.read_text(encoding="utf-8"))
    if data.get("index_sha") != index_sha():
        # The merged file is stamped with the CURRENT index, so the entries
        # left alone are trusted against it too. Fine when the re-ingest
        # didn't touch what they say; otherwise --only those as well.
        print("WARNING: cache was built for a different index; untouched "
              "entries are kept as-is and re-stamped.")
    embedder = get_embedder()
    entries, merged = data.get("entries", []), 0
    for i, q in enumerate(questions, 1):
        if i > 1 and q not in FAQ_OVERRIDES:
            time.sleep(PACE_S)
        entry = _build_entry(q, embedder, f"[{i}/{len(questions)}]")
        if entry is None:
            break  # still write what succeeded: each entry cost real quota
        keep = [e for e in entries if e["question"].strip().lower() != q.lower()]
        entries, merged = keep + [entry], merged + 1
    entries = _with_aliases(entries, embedder)
    _write(entries)
    print(f"\nMerged {merged}/{len(questions)} -> {OUT_PATH} ({len(entries)} total)")
    return 0 if merged == len(questions) else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", action="append", metavar="QUESTION",
                    help="regenerate just this question (repeatable) and merge it in")
    args = ap.parse_args(argv)
    if args.only:
        return _only([q.strip() for q in args.only if q.strip()])

    questions = _load_eval_questions() + FAQ_EXTRA + list(FAQ_OVERRIDES)
    # De-dupe case-insensitively, preserving order.
    seen, ordered = set(), []
    for q in questions:
        k = q.strip().lower()
        if k and k not in seen:
            seen.add(k)
            ordered.append(q.strip())

    print(f"Precomputing {len(ordered)} FAQ answers (pace={PACE_S}s)\n")

    embedder = get_embedder()
    entries, failed = [], []

    for i, q in enumerate(ordered, 1):
        if i > 1 and q not in FAQ_OVERRIDES:
            time.sleep(PACE_S)
        entry = _build_entry(q, embedder, f"[{i}/{len(ordered)}]")
        if entry is None:
            failed.append(q)
        else:
            entries.append(entry)

    entries = _with_aliases(entries, embedder)
    _write(entries)

    print(f"\nWrote {len(entries)} entries -> {OUT_PATH}")
    if failed:
        print(f"{len(failed)} question(s) could not be generated "
              f"(providers exhausted). Re-run later to fill them in:")
        for q in failed:
            print(f"  - {q}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
