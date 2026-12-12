"""Seed data — Distinct Easy, Medium, and Hard Question Banks with Rubrics for AI Placement Assessment.

Run via: python -m app.seed.questions
"""
from __future__ import annotations

from app.database import get_session_local
from app.models.core import CriterionType, Question, QuestionCategory, Rubric

# ─────────────────────────────────────────────────────────────────────────────
# Question Dataset Definitions
# ─────────────────────────────────────────────────────────────────────────────

DATASET = [
    # =========================================================================
    # CANDIDATE INTRODUCTION (Reserved ID 1 - Common to all tracks)
    # =========================================================================
    {
        "question_text": "Tell me about yourself.",
        "category": QuestionCategory.HR,
        "domain": "introduction",
        "difficulty": "easy",
        "rubrics": [
            {
                "criterion_name": "relevance",
                "criterion_type": CriterionType.RELEVANCE,
                "weight": 0.4,
                "expected_concepts": ["education", "skills", "experience", "career goals"],
                "star_component": False,
                "scoring_guide": "1.0: Covers education, skills, relevant projects, and career aspirations. 0.5: Covers 2-3 aspects. 0.0: Irrelevant or vague.",
            },
            {
                "criterion_name": "completeness",
                "criterion_type": CriterionType.COMPLETENESS,
                "weight": 0.3,
                "expected_concepts": ["past", "present", "future"],
                "star_component": False,
                "scoring_guide": "1.0: Structured chronological narrative (past -> present -> future). 0.5: Lacks one dimension. 0.0: Unstructured.",
            },
            {
                "criterion_name": "concept_coverage",
                "criterion_type": CriterionType.CONCEPT_COVERAGE,
                "weight": 0.3,
                "expected_concepts": ["technical strengths", "problem solving", "enthusiasm"],
                "star_component": False,
                "scoring_guide": "1.0: Highlights technical strengths and genuine passion. 0.5: Generic response.",
            },
        ],
        "followups": [
            {
                "question_text": "Follow-up: What specific academic or open-source software project are you most proud of, and what was your exact individual contribution?",
                "category": QuestionCategory.HR,
                "domain": "project highlights",
                "difficulty": "easy",
                "rubrics": [
                    {
                        "criterion_name": "individual_ownership",
                        "criterion_type": CriterionType.RELEVANCE,
                        "weight": 0.5,
                        "expected_concepts": ["individual contribution", "tech stack", "features built"],
                        "star_component": True,
                        "scoring_guide": "1.0: Clearly delineates candidate's own code from group efforts.",
                    },
                    {
                        "criterion_name": "technical_impact",
                        "criterion_type": CriterionType.COMPLETENESS,
                        "weight": 0.5,
                        "expected_concepts": ["problem solved", "architecture", "results achieved"],
                        "star_component": False,
                        "scoring_guide": "1.0: Explains concrete problem and measurable outcome.",
                    },
                ],
            },
            {
                "question_text": "Follow-up: What was the biggest technical roadblock or unexpected bug you encountered in that project, and how did you resolve it?",
                "category": QuestionCategory.HR,
                "domain": "problem solving",
                "difficulty": "easy",
                "rubrics": [
                    {
                        "criterion_name": "debugging_methodology",
                        "criterion_type": CriterionType.CORRECTNESS,
                        "weight": 0.6,
                        "expected_concepts": ["root cause analysis", "debugging tools", "fix implementation"],
                        "star_component": True,
                        "scoring_guide": "1.0: Systematic debugging steps rather than random trial and error.",
                    },
                    {
                        "criterion_name": "reflection_learning",
                        "criterion_type": CriterionType.COMPLETENESS,
                        "weight": 0.4,
                        "expected_concepts": ["lesson learned", "code improvement"],
                        "star_component": False,
                        "scoring_guide": "1.0: Articulates lessons learned to prevent future recurrence.",
                    },
                ],
            },
        ],
    },

    # =========================================================================
    # EASY TRACK QUESTIONS (Core CS Foundations, Data Structures & Basics)
    # =========================================================================
    {
        "question_text": "Explain the four core principles of Object-Oriented Programming (OOP) — Encapsulation, Inheritance, Polymorphism, and Abstraction — with a concrete real-world software example for each.",
        "category": QuestionCategory.TECHNICAL,
        "domain": "oop foundations",
        "difficulty": "easy",
        "rubrics": [
            {
                "criterion_name": "technical_correctness",
                "criterion_type": CriterionType.CORRECTNESS,
                "weight": 0.5,
                "expected_concepts": ["encapsulation", "inheritance", "polymorphism", "abstraction"],
                "star_component": False,
                "scoring_guide": "1.0: All 4 pillars accurately defined with correct real-world analogies. 0.5: 2-3 defined.",
            },
            {
                "criterion_name": "concept_coverage",
                "criterion_type": CriterionType.CONCEPT_COVERAGE,
                "weight": 0.3,
                "expected_concepts": ["access modifiers", "code reuse", "interfaces", "method overriding"],
                "star_component": False,
                "scoring_guide": "1.0: Explains access modifiers (private/protected/public) and interface contracts.",
            },
            {
                "criterion_name": "completeness",
                "criterion_type": CriterionType.COMPLETENESS,
                "weight": 0.2,
                "expected_concepts": ["maintainability", "modular software"],
                "star_component": False,
                "scoring_guide": "1.0: Connects OOP principles to software maintainability.",
            },
        ],
        "followups": [
            {
                "question_text": "Follow-up: What is the difference between compile-time polymorphism (method overloading) and runtime polymorphism (method overriding)?",
                "category": QuestionCategory.TECHNICAL,
                "domain": "polymorphism",
                "difficulty": "easy",
                "rubrics": [
                    {
                        "criterion_name": "polymorphism_types",
                        "criterion_type": CriterionType.CORRECTNESS,
                        "weight": 0.6,
                        "expected_concepts": ["overloading", "overriding", "static binding", "dynamic dispatch", "vtable"],
                        "star_component": False,
                        "scoring_guide": "1.0: Differentiates method signatures vs subclass inheritance dispatch.",
                    },
                    {
                        "criterion_name": "practical_example",
                        "criterion_type": CriterionType.COMPLETENESS,
                        "weight": 0.4,
                        "expected_concepts": ["code example", "parameter list", "return type"],
                        "star_component": False,
                        "scoring_guide": "1.0: Provides code or logic illustration.",
                    },
                ],
            },
            {
                "question_text": "Follow-up: Why do software engineers often advocate for 'composition over inheritance' when designing extensible classes?",
                "category": QuestionCategory.TECHNICAL,
                "domain": "class design",
                "difficulty": "easy",
                "rubrics": [
                    {
                        "criterion_name": "tight_coupling",
                        "criterion_type": CriterionType.CORRECTNESS,
                        "weight": 0.6,
                        "expected_concepts": ["tight coupling", "fragile base class", "has-a vs is-a", "flexibility"],
                        "star_component": False,
                        "scoring_guide": "1.0: Explains fragile base class problem and flexibility of 'has-a' relationships.",
                    },
                    {
                        "criterion_name": "tradeoffs",
                        "criterion_type": CriterionType.CONCEPT_COVERAGE,
                        "weight": 0.4,
                        "expected_concepts": ["runtime dynamic swapping", "interface delegation"],
                        "star_component": False,
                        "scoring_guide": "1.0: Mentions dynamic swapping of behavior via dependency injection or interfaces.",
                    },
                ],
            },
        ],
    },
    {
        "question_text": "Explain the fundamental differences between an Array and a Singly Linked List in terms of memory layout, lookup access time, and insertion/deletion time complexity.",
        "category": QuestionCategory.TECHNICAL,
        "domain": "data structures",
        "difficulty": "easy",
        "rubrics": [
            {
                "criterion_name": "technical_correctness",
                "criterion_type": CriterionType.CORRECTNESS,
                "weight": 0.5,
                "expected_concepts": ["contiguous memory", "pointer references", "O(1) random access", "O(N) search", "O(1) head insertion"],
                "star_component": False,
                "scoring_guide": "1.0: Accurately compares memory contiguousness and Big-O times.",
            },
            {
                "criterion_name": "concept_coverage",
                "criterion_type": CriterionType.CONCEPT_COVERAGE,
                "weight": 0.3,
                "expected_concepts": ["cache locality", "pointer overhead", "fixed size vs dynamic"],
                "star_component": False,
                "scoring_guide": "1.0: Highlights CPU cache locality in arrays vs pointer overhead in linked lists.",
            },
            {
                "criterion_name": "completeness",
                "criterion_type": CriterionType.COMPLETENESS,
                "weight": 0.2,
                "expected_concepts": ["use case selection"],
                "star_component": False,
                "scoring_guide": "1.0: Provides a clear scenario where linked list is better.",
            },
        ],
        "followups": [
            {
                "question_text": "Follow-up: How does a dynamic array (like Python's list or Java's ArrayList) resize internally when it runs out of capacity, and what is its amortized time complexity?",
                "category": QuestionCategory.TECHNICAL,
                "domain": "dynamic arrays",
                "difficulty": "easy",
                "rubrics": [
                    {
                        "criterion_name": "resizing_mechanism",
                        "criterion_type": CriterionType.CORRECTNESS,
                        "weight": 0.6,
                        "expected_concepts": ["growth factor", "doubling", "copying elements", "amortized O(1)", "worst case O(N)"],
                        "star_component": False,
                        "scoring_guide": "1.0: Explains growth factor (e.g. 1.5x or 2x) and amortized O(1) mathematical proof.",
                    },
                    {
                        "criterion_name": "memory_implications",
                        "criterion_type": CriterionType.COMPLETENESS,
                        "weight": 0.4,
                        "expected_concepts": ["memory allocation", "garbage collection of old buffer"],
                        "star_component": False,
                        "scoring_guide": "1.0: Explains new contiguous block allocation and deallocation.",
                    },
                ],
            },
        ],
    },
    {
        "question_text": "Explain the difference between a Stack (LIFO) and a Queue (FIFO), and describe how call stacks manage function recursion.",
        "category": QuestionCategory.TECHNICAL,
        "domain": "data structures",
        "difficulty": "easy",
        "rubrics": [
            {
                "criterion_name": "technical_correctness",
                "criterion_type": CriterionType.CORRECTNESS,
                "weight": 0.5,
                "expected_concepts": ["LIFO", "FIFO", "push", "pop", "enqueue", "dequeue", "call stack", "stack frame"],
                "star_component": False,
                "scoring_guide": "1.0: Clear definition of LIFO vs FIFO with operations and call stack frames.",
            },
            {
                "criterion_name": "concept_coverage",
                "criterion_type": CriterionType.CONCEPT_COVERAGE,
                "weight": 0.3,
                "expected_concepts": ["stack overflow", "base case", "local variables"],
                "star_component": False,
                "scoring_guide": "1.0: Explains stack overflow and base cases in recursion.",
            },
            {
                "criterion_name": "completeness",
                "criterion_type": CriterionType.COMPLETENESS,
                "weight": 0.2,
                "expected_concepts": ["real world application"],
                "star_component": False,
                "scoring_guide": "1.0: Names practical real-world usages (e.g. undo button, printer queue).",
            },
        ],
        "followups": [
            {
                "question_text": "Follow-up: How would you implement a Queue using two Stacks, and what is the amortized time complexity of the dequeue operation?",
                "category": QuestionCategory.TECHNICAL,
                "domain": "stack queue conversion",
                "difficulty": "easy",
                "rubrics": [
                    {
                        "criterion_name": "two_stack_logic",
                        "criterion_type": CriterionType.CORRECTNESS,
                        "weight": 0.7,
                        "expected_concepts": ["inbox stack", "outbox stack", "reverse order on empty", "amortized O(1)"],
                        "star_component": False,
                        "scoring_guide": "1.0: Details pushing to in-stack, popping from out-stack, and transferring only when out-stack is empty.",
                    },
                    {
                        "criterion_name": "amortized_analysis",
                        "criterion_type": CriterionType.COMPLETENESS,
                        "weight": 0.3,
                        "expected_concepts": ["each element moved twice", "constant time on average"],
                        "star_component": False,
                        "scoring_guide": "1.0: Explains why each element undergoes at most 2 pushes and 2 pops.",
                    },
                ],
            },
        ],
    },
    {
        "question_text": "Tell me about a time you had to learn a completely new programming language or framework under a short timeline. How did you approach learning it?",
        "category": QuestionCategory.BEHAVIORAL,
        "domain": "learning agility",
        "difficulty": "easy",
        "rubrics": [
            {
                "criterion_name": "learning_strategy",
                "criterion_type": CriterionType.STAR_STRUCTURE,
                "weight": 0.5,
                "expected_concepts": ["documentation", "hands-on toy project", "debugging", "structured plan"],
                "star_component": True,
                "scoring_guide": "1.0: Structured approach (reading docs, building minimal prototype, seeking feedback).",
            },
            {
                "criterion_name": "outcome_deliverable",
                "criterion_type": CriterionType.STAR_STRUCTURE,
                "weight": 0.3,
                "expected_concepts": ["project delivery", "working feature", "speed of ramp-up"],
                "star_component": True,
                "scoring_guide": "1.0: Concrete deliverable completed successfully on schedule.",
            },
            {
                "criterion_name": "self_reflection",
                "criterion_type": CriterionType.COMPLETENESS,
                "weight": 0.2,
                "expected_concepts": ["retrospective", "faster ramp-up in future"],
                "star_component": False,
                "scoring_guide": "1.0: Identifies what worked well and what could be streamlined.",
            },
        ],
        "followups": [
            {
                "question_text": "Follow-up: How did you verify that your newly written code was reliable and followed language best practices rather than just working superficially?",
                "category": QuestionCategory.BEHAVIORAL,
                "domain": "code quality",
                "difficulty": "easy",
                "rubrics": [
                    {
                        "criterion_name": "verification_steps",
                        "criterion_type": CriterionType.RELEVANCE,
                        "weight": 0.6,
                        "expected_concepts": ["unit tests", "linter", "peer review", "idiomatic conventions"],
                        "star_component": True,
                        "scoring_guide": "1.0: Mentions testing edge cases, static analysis/linters, or peer code review.",
                    },
                    {
                        "criterion_name": "growth_mindset",
                        "criterion_type": CriterionType.COMPLETENESS,
                        "weight": 0.4,
                        "expected_concepts": ["seeking feedback", "idiomatic code"],
                        "star_component": False,
                        "scoring_guide": "1.0: Welcomes critiques to write idiomatic code.",
                    },
                ],
            },
        ],
    },

    # =========================================================================
    # MEDIUM TRACK QUESTIONS (Concurrency, Web APIs, DB Indexing & STAR Conflict)
    # =========================================================================
    {
        "question_text": "Compare RESTful APIs with gRPC and GraphQL. What are the key architectural differences in transport protocols, serialization formats, and payload overhead?",
        "category": QuestionCategory.TECHNICAL,
        "domain": "web architecture",
        "difficulty": "medium",
        "rubrics": [
            {
                "criterion_name": "protocol_and_serialization",
                "criterion_type": CriterionType.CORRECTNESS,
                "weight": 0.45,
                "expected_concepts": ["HTTP/1.1 vs HTTP/2", "Protobuf vs JSON", "binary serialization", "strict schema", "over-fetching / under-fetching"],
                "star_component": False,
                "scoring_guide": "1.0: Accurately compares Protobuf binary framing on HTTP/2 vs JSON over HTTP/1.1 and GraphQL client-specified query shape.",
            },
            {
                "criterion_name": "performance_tradeoffs",
                "criterion_type": CriterionType.CONCEPT_COVERAGE,
                "weight": 0.35,
                "expected_concepts": ["network latency", "CPU parsing overhead", "browser support", "streaming capabilities"],
                "star_component": False,
                "scoring_guide": "1.0: Analyzes CPU overhead of JSON parsing vs fast binary decoding and bidirectional streaming in gRPC.",
            },
            {
                "criterion_name": "use_case_alignment",
                "criterion_type": CriterionType.COMPLETENESS,
                "weight": 0.2,
                "expected_concepts": ["internal microservices vs public web API"],
                "star_component": False,
                "scoring_guide": "1.0: Clearly matches gRPC for low-latency backend microservices and REST/GraphQL for public client consumption.",
            },
        ],
        "followups": [
            {
                "question_text": "Follow-up: How does HTTP/2 multiplexing in gRPC eliminate the head-of-line blocking problem that plagues traditional HTTP/1.1 REST endpoints?",
                "category": QuestionCategory.TECHNICAL,
                "domain": "http2 multiplexing",
                "difficulty": "medium",
                "rubrics": [
                    {
                        "criterion_name": "multiplexing_mechanism",
                        "criterion_type": CriterionType.CORRECTNESS,
                        "weight": 0.6,
                        "expected_concepts": ["single TCP connection", "binary streams and frames", "interleaved requests", "TCP head-of-line vs application head-of-line"],
                        "star_component": False,
                        "scoring_guide": "1.0: Explains how independent bidirectional binary streams share a single TCP connection without blocking one another.",
                    },
                    {
                        "criterion_name": "connection_overhead",
                        "criterion_type": CriterionType.CONCEPT_COVERAGE,
                        "weight": 0.4,
                        "expected_concepts": ["TLS handshake reduction", "HPACK header compression"],
                        "star_component": False,
                        "scoring_guide": "1.0: Mentions TLS connection pooling and header compression advantages.",
                    },
                ],
            },
            {
                "question_text": "Follow-up: How do you design backward-compatible schema changes when evolving an active production API without breaking legacy mobile and web clients?",
                "category": QuestionCategory.TECHNICAL,
                "domain": "api versioning",
                "difficulty": "medium",
                "rubrics": [
                    {
                        "criterion_name": "schema_evolution",
                        "criterion_type": CriterionType.CORRECTNESS,
                        "weight": 0.6,
                        "expected_concepts": ["additive fields", "field tags in protobuf", "deprecation window", "URI/Header versioning"],
                        "star_component": False,
                        "scoring_guide": "1.0: Details additive field policies, reserving field numbers, and deprecation sunset timelines.",
                    },
                    {
                        "criterion_name": "contract_testing",
                        "criterion_type": CriterionType.COMPLETENESS,
                        "weight": 0.4,
                        "expected_concepts": ["consumer-driven contract tests", "Pact", "canary rollouts"],
                        "star_component": False,
                        "scoring_guide": "1.0: Explains contract testing or schema validation in CI/CD pipelines.",
                    },
                ],
            },
        ],
    },
    {
        "question_text": "What are the four Coffman conditions necessary for a Deadlock to occur in a concurrent multi-threaded system, and how can an engineering team eliminate deadlocks?",
        "category": QuestionCategory.TECHNICAL,
        "domain": "concurrency",
        "difficulty": "medium",
        "rubrics": [
            {
                "criterion_name": "coffman_conditions",
                "criterion_type": CriterionType.CORRECTNESS,
                "weight": 0.5,
                "expected_concepts": ["mutual exclusion", "hold and wait", "no preemption", "circular wait"],
                "star_component": False,
                "scoring_guide": "1.0: All 4 Coffman conditions correctly named and explained. 0.5: 2-3 named.",
            },
            {
                "criterion_name": "prevention_strategies",
                "criterion_type": CriterionType.COMPLETENESS,
                "weight": 0.35,
                "expected_concepts": ["lock ordering / lock hierarchy", "timeouts / tryLock", "lock-free data structures", "resource preemption"],
                "star_component": False,
                "scoring_guide": "1.0: Concrete prevention techniques (strict global lock ordering, tryLock timeouts, atomic variables).",
            },
            {
                "criterion_name": "detection_recovery",
                "criterion_type": CriterionType.CONCEPT_COVERAGE,
                "weight": 0.15,
                "expected_concepts": ["wait-for graph", "deadlock detection thread", "transaction rollback"],
                "star_component": False,
                "scoring_guide": "1.0: Mentions wait-for graph cycle detection or transaction aborts.",
            },
        ],
        "followups": [
            {
                "question_text": "Follow-up: Explain the trade-offs between Pessimistic Locking and Optimistic Concurrency Control (OCC) with version timestamps, and when you would select each.",
                "category": QuestionCategory.TECHNICAL,
                "domain": "locking trade-offs",
                "difficulty": "medium",
                "rubrics": [
                    {
                        "criterion_name": "mechanism_comparison",
                        "criterion_type": CriterionType.CORRECTNESS,
                        "weight": 0.6,
                        "expected_concepts": ["SELECT FOR UPDATE", "version / timestamp checking", "high contention vs low contention", "rollback retry loop"],
                        "star_component": False,
                        "scoring_guide": "1.0: Accurately explains locking rows vs validating version at commit time.",
                    },
                    {
                        "criterion_name": "workload_suitability",
                        "criterion_type": CriterionType.CONCEPT_COVERAGE,
                        "weight": 0.4,
                        "expected_concepts": ["read-heavy workload", "financial ledger / inventory reservation"],
                        "star_component": False,
                        "scoring_guide": "1.0: Matches OCC to read-heavy workloads and pessimistic locking to hot-seat ticket booking.",
                    },
                ],
            },
        ],
    },
    {
        "question_text": "How does a B-Tree or B+Tree index function in relational databases like PostgreSQL, and why does over-indexing on frequently updated tables degrade write throughput?",
        "category": QuestionCategory.TECHNICAL,
        "domain": "database indexing",
        "difficulty": "medium",
        "rubrics": [
            {
                "criterion_name": "btree_mechanics",
                "criterion_type": CriterionType.CORRECTNESS,
                "weight": 0.5,
                "expected_concepts": ["balanced search tree", "leaf nodes", "linked leaf nodes for range scans", "O(log N) lookup", "disk block friendly"],
                "star_component": False,
                "scoring_guide": "1.0: Explains high fan-out, shallow depth, and sequential range scans on B+Tree leaves.",
            },
            {
                "criterion_name": "write_amplification",
                "criterion_type": CriterionType.COMPLETENESS,
                "weight": 0.35,
                "expected_concepts": ["node splitting", "write amplification", "disk I/O", "WAL logging", "lock contention"],
                "star_component": False,
                "scoring_guide": "1.0: Explains node splits, rebalancing overhead, and updating multiple secondary index trees on every INSERT/UPDATE.",
            },
            {
                "criterion_name": "practical_indexing_advice",
                "criterion_type": CriterionType.CONCEPT_COVERAGE,
                "weight": 0.15,
                "expected_concepts": ["high cardinality", "profiling with EXPLAIN ANALYZE"],
                "star_component": False,
                "scoring_guide": "1.0: Mentions evaluating query plans via EXPLAIN ANALYZE.",
            },
        ],
        "followups": [
            {
                "question_text": "Follow-up: What is a Composite Index, and how does the 'Leftmost Prefix Rule' determine whether a multi-column index will be used by the query planner?",
                "category": QuestionCategory.TECHNICAL,
                "domain": "composite indexes",
                "difficulty": "medium",
                "rubrics": [
                    {
                        "criterion_name": "leftmost_rule",
                        "criterion_type": CriterionType.CORRECTNESS,
                        "weight": 0.7,
                        "expected_concepts": ["ordered hierarchy", "leading column", "index skip", "WHERE clause alignment"],
                        "star_component": False,
                        "scoring_guide": "1.0: Clearly demonstrates that index (A, B, C) accelerates queries on (A) and (A, B), but not on (B, C) alone.",
                    },
                    {
                        "criterion_name": "index_skip_scan",
                        "criterion_type": CriterionType.CONCEPT_COVERAGE,
                        "weight": 0.3,
                        "expected_concepts": ["range filters stopping further index use", "cardinality order"],
                        "star_component": False,
                        "scoring_guide": "1.0: Notes that range operators (<, >) halt index matching on subsequent columns.",
                    },
                ],
            },
        ],
    },
    {
        "question_text": "Walk me through the architectural trade-offs between Cache-Aside, Write-Through, and Write-Back (Write-Behind) caching strategies.",
        "category": QuestionCategory.TECHNICAL,
        "domain": "caching strategies",
        "difficulty": "medium",
        "rubrics": [
            {
                "criterion_name": "strategy_comparison",
                "criterion_type": CriterionType.CORRECTNESS,
                "weight": 0.5,
                "expected_concepts": ["cache-aside (lazy load)", "write-through (synchronous)", "write-back (asynchronous queue)", "data consistency", "stale reads"],
                "star_component": False,
                "scoring_guide": "1.0: Clear and precise explanation of the 3 strategies and their data write paths.",
            },
            {
                "criterion_name": "failure_modes",
                "criterion_type": CriterionType.CONCEPT_COVERAGE,
                "weight": 0.35,
                "expected_concepts": ["data loss on cache crash in write-back", "write latency in write-through", "cache invalidation complexity"],
                "star_component": False,
                "scoring_guide": "1.0: Highlights risk of data loss if cache crashes before flushing in write-behind.",
            },
            {
                "criterion_name": "practical_implementation",
                "criterion_type": CriterionType.COMPLETENESS,
                "weight": 0.15,
                "expected_concepts": ["Redis / Memcached", "TTL expiration"],
                "star_component": False,
                "scoring_guide": "1.0: Mentions TTL policies and eviction strategies (LRU/LFU).",
            },
        ],
        "followups": [
            {
                "question_text": "Follow-up: What is the Cache Stampede (or Thundering Herd) problem when a hot key expires, and how do you protect your database using mutex locking or probabilistic early expiration?",
                "category": QuestionCategory.TECHNICAL,
                "domain": "cache stampede",
                "difficulty": "medium",
                "rubrics": [
                    {
                        "criterion_name": "stampede_definition",
                        "criterion_type": CriterionType.CORRECTNESS,
                        "weight": 0.5,
                        "expected_concepts": ["hot key expiration", "concurrent misses", "database connection saturation", "spikes in latency"],
                        "star_component": False,
                        "scoring_guide": "1.0: Describes thousands of requests simultaneously hitting the database upon key expiration.",
                    },
                    {
                        "criterion_name": "mitigation_techniques",
                        "criterion_type": CriterionType.COMPLETENESS,
                        "weight": 0.5,
                        "expected_concepts": ["distributed mutex (SETNX)", "XFetch probabilistic early recomputation", "background async warming"],
                        "star_component": False,
                        "scoring_guide": "1.0: Details mutex locking so only one worker queries DB while others wait, or background refresh.",
                    },
                ],
            },
        ],
    },
    {
        "question_text": "Tell me about a situation where you strongly disagreed with a senior engineer or team lead regarding a technical architecture decision. How did you handle the debate and arrive at an agreement?",
        "category": QuestionCategory.BEHAVIORAL,
        "domain": "conflict & alignment",
        "difficulty": "medium",
        "rubrics": [
            {
                "criterion_name": "star_situation_task",
                "criterion_type": CriterionType.STAR_STRUCTURE,
                "weight": 0.25,
                "expected_concepts": ["architectural conflict", "opposing viewpoints", "business stakes"],
                "star_component": True,
                "scoring_guide": "1.0: Clear context describing the architectural dilemma and distinct approaches.",
            },
            {
                "criterion_name": "objective_advocacy",
                "criterion_type": CriterionType.STAR_STRUCTURE,
                "weight": 0.45,
                "expected_concepts": ["benchmarking / data", "proof of concept", "active listening", "disagree and commit", "professional composure"],
                "star_component": True,
                "scoring_guide": "1.0: Relied on objective data, benchmarks, or prototypes rather than emotion or ego.",
            },
            {
                "criterion_name": "outcome_and_relationship",
                "criterion_type": CriterionType.STAR_STRUCTURE,
                "weight": 0.3,
                "expected_concepts": ["final technical solution", "preserved team trust", "production outcome"],
                "star_component": True,
                "scoring_guide": "1.0: Positive team relationship maintained and successful project milestone achieved.",
            },
        ],
        "followups": [
            {
                "question_text": "Follow-up: What was the measurable production outcome of the final architecture, and what did that experience teach you about technical communication?",
                "category": QuestionCategory.BEHAVIORAL,
                "domain": "retrospective learning",
                "difficulty": "medium",
                "rubrics": [
                    {
                        "criterion_name": "measurable_results",
                        "criterion_type": CriterionType.STAR_STRUCTURE,
                        "weight": 0.5,
                        "expected_concepts": ["latency metrics", "uptime", "developer velocity", "cost savings"],
                        "star_component": True,
                        "scoring_guide": "1.0: Quantifiable engineering metrics cited.",
                    },
                    {
                        "criterion_name": "empathy_communication",
                        "criterion_type": CriterionType.COMPLETENESS,
                        "weight": 0.5,
                        "expected_concepts": ["empathy for trade-offs", "documenting RFCs / ADRs", "clarity over ego"],
                        "star_component": False,
                        "scoring_guide": "1.0: Articulates the value of Architecture Decision Records (ADRs) and collaborative design.",
                    },
                ],
            },
        ],
    },

    # =========================================================================
    # HARD TRACK QUESTIONS (Distributed Systems, Consensus, Outage Triage & Staff Ethics)
    # =========================================================================
    {
        "question_text": "Design a globally distributed Rate Limiter capable of enforcing 100,000 requests/sec across multi-region API gateways. Compare Token Bucket, Leaky Bucket, and Sliding Window Log algorithms under high concurrency, race conditions, and clock skew.",
        "category": QuestionCategory.TECHNICAL,
        "domain": "distributed systems",
        "difficulty": "hard",
        "rubrics": [
            {
                "criterion_name": "algorithm_comparison",
                "criterion_type": CriterionType.CORRECTNESS,
                "weight": 0.4,
                "expected_concepts": ["token bucket", "leaky bucket", "sliding window log", "sliding window counter", "burst handling", "memory consumption"],
                "star_component": False,
                "scoring_guide": "1.0: Detailed comparison of memory usage, burst smoothing, and accuracy of sliding window counter.",
            },
            {
                "criterion_name": "concurrency_and_atomicity",
                "criterion_type": CriterionType.CONCEPT_COVERAGE,
                "weight": 0.35,
                "expected_concepts": ["race conditions", "Redis Lua script", "atomic execution", "clock skew avoidance via relative time"],
                "star_component": False,
                "scoring_guide": "1.0: Demonstrates how Redis Lua scripts guarantee atomic read-compute-write without locking overhead.",
            },
            {
                "criterion_name": "multi_region_architecture",
                "criterion_type": CriterionType.COMPLETENESS,
                "weight": 0.25,
                "expected_concepts": ["local caching with token batching", "async sync across regions", "graceful degradation", "fail-open policy"],
                "star_component": False,
                "scoring_guide": "1.0: Addresses cross-region WAN latency using local token allocations and centralized async synchronization.",
            },
        ],
        "followups": [
            {
                "question_text": "Follow-up: How do you achieve atomic sliding-window counter increments in Redis without concurrency race conditions, and how do you minimize cross-region network latency?",
                "category": QuestionCategory.TECHNICAL,
                "domain": "atomic rate limiting",
                "difficulty": "hard",
                "rubrics": [
                    {
                        "criterion_name": "redis_lua_atomicity",
                        "criterion_type": CriterionType.CORRECTNESS,
                        "weight": 0.6,
                        "expected_concepts": ["single-threaded execution", "Lua script atomicity", "sorted sets (ZSET) vs hybrid counter", "ZREMRANGEBYSCORE"],
                        "star_component": False,
                        "scoring_guide": "1.0: Accurately explains atomic Lua script execution preventing multi-client race conditions.",
                    },
                    {
                        "criterion_name": "latency_optimization",
                        "criterion_type": CriterionType.CONCEPT_COVERAGE,
                        "weight": 0.4,
                        "expected_concepts": ["token reservation", "local edge rate-limiting", "eventual consistency sync"],
                        "star_component": False,
                        "scoring_guide": "1.0: Proposes local in-memory token buffers at edge gateways to eliminate cross-datacenter round trips.",
                    },
                ],
            },
            {
                "question_text": "Follow-up: If your centralized Redis caching cluster experiences a network partition or failover, how should your rate limiter degrade gracefully without taking down upstream services?",
                "category": QuestionCategory.TECHNICAL,
                "domain": "fail-open vs fail-closed",
                "difficulty": "hard",
                "rubrics": [
                    {
                        "criterion_name": "resilience_policy",
                        "criterion_type": CriterionType.CORRECTNESS,
                        "weight": 0.6,
                        "expected_concepts": ["fail-open policy", "circuit breaker", "local heuristic rate-limiting", "alerting on cluster unreachable"],
                        "star_component": False,
                        "scoring_guide": "1.0: Clearly identifies that rate limiters should fail-open to protect business revenue during caching outages, with local fallback.",
                    },
                    {
                        "criterion_name": "downstream_protection",
                        "criterion_type": CriterionType.COMPLETENESS,
                        "weight": 0.4,
                        "expected_concepts": ["load shedding", "differentiating unauthenticated vs authenticated traffic"],
                        "star_component": False,
                        "scoring_guide": "1.0: Details load shedding prioritizing VIP/paying users over anonymous bot traffic.",
                    },
                ],
            },
        ],
    },
    {
        "question_text": "Explain the CAP theorem and the PACELC theorem in modern distributed architectures. How does a consensus protocol like Raft or Paxos prevent split-brain scenarios and maintain linearizability during leader elections and network partitions?",
        "category": QuestionCategory.TECHNICAL,
        "domain": "distributed consensus",
        "difficulty": "hard",
        "rubrics": [
            {
                "criterion_name": "cap_and_pacelc",
                "criterion_type": CriterionType.CORRECTNESS,
                "weight": 0.4,
                "expected_concepts": ["consistency vs availability under partition", "latency vs consistency under normal operation", "linearizability"],
                "star_component": False,
                "scoring_guide": "1.0: Accurately articulates PACELC (If Partition: Availability or Consistency, Else: Latency or Consistency).",
            },
            {
                "criterion_name": "raft_mechanics",
                "criterion_type": CriterionType.CONCEPT_COVERAGE,
                "weight": 0.35,
                "expected_concepts": ["majority quorum (N/2 + 1)", "term numbers", "heartbeats", "log matching property", "split-brain prevention"],
                "star_component": False,
                "scoring_guide": "1.0: Explains how odd node counts and strict majority quorum ensure at most one valid leader can commit entries.",
            },
            {
                "criterion_name": "partition_recovery",
                "criterion_type": CriterionType.COMPLETENESS,
                "weight": 0.25,
                "expected_concepts": ["minority partition stalling writes", "log overwrite on rejoin", "fencing tokens"],
                "star_component": False,
                "scoring_guide": "1.0: Explains how minority partition rejects writes and re-synchronizes with dominant leader upon healing.",
            },
        ],
        "followups": [
            {
                "question_text": "Follow-up: In a leaderless distributed database like DynamoDB or Cassandra, how do Quorum Reads and Writes (R + W > N) guarantee strong consistency, and what happens when concurrent writes conflict?",
                "category": QuestionCategory.TECHNICAL,
                "domain": "dynamo quorum",
                "difficulty": "hard",
                "rubrics": [
                    {
                        "criterion_name": "quorum_math",
                        "criterion_type": CriterionType.CORRECTNESS,
                        "weight": 0.6,
                        "expected_concepts": ["pigeonhole principle", "overlap of read and write sets", "read repair", "anti-entropy gossip"],
                        "star_component": False,
                        "scoring_guide": "1.0: Proves mathematically that R + W > N guarantees at least one node in the read quorum saw the latest write.",
                    },
                    {
                        "criterion_name": "conflict_resolution",
                        "criterion_type": CriterionType.CONCEPT_COVERAGE,
                        "weight": 0.4,
                        "expected_concepts": ["last write wins (LWW)", "vector clocks / version vectors", "CRDTs"],
                        "star_component": False,
                        "scoring_guide": "1.0: Compares LWW wall-clock drift issues with deterministic vector clocks or CRDT merges.",
                    },
                ],
            },
            {
                "question_text": "Follow-up: Compare the Two-Phase Commit (2PC) protocol with the Saga Pattern (orchestration vs choreography) for distributed transactions across microservices.",
                "category": QuestionCategory.TECHNICAL,
                "domain": "distributed transactions",
                "difficulty": "hard",
                "rubrics": [
                    {
                        "criterion_name": "protocol_comparison",
                        "criterion_type": CriterionType.CORRECTNESS,
                        "weight": 0.6,
                        "expected_concepts": ["prepare and commit phase", "coordinator single point of failure", "blocking nature of 2PC", "eventual consistency", "compensating transactions"],
                        "star_component": False,
                        "scoring_guide": "1.0: Explains why 2PC blocks resources and fails at web scale, while Sagas rely on local transactions and compensating rollbacks.",
                    },
                    {
                        "criterion_name": "saga_patterns",
                        "criterion_type": CriterionType.COMPLETENESS,
                        "weight": 0.4,
                        "expected_concepts": ["orchestrator state machine vs choreographic event bus", "outbox pattern", "idempotent compensations"],
                        "star_component": False,
                        "scoring_guide": "1.0: Compares centralized orchestrator vs decentralized event choreographies.",
                    },
                ],
            },
        ],
    },
    {
        "question_text": "During peak Black Friday traffic, your core checkout and payment microservices spike to 99% CPU with database connection pool exhaustion and cascading 504 Gateway Timeouts. Walk through your step-by-step diagnostic and incident response methodology from immediate mitigation to root-cause remediation.",
        "category": QuestionCategory.TECHNICAL,
        "domain": "production triage",
        "difficulty": "hard",
        "rubrics": [
            {
                "criterion_name": "triage_prioritization",
                "criterion_type": CriterionType.CORRECTNESS,
                "weight": 0.4,
                "expected_concepts": ["incident commander", "stop the bleeding first", "rollback / feature flag toggle", "load shedding / rate limiting", "scale compute horizontally"],
                "star_component": True,
                "scoring_guide": "1.0: Focuses immediately on user-facing recovery (load shedding, disabling non-critical features) before forensic investigation.",
            },
            {
                "criterion_name": "root_cause_isolation",
                "criterion_type": CriterionType.CONCEPT_COVERAGE,
                "weight": 0.35,
                "expected_concepts": ["distributed tracing (Jaeger/Zipkin)", "slow query logs", "connection leak detection", "thread dumps", "deadlock checks"],
                "star_component": False,
                "scoring_guide": "1.0: Uses distributed traces and APM metrics to pinpoint the bottleneck (e.g. unindexed query holding locks).",
            },
            {
                "criterion_name": "systemic_prevention",
                "criterion_type": CriterionType.COMPLETENESS,
                "weight": 0.25,
                "expected_concepts": ["blameless post-mortem", "read replicas", "connection pool sizing", "circuit breakers", "chaos engineering"],
                "star_component": False,
                "scoring_guide": "1.0: Implements connection pool limits, PgBouncer proxying, read replicas, and circuit breakers.",
            },
        ],
        "followups": [
            {
                "question_text": "Follow-up: How would you configure Circuit Breakers with exponential backoff and jitter to protect downstream dependencies from catastrophic collapse?",
                "category": QuestionCategory.TECHNICAL,
                "domain": "circuit breakers",
                "difficulty": "hard",
                "rubrics": [
                    {
                        "criterion_name": "circuit_breaker_states",
                        "criterion_type": CriterionType.CORRECTNESS,
                        "weight": 0.6,
                        "expected_concepts": ["closed, open, half-open states", "failure rate threshold", "sliding window", "fallback response"],
                        "star_component": False,
                        "scoring_guide": "1.0: Clearly defines state transitions between Closed, Open, and Half-Open testing probe.",
                    },
                    {
                        "criterion_name": "jitter_math",
                        "criterion_type": CriterionType.CONCEPT_COVERAGE,
                        "weight": 0.4,
                        "expected_concepts": ["full jitter", "preventing retry synchronization waves", "backoff formula"],
                        "star_component": False,
                        "scoring_guide": "1.0: Explains how random jitter desynchronizes clients to stop repeated stampede spikes.",
                    },
                ],
            },
            {
                "question_text": "Follow-up: How do you design and enforce Idempotency Keys in distributed financial transactions so retried network calls never duplicate payments?",
                "category": QuestionCategory.TECHNICAL,
                "domain": "idempotency keys",
                "difficulty": "hard",
                "rubrics": [
                    {
                        "criterion_name": "idempotency_workflow",
                        "criterion_type": CriterionType.CORRECTNESS,
                        "weight": 0.6,
                        "expected_concepts": ["unique client UUID", "atomic reservation in DB/Redis", "status: in_progress, succeeded, failed", "returning cached response"],
                        "star_component": False,
                        "scoring_guide": "1.0: Detailed workflow: insert key with status pending, lock or execute transaction, record response, return identical output on retry.",
                    },
                    {
                        "criterion_name": "race_handling",
                        "criterion_type": CriterionType.COMPLETENESS,
                        "weight": 0.4,
                        "expected_concepts": ["concurrent in-flight duplicate requests (HTTP 409 or wait)", "TTL expiration on idempotency records"],
                        "star_component": False,
                        "scoring_guide": "1.0: Explains handling of concurrent requests arriving while the first is still processing.",
                    },
                ],
            },
        ],
    },
    {
        "question_text": "Compare Apache Kafka with traditional message brokers like RabbitMQ. Explain how distributed partition logs, consumer group rebalancing, and offset commits enable horizontal scalability and ordered event processing.",
        "category": QuestionCategory.TECHNICAL,
        "domain": "event streaming",
        "difficulty": "hard",
        "rubrics": [
            {
                "criterion_name": "architectural_paradigm",
                "criterion_type": CriterionType.CORRECTNESS,
                "weight": 0.45,
                "expected_concepts": ["immutable append-only log vs ephemeral queue", "pull vs push model", "retention policy", "page cache zero-copy (sendfile)"],
                "star_component": False,
                "scoring_guide": "1.0: Explains disk append-only commit logs and Linux OS zero-copy buffer transfer in Kafka vs memory-heavy queue deletion in RabbitMQ.",
            },
            {
                "criterion_name": "ordering_and_partitions",
                "criterion_type": CriterionType.CONCEPT_COVERAGE,
                "weight": 0.35,
                "expected_concepts": ["partition key hashing", "per-partition total ordering", "consumer group 1:1 partition mapping", "rebalance protocol"],
                "star_component": False,
                "scoring_guide": "1.0: Explains that ordering is guaranteed only per partition, and max concurrency equals number of partitions.",
            },
            {
                "criterion_name": "delivery_semantics",
                "criterion_type": CriterionType.COMPLETENESS,
                "weight": 0.2,
                "expected_concepts": ["at-least-once", "exactly-once semantics (EOS)", "transactional coordinator"],
                "star_component": False,
                "scoring_guide": "1.0: Touches upon idempotent producers and 2-phase commit offset management.",
            },
        ],
        "followups": [
            {
                "question_text": "Follow-up: Explain the implementation differences between At-Least-Once, At-Most-Once, and Exactly-Once delivery semantics in Kafka, including transactional producers and consumer read-committed isolation.",
                "category": QuestionCategory.TECHNICAL,
                "domain": "kafka delivery semantics",
                "difficulty": "hard",
                "rubrics": [
                    {
                        "criterion_name": "semantic_guarantees",
                        "criterion_type": CriterionType.CORRECTNESS,
                        "weight": 0.6,
                        "expected_concepts": ["producer ACKs (-1 / all)", "idempotent producer (sequence numbers + PID)", "commit offset before vs after processing", "read_committed isolation"],
                        "star_component": False,
                        "scoring_guide": "1.0: Comprehensive breakdown of producer sequence numbering, broker deduplication, and read_committed isolation.",
                    },
                    {
                        "criterion_name": "downstream_idempotence",
                        "criterion_type": CriterionType.CONCEPT_COVERAGE,
                        "weight": 0.4,
                        "expected_concepts": ["idempotent consumer logic", "database unique constraints", "two-phase commit to DB"],
                        "star_component": False,
                        "scoring_guide": "1.0: Notes that true end-to-end exactly-once processing requires idempotent sink writes.",
                    },
                ],
            },
        ],
    },
    {
        "question_text": "A senior executive or client insists that your team bypass automated testing, schema migrations, and security vulnerability scans to meet a critical revenue milestone tomorrow morning. How do you lead your team through this dilemma and resolve the conflict?",
        "category": QuestionCategory.BEHAVIORAL,
        "domain": "ethics & leadership",
        "difficulty": "hard",
        "rubrics": [
            {
                "criterion_name": "executive_negotiation",
                "criterion_type": CriterionType.STAR_STRUCTURE,
                "weight": 0.4,
                "expected_concepts": ["business context empathy", "risk quantification", "scoped feature flag / sandbox", "no silent compromise"],
                "star_component": True,
                "scoring_guide": "1.0: Listens to business urgency while clearly quantifying financial/legal fallout of data breaches or data loss.",
            },
            {
                "criterion_name": "creative_mitigation",
                "criterion_type": CriterionType.STAR_STRUCTURE,
                "weight": 0.35,
                "expected_concepts": ["mocked client demo environment", "restricted beta rollout", "rapid smoke test", "formal sign-off"],
                "star_component": True,
                "scoring_guide": "1.0: Offers constructive alternative (e.g. isolated staging demo with synthetic data) meeting business goals without prod risk.",
            },
            {
                "criterion_name": "team_protection",
                "criterion_type": CriterionType.COMPLETENESS,
                "weight": 0.25,
                "expected_concepts": ["psychological safety", "shielding junior engineers", "formal documentation of technical debt"],
                "star_component": False,
                "scoring_guide": "1.0: Shields team from burnout and ensures technical debt is tracked on backlog with sprint commitment.",
            },
        ],
        "followups": [
            {
                "question_text": "Follow-up: How did you formalize the technical debt and risk acceptance with executive stakeholders while establishing safeguards against catastrophic data loss?",
                "category": QuestionCategory.BEHAVIORAL,
                "domain": "risk governance",
                "difficulty": "hard",
                "rubrics": [
                    {
                        "criterion_name": "governance_and_tracking",
                        "criterion_type": CriterionType.RELEVANCE,
                        "weight": 0.6,
                        "expected_concepts": ["written risk sign-off", "architecture decision record (ADR)", "explicit payback sprint", "observability alerts"],
                        "star_component": True,
                        "scoring_guide": "1.0: Details formal risk acceptance documentation and hard-scheduled remediation tasks.",
                    },
                    {
                        "criterion_name": "defensive_safeguards",
                        "criterion_type": CriterionType.COMPLETENESS,
                        "weight": 0.4,
                        "expected_concepts": ["database snapshots", "kill switches", "canary isolation"],
                        "star_component": False,
                        "scoring_guide": "1.0: Put in place rapid rollback mechanisms and live metric monitors.",
                    },
                ],
            },
        ],
    },
]


def seed(db=None) -> None:
    """Insert or update seed questions + rubrics with distinct Easy, Medium, and Hard datasets."""
    from app.database import get_session_local
    close = False
    if db is None:
        db = get_session_local()()
        close = True

    try:
        # Check if new comprehensive questions are already seeded
        has_new_dataset = (
            db.query(Question)
            .filter(Question.domain.in_(["oop foundations", "web architecture", "distributed systems", "concurrency"]))
            .count()
        )

        if has_new_dataset >= 3:
            print("Seed: comprehensive distinct questions already in DB.")
            return

        print("Seeding distinct Easy, Medium, and Hard question banks...")
        
        # Keep track of seeded count
        count = 0

        for item in DATASET:
            followups = item.get("followups", [])
            rubrics = item.get("rubrics", [])

            # Check if this base question already exists by text
            existing_q = db.query(Question).filter(Question.question_text == item["question_text"]).first()
            if not existing_q:
                q = Question(
                    question_text=item["question_text"],
                    category=item["category"],
                    domain=item.get("domain"),
                    difficulty=item.get("difficulty", "medium"),
                    company_tag=item.get("company_tag"),
                    active_flag=True,
                )
                db.add(q)
                db.flush()
                count += 1
                base_id = q.question_id

                for r in rubrics:
                    rub = Rubric(
                        question_id=base_id,
                        criterion_name=r["criterion_name"],
                        criterion_type=r["criterion_type"],
                        weight=r.get("weight", 1.0),
                        expected_concepts=r.get("expected_concepts", []),
                        star_component=r.get("star_component", False),
                        scoring_guide=r.get("scoring_guide"),
                    )
                    db.add(rub)
            else:
                base_id = existing_q.question_id
                # Ensure difficulty is correctly updated if previously different
                existing_q.difficulty = item.get("difficulty", existing_q.difficulty)
                existing_q.domain = item.get("domain", existing_q.domain)
                db.flush()

            # Seed Follow-ups
            for fol in followups:
                fol_rubrics = fol.get("rubrics", [])
                fol_tag = f"followup_for_{base_id}"
                existing_fol = db.query(Question).filter(Question.question_text == fol["question_text"]).first()
                if not existing_fol:
                    fq = Question(
                        question_text=fol["question_text"],
                        category=fol["category"],
                        domain=fol.get("domain"),
                        difficulty=fol.get("difficulty", item.get("difficulty")),
                        company_tag=fol_tag,
                        active_flag=True,
                    )
                    db.add(fq)
                    db.flush()
                    count += 1

                    for fr in fol_rubrics:
                        frub = Rubric(
                            question_id=fq.question_id,
                            criterion_name=fr["criterion_name"],
                            criterion_type=fr["criterion_type"],
                            weight=fr.get("weight", 1.0),
                            expected_concepts=fr.get("expected_concepts", []),
                            star_component=fr.get("star_component", False),
                            scoring_guide=fr.get("scoring_guide"),
                        )
                        db.add(frub)

        db.commit()
        print(f"Successfully seeded {count} distinct questions and follow-ups with rubrics!")
    except Exception as e:
        db.rollback()
        print(f"Error seeding questions: {e}")
        raise
    finally:
        if close:
            db.close()


if __name__ == "__main__":
    seed()
